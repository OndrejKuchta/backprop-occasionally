"""Shared DiLoCo math and optional network exchange. No trainer or dataset imports."""
import torch


def outer_optimizer(params, lr, momentum, nesterov):
    return torch.optim.SGD(params, lr=lr, momentum=momentum,
                           nesterov=bool(nesterov and momentum > 0))


@torch.no_grad()
def delta_sync(global_params, optimizer, local_params, deltas):
    """Average transmitted deltas in replica order, retaining one fp64 accumulator per tensor."""
    for i, param in enumerate(global_params):
        acc = deltas[0][i].double().clone()
        for replica in deltas[1:]:
            acc.add_(replica[i].double())
        param.grad = acc.div_(len(deltas))
    norm = sum(float(g.grad.square().sum()) for g in global_params) ** 0.5
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    for local, master in zip(local_params, global_params):
        local.copy_(master)
    return norm


def mean_params(plists, dev=None):
    """plists: R lists of tensors (same shapes) -> list of fp32-exact means (stack/sum then divide by R; R=1 gives the tensor itself exactly)"""
    R = len(plists)
    if R == 1: return [t.detach().to(dev or t.device).double() for t in plists[0]]
    out = []
    for i in range(len(plists[0])):     # running fp64 sum (memory: one fp64 copy, not R); sums of <=2^29 fp32 values are exact in fp64, so order does not matter
        acc = plists[0][i].detach().to(dev or plists[0][i].device).double().clone()
        for pl in plists[1:]: acc.add_(pl[i].detach().to(acc.device))
        out.append(acc.div_(R))
    return out

def outer_sync(gp, oopt, rep_params):
    """DiLoCo outer step. gp: list of global nn.Parameters; rep_params: R lists of replica tensors (same order as gp).
    sets gp.grad = gp - mean_r(theta_r), oopt.step(), copies gp into every replica in place. Returns diagnostics."""
    with torch.no_grad():
        mu = mean_params(rep_params, gp[0].device)
        drift = float(sum(sum(float(((pl[i].detach().to(mu[i].device) - mu[i]) ** 2).sum()) for pl in rep_params) for i in range(len(mu))) / len(rep_params)) ** 0.5
        nrm = float(sum(float((m_ ** 2).sum()) for m_ in mu)) ** 0.5
        for g, m_ in zip(gp, mu): g.grad = g.detach() - m_     # fp64 master copy: a - (a - b) == b exactly for fp32 a, b => R=1, olr=1, omom=0 is bit-identical
        dn = float(sum(float((g.grad ** 2).sum()) for g in gp)) ** 0.5
    oopt.step(); oopt.zero_grad(set_to_none=True)
    with torch.no_grad():
        for pl in rep_params:
            for p, g in zip(pl, gp): p.copy_(g)
    return dict(drift_rel=drift / max(nrm, 1e-30), outer_grad_norm=dn)

def avg_sync(rep_params, dev=None):
    """plain mean across replicas, written back to all (decoder 'avg' variant). Returns the relative replica spread before averaging."""
    with torch.no_grad():
        mu = mean_params(rep_params, dev)
        drift = float(sum(sum(float(((pl[i].detach().to(mu[i].device) - mu[i]) ** 2).sum()) for pl in rep_params) for i in range(len(mu))) / len(rep_params)) ** 0.5
        nrm = float(sum(float((m_ ** 2).sum()) for m_ in mu)) ** 0.5
        for pl in rep_params:
            for p, m_ in zip(pl, mu): p.copy_(m_)          # fp64 mean rounded once to the replica dtype
    return drift / max(nrm, 1e-30)


def encode_delta(delta, compression):
    """Lossless relative to the existing bf16 wire. Keep incompressible blocks raw."""
    if delta.dtype != torch.bfloat16 or delta.device.type != "cpu":
        raise ValueError("expected a CPU bf16 delta")
    words = delta.contiguous().view(torch.int16).numpy()
    if compression == "none" or words.nbytes < 1024:
        return words
    import zstandard as zstd
    planes = words.reshape(-1).view("uint8").reshape(-1, 2).T.tobytes()
    payload = zstd.ZstdCompressor(level=1, write_checksum=True).compress(planes)
    return ("zstd", payload) if len(payload) < words.nbytes else words


def decode_delta(message, shape, compression):
    import numpy as np
    import math
    if isinstance(message, tuple):
        if compression != "zstd" or len(message) != 2 or message[0] != "zstd":
            raise ValueError("unexpected DiLoCo codec")
        import zstandard as zstd
        size = 2 * math.prod(shape)
        if zstd.frame_content_size(message[1]) != size:
            raise ValueError("invalid DiLoCo frame size")
        raw = zstd.ZstdDecompressor().decompress(message[1], max_output_size=size)
        words = np.frombuffer(raw, np.uint8).reshape(2, -1).T.copy().view(np.int16).reshape(shape)
    else:
        if not isinstance(message, np.ndarray) or message.dtype != np.int16 or message.shape != shape:
            raise ValueError("invalid DiLoCo delta dtype or shape")
        words = np.array(message)
    return torch.from_numpy(words).view(torch.bfloat16)


def validate_transport(dl):
    codec = dl.get("compression", "none")
    if codec not in ("none", "zstd"):
        raise ValueError("diloco.compression must be none or zstd")
    if codec == "none" and not any(k in dl for k in ("pipeline", "fragments", "overlap", "local_mix")):
        return  # preserve legacy configuration parsing, including frozen and R=1
    if codec == "zstd":
        import zstandard  # fail before connecting
    for key, default in (("H", 100), ("fragments", 1), ("overlap", 0)):
        if type(dl.get(key, default)) is not int:
            raise ValueError(f"diloco.{key} must be an integer")
    h, parts, delay = dl.get("H", 100), dl.get("fragments", 1), dl.get("overlap", 0)
    if h < 1 or parts < 1 or h % parts or not 0 <= delay < h // parts:
        raise ValueError("fragments must divide H and 0 <= overlap < H/fragments")
    if dl.get("pipeline", 0) not in (0, 1):
        raise ValueError("diloco.pipeline must be 0 or 1")
    if "local_mix" in dl and (not delay or not 0 <= dl["local_mix"] < 1):
        raise ValueError("local_mix requires overlap and must be in [0,1)")
    stream = parts > 1 or delay > 0
    pipeline = dl.get("pipeline", 0)
    if stream and not pipeline:
        raise ValueError("fragmentation and overlap require diloco.pipeline=1")
    if not 0 <= int(dl.get("rid", 0)) < int(dl.get("R", 1)):
        raise ValueError("diloco.rid must identify a configured replica")
    if pipeline and dl.get("elastic"):
        raise ValueError("pipelining requires fixed membership (elastic=0)")
    if (pipeline or codec != "none") and (dl.get("wire", "bf16") != "bf16" or dl.get("frozen") or int(dl.get("R", 1)) < 2):
        raise ValueError("DiLoCo transport options require multiple replicas and a bf16 outer wire")


class FragmentExchange:
    """Fixed membership. Only the training thread touches live weights or SGD state.

    At most one snapshot is in flight. Each layer group communicates every H
    steps, with staggered starts. A checkpoint waits for the mean but preserves
    the original application step. No socket or background job is serialized.
    """
    def __init__(self, dl, hub, units, masters, optimizer, timeout):
        import threading
        self.hub, self.optimizer, self.timeout = hub, optimizer, timeout
        self.h = dl.get("H", 100)
        self.count = dl.get("fragments", 1)
        self.stride = self.h // self.count
        self.delay = dl.get("overlap", 0)
        self.mix = dl.get("local_mix", 0.5 if self.delay else 0.0)
        self.codec = dl.get("compression", "none")
        self.rid, self.replicas = int(dl.get("rid", 0)), int(dl["R"])
        if self.count > len(units):
            raise ValueError("more fragments than parameter groups on this stage")
        self.groups = []
        pos = 0
        for part in range(self.count):
            lo, hi = part * len(units) // self.count, (part + 1) * len(units) // self.count
            params = [q for layer in units[lo:hi] for q in layer]
            self.groups.append((params, masters[pos:pos + len(params)]))
            pos += len(params)
        assert pos == len(masters)
        self.cancel = threading.Event()
        self.worker = None
        self.pending = None

    def launches(self, step):
        return step >= self.h and step % self.stride == 0

    def due(self, step):
        return self.launches(step - self.delay)

    def _receive(self, replica, step, number, shape):
        key = (step, replica * 100000 + number)
        h = self.hub
        with h.cv:
            h.cv.wait_for(lambda: key in h.inbox["OUT"] or replica in h.closed or self.cancel.is_set(),
                          timeout=self.timeout)
            if self.cancel.is_set():
                raise ConnectionAbortedError("DiLoCo exchange cancelled")
            if key not in h.inbox["OUT"]:
                raise ConnectionError(f"missing DiLoCo block {number} from replica {replica} at {step}")
            message = h.inbox["OUT"].pop(key)
        return decode_delta(message, shape, self.codec)

    @torch.no_grad()
    def _exchange(self, step, snapshots, masters):
        from collections import deque
        import time
        start = time.monotonic()
        # Keep up to 16 four-MiB blocks outstanding. All peers issue sends in
        # the same order, so no sender waits for a block its peer cannot send.
        outstanding = deque()
        means = []
        def reduce_oldest():
            index, mine, dest = outstanding.popleft()
            for replica in range(self.replicas):
                value = mine if replica == self.rid else self._receive(replica, step, index, mine.shape)
                if replica == 0:
                    dest.copy_(value)
                else:
                    dest.add_(value)
            dest.div_(self.replicas)
            if not torch.isfinite(dest).all():
                raise FloatingPointError("non-finite outer delta")

        number = 0
        for snapshot, master in zip(snapshots, masters):
            mean = torch.empty_like(master, memory_format=torch.contiguous_format)
            means.append(mean)
            for a, b, dest in zip(master.flatten().split(2**21), snapshot.flatten().split(2**21),
                                  mean.view(-1).split(2**21)):
                mine = (a - b.double()).float().bfloat16()
                if not torch.isfinite(mine).all():
                    raise FloatingPointError("non-finite local outer delta")
                payload = encode_delta(mine, self.codec)
                if number >= 100000:
                    raise ValueError("too many DiLoCo blocks")
                self.hub.broadcast_outer(self.hub.links, step, self.rid * 100000 + number,
                                         payload, self.timeout, self.cancel)
                outstanding.append((number, mine, dest))
                number += 1
                if len(outstanding) == 16:
                    reduce_oldest()
        while outstanding:
            reduce_oldest()
        return means, time.monotonic() - start

    def _submit(self, step, snapshots, masters):
        # One active fragment. ThreadPoolExecutor joins its workers at interpreter
        # shutdown, including a worker stuck waiting for a failed peer.
        import threading
        from concurrent.futures import Future
        future = Future()

        def run():
            try:
                future.set_result(self._exchange(step, snapshots, masters))
            except BaseException as exc:
                future.set_exception(exc)

        self.worker = threading.Thread(target=run, name="outer", daemon=True)
        self.worker.start()
        return future

    def check(self):
        if self.pending is not None and self.pending[2].done():
            self.pending[2].result()  # propagate errors without applying a successful update early

    def state_dict(self):
        if self.pending is None:
            return None
        step, part, future = self.pending
        return step, part, future.result()

    def restore(self, state, step):
        from concurrent.futures import Future
        if state is None:
            if self.delay and step >= self.h and step % self.stride < self.delay:
                raise ValueError("checkpoint missing in-flight DiLoCo fragment")
            return
        sent, part, result = state
        if not (self.launches(sent) and sent <= step < sent + self.delay and
                part == (sent - self.h) // self.stride % self.count):
            raise ValueError("incompatible pending DiLoCo fragment")
        future = Future()
        future.set_result(result)
        self.pending = sent, part, future

    @torch.no_grad()
    def advance(self, step):
        import time
        self.check()
        start = time.monotonic()
        if self.launches(step):
            if self.pending is not None:
                raise RuntimeError("previous DiLoCo fragment was not applied")
            part = (step - self.h) // self.stride % self.count
            params, masters = self.groups[part]
            snapshots = [p.detach().to("cpu", copy=True) for p in params]
            self.pending = step, part, self._submit(step, snapshots, masters)
        if not self.due(step):
            return None
        sent, part, future = self.pending
        means, transfer = future.result()
        waited = time.monotonic() - start
        params, masters = self.groups[part]
        for master, grad in zip(masters, means, strict=True):
            master.grad = grad
        norm = sum(float(g.square().sum()) for g in means) ** 0.5
        # SGD skips untouched fragments (grad=None), including their momentum.
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        for local, master in zip(params, masters):
            if self.mix:
                local.lerp_(master.to(local), 1 - self.mix)
            else:
                local.copy_(master)
        self.pending = None
        return dict(step=step, sent_step=sent, fragment=part, outer_grad_norm=norm,
                    exchange_s=round(transfer, 4), wait_s=round(waited, 4),
                    chk=sum(float(g.detach().sum()) for g in masters),
                    s=round(time.monotonic() - start, 4))

    def finish(self, timeout=30):
        if self.pending is not None:
            future = self.pending[2]
            try:
                future.result(timeout=timeout)
            except TimeoutError as exc:
                if future.done():
                    raise
                self.close()
                raise TimeoutError("timed out draining final DiLoCo exchange") from exc

    def close(self):
        self.cancel.set()
        with self.hub.cv:
            self.hub.cv.notify_all()
        if self.worker is not None:
            self.worker.join(timeout=2)
