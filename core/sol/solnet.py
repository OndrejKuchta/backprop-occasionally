"""Train one stage of a split model. Run solnet.py STAGE OUTPREFIX @cfg.json.
Use only trusted peers on an isolated private network. The transport uses pickle.
Messages (pickled numpy, one TCP connection per stage pair, sender + receiver threads, TCP_NODELAY):
  p->p+1  ACT(s,j)    output activations of stage p for step s, micro-batch j
  top->p  DTOP(s,j)   dL/dh_top = the global broadcast (dtop='relay': top->P-2->...->0, forwarded raw by each receiver thread; 'direct': top->every stage)
  p->p-1  BWISH(s)    anchor steps only: exact dL/dh at the input of stage p (the occasional real backprop chain, one hop at a time, forward-time weight stash)
  0->top  EMBG(s)     rows of stage 0's embedding grad for unique(x_s);   top->0 ROWS(s) current tied rows for the tokens of batch s
  PING/PONG RTT probes.
sync=1 LOCKSTEP (default): every value is consumed exactly where single-process cx59core/cx55core consumes it -> mb=1 must be bit-identical to
       cx59.py noouter (same cfg); mb>1 = GPipe-style micro-batches inside a step (same math, float tolerance).
       Local work that does not depend on the current step (anchor deliveries + replay of the step, BWISH chain work) runs while a stage waits
       (exact: it only accumulates decoder grads between the decoder steps).
sync=0 ASYNC: stage 0 runs up to W forwards ahead; every stage processes ACTs as they arrive; on DTOP(s) a lower stage recomputes its forward of
       batch s with CURRENT weights, applies the zero-communication fisher correction (fix=fisher, fl) dtop' = dtop + fl*N*dtop*<dtop, a_now-a_fwd>
       (CX66 F28), then updates. Top has no staleness. EMBG/ROWS applied when they arrive.
usage: python core/sol/solnet.py STAGE OUTPREFIX '{cfg}'   cfg = cx59 cfg + hosts [[ip,port],...] (connect addresses per stage), lport, sync, mb, W, fix, fl, dtop, wire, stages (#groups per stage)"""
import sys, os, json, time, math, socket, struct, threading, queue, pickle, copy, collections, subprocess
import numpy as np, torch, torch.nn.functional as F, torch.utils.checkpoint
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.environ.setdefault('CX16_DIR', HERE)
import cx16, solcore as C, hashlib, glob
import steerlib as SL
def _mstats(t, D):   # CX79: message statistics on one tensor (rows = last dim)
    v = t.detach().float().reshape(-1, t.shape[-1]); n_bad = int((~torch.isfinite(v)).sum()); v = torch.nan_to_num(v)
    a = v.abs().amax(-1, keepdim=True).clamp_min(1e-30); cq = ((v + a) / (2 * a) * 255).round().clamp_(0, 255); qv = cq / 255 * 2 * a - a
    nv = v.norm().clamp_min(1e-30); e8 = float((qv - v).norm() / nv); cos8 = float((qv * v).sum() / (qv.norm() * nv).clamp_min(1e-30))
    eb = float((v.to(torch.bfloat16).float() - v).norm() / nv)
    rms = v.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-30); mr = (a / rms).squeeze(-1)
    mu = v.mean(); sd = v.std().clamp_min(1e-30); z = (v - mu) / sd; kurt = float(z.pow(4).mean())
    rk = ((v - v.mean(-1, keepdim=True)) / v.std(-1, keepdim=True).clamp_min(1e-30)).pow(4).mean(-1)
    big = (v - mu).abs() > 6 * sd; f6 = float(big.float().mean()); ch6 = float(big.any(0).float().mean())
    rb = v.abs() > 6 * rms; chfrac = rb.float().mean(0); oc = int((chfrac >= 0.06).sum())   # LLM.int8-style: channel > 6 x row rms in >= 6 % of tokens
    ce = v.pow(2).sum(0); top1 = float(ce.max() / ce.sum().clamp_min(1e-30)); ab6 = int(((v.abs() >= 6).float().mean(0) >= 0.06).sum())
    q = lambda x, p: float(torch.quantile(x.float()[:1000000] if x.numel() > 1000000 else x.float(), p))
    return dict(shape=list(t.shape), relerr_q8=round(e8, 6), cos_q8=round(cos8, 8), relerr_bf16=round(eb, 6), absmax=float(a.max()), rms=float(v.pow(2).mean().sqrt()),
                maxrms_mean=round(float(mr.mean()), 3), maxrms_p99=round(q(mr, 0.99), 3), maxrms_max=round(float(mr.max()), 3), kurt=round(kurt, 3), row_kurt_mean=round(float(rk.mean()), 3),
                frac_el_6sig=f6, frac_ch_6sig=round(ch6, 5), outlier_ch_6rms=oc, outlier_ch_abs6=ab6, top1_ch_energy=round(top1, 5), n_ch=v.shape[1], nonfinite=n_bad)

KINDS = dict(ACT=1, DTOP=2, EMBG=3, ROWS=4, BWISH=5, PING=6, PONG=7, BYE=8, HELLO=9, OUT=10, OSET=11, JOIN=12, STATE=13, MIRROR=14, ODROP=15, FILE=16, STEER=17, TELE=18, SREC=19, GUARD=20)   # CX80: OSET/JOIN/STATE = elastic DiLoCo, MIRROR = C3 rows mirror on re-join
KN = {v: k for k, v in KINDS.items()}
NETEM = [0.0, 0.0]   # CX81: [rate Mbit/s, one-way delay ms]; 0 = off
HDR = struct.Struct('!BiiQdd')   # kind, step, mb, nbytes, t_wire (sender clock), t_enq

def patch(npz):   # = cx59.py data54 patch (FineWeb GPT-2 tokens)
    def lt(name='bpe1024'):
        z = np.load(npz, allow_pickle=True)
        d = dict(train=z['train'].astype(np.int64), toklen=z['toklen'].astype(np.int64), tokstr=[], V=len(z['toklen']))
        for sp in ('dev', 'test'):
            d[sp + '_prefix'] = [np.asarray(a, dtype=np.int64) for a in z[sp + '_prefix']]
            d[sp + '_scored'] = [np.asarray(a, dtype=np.int64) for a in z[sp + '_scored']]
        d['train_chars'] = int(d['toklen'][d['train']].sum()); d['cpt'] = d['train_chars'] / len(d['train'])
        return d
    cx16.load_tok = lt

class Hub:
    """all links of one stage; one inbox keyed by kind -> {(step, mb): obj}"""
    def __init__(s, me):
        s.me = me; s.links = {}; s.cv = threading.Condition(); s.inbox = collections.defaultdict(dict)
        s.sent = collections.Counter(); s.nsent = collections.Counter(); s.rcvd = collections.Counter(); s.relay = None; s.stream_dtop = False
        s.lat = []; s.pong = collections.defaultdict(list); s.bye = set(); s.closed = set(); s.lock = threading.Lock()
        s.sendt = collections.Counter(); s.bwb = collections.Counter(); s.bwt = collections.Counter(); s.inj = {}   # CX83 telemetry: time blocked in sendall per peer, large-message bytes/time (bandwidth), injected link delay ms (tests)
    def add(s, peer, sock):
        l_ = Link(s, peer, sock); s.links[peer] = l_; l_.start()   # CX80: start after registration
    def send(s, peer, kind, step, mb, obj):
        s.links[peer].put(KINDS[kind], step, mb, pickle.dumps(obj, protocol=5))
    def broadcast_outer(s, peers, step, index, obj, timeout, cancel=None, elastic=False):
        # Share immutable bytes across all links. Bound OUT only, so heartbeats
        # and guard messages can always be enqueued. Include the in-flight send.
        payload = pickle.dumps(obj, protocol=5)
        failed = set()
        deadline = time.monotonic() + timeout
        with s.cv:
            for peer in peers:
                link = s.links[peer]
                def ready():
                    return (peer in s.closed or (cancel is not None and cancel.is_set()) or
                            not link.outer_bytes or link.outer_bytes + len(payload) <= (64 << 20))
                ok = s.cv.wait_for(ready, timeout=max(0, deadline - time.monotonic()))
                if cancel is not None and cancel.is_set():
                    raise ConnectionAbortedError('DiLoCo exchange cancelled')
                if not ok or peer in s.closed:
                    if elastic:
                        failed.add(peer)
                        continue
                    if not ok:
                        raise TimeoutError(f'DiLoCo send stalled at step {step}, block {index}')
                    raise ConnectionError(f'DiLoCo peer {peer} disconnected at step {step}')
                link.outer_bytes += len(payload)
                link.put(KINDS['OUT'], step, index, payload)
        return failed

    def has(s, kind, key):
        with s.cv: return key in s.inbox[kind]
    def pop(s, kind, key):
        with s.cv: return s.inbox[kind].pop(key)
    def keys(s, kind):
        with s.cv: return sorted(s.inbox[kind].keys())
    def pop_all(s, kind):
        with s.cv: d_ = s.inbox[kind]; s.inbox[kind] = {}; return [(k, v) for k, v in sorted(d_.items())]

class RelayFrame:
    """Forward contiguous pieces of one DTOP frame while it is still arriving.

    Only the sender thread touches the outgoing socket. Views reference the
    receive buffer, so there is no second full copy or per-chunk wire header.
    """
    CHUNK = 128 * 1024

    def __init__(self, size):
        self.data = bytearray(size)
        self.ready = queue.SimpleQueue()

    def __len__(self):
        return len(self.data)

    def receive(self, sock):
        view = memoryview(self.data)
        try:
            for start in range(0, len(view), self.CHUNK):
                chunk = view[start:start + self.CHUNK]
                offset = 0
                while offset < len(chunk):
                    count = sock.recv_into(chunk[offset:])
                    if not count:
                        raise EOFError
                    offset += count
                self.ready.put(chunk)
        finally:
            self.ready.put(None)
        return self.data

    def forward(self, sock):
        sent = 0
        while True:
            chunk = self.ready.get()
            if chunk is None:
                if sent != len(self):
                    # The peer must see EOF, never another header as payload.
                    raise ConnectionAbortedError("truncated DTOP relay")
                return
            sock.sendall(chunk)
            sent += len(chunk)


class Link:
    def __init__(s, hub, peer, sock):
        s.hub = hub; s.peer = peer; s.sock = sock; s.sq = queue.Queue(); s.outer_bytes = 0
        s.ts = threading.Thread(target=s._send_loop, daemon=True); s.tr = threading.Thread(target=s._recv_loop, daemon=True)
    def start(s): s.ts.start(); s.tr.start()
    def put(s, k, st, mb, b): s.sq.put((k, st, mb, b, time.time()))
    def _send_loop(s):
        while True:
            it = s.sq.get()
            if it is None: break
            if isinstance(it, threading.Event):
                it.set()
                continue
            k, st, mb, b, te = it
            if NETEM[0] and k not in (KINDS['PING'], KINDS['PONG']): time.sleep(len(b) * 8 / (NETEM[0] * 1e6))   # CX81 netem: per-link serialisation
            tw = time.time()
            if s.hub.inj.get(s.peer): time.sleep(s.hub.inj[s.peer] / 1000.0)   # CX83 test hook: artificial link latency (netem stand-in)
            if k == KINDS['PONG']: t0, t1 = pickle.loads(b); b = pickle.dumps((t0, t1, tw), protocol=5)
            t_a = time.time()
            try:
                header = HDR.pack(k, st, mb, len(b), tw, te)
                if isinstance(b, RelayFrame):
                    s.sock.sendall(header)
                    b.forward(s.sock)
                else:
                    s.sock.sendall(header + b)
            except OSError:
                if isinstance(b, RelayFrame):
                    try: s.sock.shutdown(socket.SHUT_RDWR)
                    except OSError: pass
                with s.hub.cv:
                    if s.hub.links.get(s.peer) is s:
                        s.hub.closed.add(s.peer)
                    s.hub.cv.notify_all()
                break
            if k == KINDS['OUT']:
                with s.hub.cv:
                    s.outer_bytes = max(0, s.outer_bytes - len(b))
                    s.hub.cv.notify_all()
            dt_a = time.time() - t_a
            with s.hub.lock:
                s.hub.sent[(KN[k], s.peer)] += HDR.size + len(b); s.hub.nsent[(KN[k], s.peer)] += 1; s.hub.sendt[s.peer] += dt_a
                if len(b) >= 65536: s.hub.bwb[s.peer] += len(b); s.hub.bwt[s.peer] += dt_a
    def _rx(s, n):
        buf = bytearray(n); mv = memoryview(buf); got = 0
        while got < n:
            r = s.sock.recv_into(mv[got:], n - got)
            if r == 0: raise EOFError
            got += r
        return buf
    def _recv_loop(s):
        h = s.hub
        try:
            while True:
                k, st, mb, n, tw, te = HDR.unpack(s._rx(HDR.size)); kn = KN[k]
                relay = kn == 'DTOP' and h.relay is not None
                if relay and h.stream_dtop and n > RelayFrame.CHUNK:
                    frame = RelayFrame(n)
                    h.links[h.relay].put(k, st, mb, frame)
                    b = frame.receive(s.sock)
                    del frame
                else:
                    b = s._rx(n)
                    if relay: h.links[h.relay].put(k, st, mb, bytes(b))
                tr = time.time()
                with h.lock: h.rcvd[(kn, s.peer)] += HDR.size + n
                if kn == 'PING': s.sq.put((KINDS['PONG'], st, mb, pickle.dumps((pickle.loads(b), tr), protocol=5), tr)); continue
                if kn == 'PONG': t0, t1, t2 = pickle.loads(b); h.pong[s.peer].append((t0, t1, t2, tr)); continue
                if kn not in ('BYE', 'HELLO'): h.lat.append((kn, s.peer, st, mb, n, tw, tr))
                obj = pickle.loads(b)
                def _dl(kn=kn, st=st, mb=mb, obj=obj, peer=s.peer):
                    with h.cv:
                        if kn == 'BYE': h.bye.add(peer)
                        else: h.inbox[kn][(st, mb)] = obj
                        h.cv.notify_all()
                if NETEM[1] > 0: threading.Timer(NETEM[1] / 1000.0, _dl).start()   # CX81 netem: one-way delay
                else: _dl()
        except (EOFError, OSError, struct.error):
            pass
        finally:
            with h.cv:
                if h.links.get(s.peer) is s: h.closed.add(s.peer)   # CX80: a link replaced by a re-join must not mark the new one closed (always true without re-joins)
                h.cv.notify_all()
    def close(s, timeout=60):
        s.sq.put(None); s.ts.join(timeout=timeout)
        try: s.sock.shutdown(socket.SHUT_RDWR)
        except OSError: pass
        s.sock.close()

def close_network(hubs, deadline):
    """Announce completion on both networks before waiting on either one."""
    links = []
    for h in hubs:
        with h.cv:
            peers = dict(h.links)
            for q in peers:
                h.send(q, 'BYE', 0, 0, None)
            links.append((h, peers))
    for h, peers in links:
        with h.cv:
            if not h.cv.wait_for(lambda: peers.keys() <= (h.bye | h.closed),
                                 timeout=max(0, deadline - time.monotonic())):
                print('Shutdown missing BYE from', sorted(peers.keys() - h.bye - h.closed),
                      file=sys.stderr, flush=True)
        for link in peers.values():
            link.close(timeout=max(0, deadline - time.monotonic()))


def tune(sk):
    sk.settimeout(None); sk.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    for o in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        try: sk.setsockopt(socket.SOL_SOCKET, o, 16 << 20)
        except OSError: pass
    return sk

def auth_key(c):   # CX84 (H5): per-run shared secret (file on the pod, never in the cfg / checkpoint / logs); None = no authentication (old behaviour)
    f_ = c.get('auth_file')
    if not f_: return None
    k_ = open(f_, 'rb').read().strip(); assert len(k_) >= 16, 'auth_file too short'; return k_
def auth_connect(sk, key, tag):   # client: read the server nonce, answer HMAC(key, nonce | tag)
    if key is None: return
    import hmac
    sk.settimeout(30); n_ = b''
    while len(n_) < 16:
        x_ = sk.recv(16 - len(n_))
        if not x_: raise OSError('auth: eof')
        n_ += x_
    sk.sendall(tag + hmac.new(key, n_ + tag, hashlib.sha256).digest()); sk.settimeout(None)
def auth_accept(sk, key, nhdr):   # server: send a nonce, read nhdr header bytes + the 32-byte HMAC, verify; -> header bytes (raises OSError on a bad / slow peer)
    import hmac
    sk.settimeout(30)
    n_ = os.urandom(16) if key is not None else b''
    if key is not None: sk.sendall(n_)
    want = nhdr + (32 if key is not None else 0); b = b''
    while len(b) < want:
        x_ = sk.recv(want - len(b))
        if not x_: raise OSError('auth: eof')
        b += x_
    if key is not None and not hmac.compare_digest(b[nhdr:], hmac.new(key, n_ + b[:nhdr], hashlib.sha256).digest()): raise OSError('auth: bad hmac')
    sk.settimeout(None); return b[:nhdr]

def connect_all(c, p, peers, hub):
    """peer q > p: connect to hosts[q]; peer q < p: accept on lport (HELLO carries the sender stage)"""
    AK = auth_key(c)
    low = [q for q in peers if q < p]; high = [q for q in peers if q > p]; ls = None
    if low:
        ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM); ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        ls.bind((os.environ.get('AF_BIND_ADDRESS', '127.0.0.1'), int(c['lport']))); ls.listen(16); ls.settimeout(c.get('accept_timeout', 1800)); print('stage', p, 'listening on', c['lport'], flush=True)
    for q in high:
        host, port = c['hosts'][q]; t0 = time.time()
        while True:
            try: sk = socket.create_connection((host, int(port)), timeout=10); break
            except OSError:
                if time.time() - t0 > c.get('accept_timeout', 1800): raise
                time.sleep(1)
        if AK is not None: auth_connect(sk, AK, struct.pack('!i', p))   # CX84: answer the challenge of the listener first
        tune(sk); sk.sendall(struct.pack('!i', p)) if AK is None else None; hub.add(q, sk); print('stage', p, 'connected to', q, host, port, flush=True)
    while len([q for q in low if q in hub.links]) < len(low):
        sk, addr = ls.accept()
        try: b = auth_accept(sk, AK, 4)   # CX84 (H5/M8): a stray / unauthenticated connection (public pod port) is dropped instead of hanging the accept loop or posing as a stage
        except OSError as e_:
            print('stage', p, 'rejected connection from', addr, repr(e_)[:80], flush=True)
            try: sk.close()
            except OSError: pass
            continue
        tune(sk); q = struct.unpack('!i', b)[0]
        if q not in low or q in hub.links:
            print('stage', p, 'rejected hello', q, addr, flush=True); sk.close(); continue
        hub.add(q, sk); print('stage', p, 'accepted', q, addr, flush=True)
    if ls is not None: ls.close()

def pack_stage_feedback(pred, generator):
    """Stochastic q4 with two codes per byte and an FP32 scale per token."""
    v = pred.detach().float()
    a = v.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    u = (v + a) / (2 * a) * 15
    lo = u.floor()
    r = torch.rand(u.shape, generator=generator, device=u.device, dtype=u.dtype)
    codes = (lo + (r < u - lo)).clamp_(0, 15).to(torch.uint8)
    packed = codes[..., ::2] | (codes[..., 1::2] << 4)
    return ('stage4', a.cpu().numpy(), packed.cpu().numpy())


def pack(t, wire):
    t = t.detach()
    if wire == 'b16z':   # CX81: bf16 + byte-plane split + zstd-1 (lossless vs wire 'b16')
        import zstandard as _zs   # byte planes split on the device (cheap), zstd on the host
        v_ = t.to(torch.bfloat16).contiguous().view(torch.int16).reshape(-1).to(torch.int32)
        pl = torch.cat([(v_ & 255).to(torch.uint8), ((v_ >> 8) & 255).to(torch.uint8)]).cpu().numpy()
        return ('b16z', tuple(t.shape), _zs.ZstdCompressor(level=1).compress(pl.tobytes()))
    if wire == 'fp32z':   # CX81b: fp32 + 4 byte planes + zstd-1 (lossless)
        import zstandard as _zs
        v_ = t.float().contiguous().view(torch.int32).reshape(-1).to(torch.int64) & 0xFFFFFFFF
        pl = torch.cat([((v_ >> (8 * k)) & 255).to(torch.uint8) for k in range(4)]).cpu().numpy()
        return ('fp32z', tuple(t.shape), _zs.ZstdCompressor(level=1).compress(pl.tobytes()))
    if wire == 'q8h':   # CX81: C3 8-bit + outlier channels in bf16
        v = t.float(); shp = tuple(v.shape); Dn = shp[-1]; v2 = v.reshape(-1, Dn)
        rms = v2.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-30)
        oc = ((v2.abs() > 6 * rms).float().mean(0) >= 0.06).nonzero().flatten()
        keep = torch.ones(Dn, dtype=torch.bool, device=v.device); keep[oc] = False
        vk = v2[:, keep]; a = vk.abs().amax(-1, keepdim=True).clamp_min(1e-30); cq = ((vk + a) / (2 * a) * 255).round().clamp_(0, 255).to(torch.uint8)
        return ('q8h', shp, a.cpu().numpy(), cq.cpu().numpy(), oc.cpu().numpy().astype(np.int32), v2[:, oc].to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy())
    if wire == 'q8':   # CX68 F39 (= CX71 q8): per-token absmax int8 RTN, fp32 scale (F42: fp16 scale underflowed/overflowed: DTOP ~1e-6 is subnormal in fp16, ACT outliers can exceed 65504); receiver sees the dequantised tensor
        v = t.float(); a = v.abs().amax(-1, keepdim=True).clamp_min(1e-30); cq = ((v + a) / (2 * a) * 255).round().clamp_(0, 255).to(torch.uint8)
        return ('q8', tuple(t.shape), a.cpu().numpy(), cq.cpu().numpy())
    if wire == 'bf16' and t.dtype in (torch.float32, torch.bfloat16): return ('b16', t.to(torch.bfloat16).view(torch.int16).cpu().numpy())
    if t.dtype == torch.bfloat16: t = t.float()  # NumPy cannot represent native bf16.
    return ('raw', t.cpu().numpy())
def unpack(o, dev):
    if o[0] == 'stage4':
        a = torch.from_numpy(o[1]).to(dev)
        k = torch.from_numpy(o[2]).to(dev)
        return torch.stack((k & 15, k >> 4), dim=-1).flatten(-2).float() / 15 * 2 * a - a
    if o[0] == 'b16z':   # CX81
        import zstandard as _zs
        _, shp, cb = o; n_ = int(np.prod(shp)); pl = torch.from_numpy(np.frombuffer(_zs.ZstdDecompressor().decompress(cb), dtype=np.uint8).copy()).to(dev).to(torch.int32)
        x_ = pl[:n_] | (pl[n_:] << 8); x_ = ((x_ + 32768) % 65536 - 32768).to(torch.int16)
        return x_.view(torch.bfloat16).reshape(shp).float()
    if o[0] == 'fp32z':   # CX81b
        import zstandard as _zs
        _, shp, cb = o; n_ = int(np.prod(shp)); pl = torch.from_numpy(np.frombuffer(_zs.ZstdDecompressor().decompress(cb), dtype=np.uint8).copy()).to(dev).to(torch.int64)
        x_ = pl[:n_] | (pl[n_:2 * n_] << 8) | (pl[2 * n_:3 * n_] << 16) | (pl[3 * n_:] << 24); x_ = ((x_ + 2**31) % 2**32 - 2**31).to(torch.int32)
        return x_.view(torch.float32).reshape(shp)
    if o[0] == 'q8h':   # CX81
        _, shp, a, cq, oc, ob = o; Dn = shp[-1]; oc_t = torch.from_numpy(oc.astype(np.int64)).to(dev); keep = torch.ones(Dn, dtype=torch.bool, device=dev); keep[oc_t] = False
        a_ = torch.from_numpy(a).to(dev).float(); dq = torch.from_numpy(cq).to(dev).float() / 255 * 2 * a_ - a_
        out = torch.zeros(dq.shape[0], Dn, device=dev); out[:, keep] = dq
        if oc_t.numel(): out[:, oc_t] = torch.from_numpy(ob).to(dev).view(torch.bfloat16).float()
        return out.reshape(shp)
    if o[0] == 'q8':
        _, shp, a, cq = o; a = torch.from_numpy(a).to(dev).float(); return torch.from_numpy(cq).to(dev).reshape(shp).float() / 255 * 2 * a - a
    if o[0] == 'b16': return torch.from_numpy(o[1]).to(dev).view(torch.bfloat16).float()
    return torch.from_numpy(np.ascontiguousarray(o[1])).to(dev)

def quant_r(w, bits, r):   # = cx55core.quant with the uniform draw r supplied (drawn earlier from qgen in the single-process order)
    a = w.abs().amax(-1, keepdim=True).clamp_min(1e-30); n = 2 ** bits - 1; u = (w + a) / (2 * a) * n
    lo = u.floor(); return (lo + (r < (u - lo)).to(u.dtype)) / n * 2 * a - a

class GpuMon:
    def __init__(s, device="cuda"):
        s.v = []; s.p = None; s.stopping = False
        try:
            # nvidia-smi ignores CUDA_VISIBLE_DEVICES. Select the actual stage
            # by UUID, since process-local cuda:0 need not be physical GPU 0.
            uuid = str(torch.cuda.get_device_properties(torch.device(device)).uuid)
            gpu = uuid if uuid.startswith(('GPU-', 'MIG-')) else 'GPU-' + uuid
            s.p = subprocess.Popen(['nvidia-smi', '-i', gpu, '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits', '-lms', '500'], stdout=subprocess.PIPE, text=True)
            threading.Thread(target=s._rd, daemon=True).start()
        except Exception as exc:
            print(f'GPU monitoring unavailable: {exc}', file=sys.stderr, flush=True)
            s.p = None
    def _rd(s):
        for line in s.p.stdout:
            try: u, mm = line.strip().split(','); s.v.append((time.time(), float(u), float(mm)))
            except ValueError:
                print(f'Invalid nvidia-smi sample: {line.strip()[:120]}', file=sys.stderr, flush=True)
        if not s.stopping:
            print(f'nvidia-smi stopped unexpectedly (exit {s.p.poll()})', file=sys.stderr, flush=True)
    def stop(s):
        s.stopping = True
        if s.p is not None: s.p.terminate()

def main(p, outp, cfg):
    from contextlib import ExitStack
    with ExitStack() as cleanup:
        return _train(p, outp, cfg, cleanup)


def stage_model(c, groups, own, stage, top):
    """Initialize in reference RNG order on the host. Transfer only local weights."""
    keep = {i for g in own for i in groups[g]}
    # Legacy wrappers expect complete modules before placement.
    partial = c.get("free", 1) and not (c["share"] or c["ls"] or c.get("cutnorm"))
    data, model = C.build(dict(c, device="cpu"), keep_layers=keep if partial else None)
    if c.get("free", 1):
        for i in range(len(model.layers)):
            if i not in keep:
                model.layers[i] = torch.nn.Identity()  # preserve global checkpoint indices
        # Each end keeps its own copy of the tied table. Middle stages need neither.
        if stage != 0:
            model.tok_embeddings = torch.nn.Identity()
        if stage != top:
            model.output = model.norm = torch.nn.Identity()
    return data, model.to(c["device"])


def _train(p, outp, cfg, cleanup):
    c = dict(C.DEF_NET); c.update(cfg)   # merged core: exact CX68 cx55core defaults
    C.reject_archived_settings(cfg)
    C.auto_rfdfix(c, 'solnet')   # REVIEW_2 #1
    _k76 = C.net_default_K(cfg, len(c['hosts']))   # core F76: default K = number of stages; K > stages needs allow_intra_gpu_decoders
    if _k76 is not None: c['K'] = _k76
    import manifest as MFT
    MFT.validate_network(cfg, C.DEF, C.DEF_NET)
    c.setdefault('perm', 1)
    if c['perm'] not in (0, 1):
        raise ValueError('perm must be 0 or 1')
    for option in ('e1', 'e1once', 'syncrb', 'abr_corr', 'abr_emb', 'qknorm', 'sync'):
        if cfg.get(option, 0) not in (0, 1):
            raise ValueError(f'{option} must be 0 or 1')
    if cfg.get('abr', 'auto') not in ('auto', 0, 1):
        raise ValueError('abr must be auto, 0 or 1')
    if c.get('guard') not in ('', 0, 1, '0', '1'):
        raise ValueError('Network guard must be 0 or 1')
    C.resolve_wperp(c)
    if c['wperp'] not in (0, 1):
        raise ValueError('Network wperp supports prediction-only projection (0 or 1)')
    import bguard
    guarded = bguard.on(c)
    if guarded:
        if not c.get('sync', 1):
            raise ValueError('Network guard requires lockstep (sync=1)')
        dl = c.get('diloco') or {}
        if int(dl.get('R', 1)) > 1:
            if dl.get('join_step'):
                raise ValueError('Guarded DiLoCo recovers all replicas together, no partial rejoin')
            if dl.get('elastic'):
                print('GUARD using fixed membership and global rollback instead of elastic rejoin', flush=True)
            c['diloco'] = dict(dl, elastic=0)
        if int((c.get('ckpt') or {}).get('every', 0)) <= 0:
            raise ValueError('Network guard requires ckpt.every > 0')
        if c.get('gd_safe', 'auto') != 'auto':
            raise ValueError('Network recovery uses supervisor LR damping, not a body replacement')
    raw = C.resolve_raw(cfg, c)
    C.resolve_abr(cfg, c)
    # DA1 is one-shot E1. ABR owns the correction if both are requested.
    da1 = bool(c.get('e1') and not c['abr'])
    if da1 and (not c.get('e1once') or c.get('e1b') or c.get('e1x0')):
        raise ValueError('Network E1 supports DA1 only (e1once=1, e1b=0, e1x0=0)')
    correct_body = da1 or bool(c['abr'])
    immediate = c['adelay'] == 0
    if immediate:
        if not c.get('sync', 1):
            raise ValueError('Immediate anchors require sync=1')
        c.setdefault('syncrb', 1)
    subtract_prediction = da1 or (not immediate and bool(c.get('abr_corr')))
    if correct_body and not c.get('sync', 1):
        raise ValueError('Delayed ABR or DA1 requires lockstep (sync=1) for delivery on the scheduled update')
    _e76 = C.net_layout_error(c, len(c['hosts']))
    if _e76: sys.stderr.write(_e76 + '\n'); sys.stderr.flush(); print(json.dumps(dict(FTEXIT=78, stage=p, why=_e76)), flush=True); sys.exit(78)
    _ne = c.get('netem'); NETEM[0] = float(_ne[0]) if _ne else 0.0; NETEM[1] = float(_ne[1]) if _ne else 0.0   # CX81
    required = dict(proxy='none' if raw else 'tf', bc='top', astale=0, clip='group', pdist=0, pcond=0,
                    pnorm='raw', repe=1, rrows=0, rlen=0, rslot='rand', rrsel='rr', repg=None)
    bad = [key for key, value in required.items() if c[key] != value]
    bad.extend(key for key in ('ajit', 'ajitg', 'adj', 'ajln', 'athr', 'ancg',
                                'abody', 'binj', 'bpfin', 'orcg') if c[key])
    if c['adelay'] not in (0, 1):
        bad.append('adelay')
    if not raw and (not c['mem54'] or not c['rfd']):
        bad.append('mem54/rfd')
    if bad:
        raise ValueError('Unsupported network trainer settings: ' + ', '.join(bad))
    import diloco_core as outer
    outer.validate_transport(c.get('diloco') or {})
    dev = c['device']; torch.set_num_threads(c['threads']); cuda = torch.device(dev).type == 'cuda'
    if cuda and torch.device(dev).index is not None:
        torch.cuda.set_device(dev)
    P = len(c['hosts']); top = P - 1; sync = bool(c.get('sync', 1)); MB = int(c.get('mb', 1)); W = int(c.get('W', 2)); wire = c.get('wire', 'fp32')
    FL = float(c.get('fl', 1.0)) if c.get('fix', 'none') == 'fisher' else 0.0; dmode = c.get('dtop', 'relay')
    stream_dtop = bool(c.get('stream_dtop', 0))
    lookahead = bool(c.get('top_lookahead', 0))
    if stream_dtop and (dmode != 'relay' or P < 3):
        raise ValueError('stream_dtop needs a relay path of at least three stages')
    if lookahead and (not sync or MB < 2 or P < 2):
        raise ValueError('top_lookahead requires multiple synchronous stages and microbatches')
    if not 1 <= MB <= c['B'] or (not sync and MB != 1):
        raise ValueError('mb must be between 1 and B, and 1 for async training')
    WB, WR, ELAG = c.get('wire_bw', wire), c.get('wire_rows', 'fp32'), int(c.get('elag', 0))   # CX68 F42: BWISH wire; ROWS wire ('q8d' = 8-bit delta vs a mirror both sides keep); elag=1: ROWS one step stale
    WE = c.get('wire_embg', 'fp32')   # CX81b: EMBG wire (default fp32 = unchanged)
    WA, WD = c.get('wire_act', wire), c.get('wire_dt', wire)   # CX68 F39: per-message wire formats (default = wire, unchanged)
    # Intermediate stages train from activations and feedback alone.
    tr = np.load(c['train'], mmap_mode='r') if p in (0, top) else None
    tr_ext = np.load(c['ext_train'], mmap_mode='r') if (c.get('ext_train') and p in (0, top)) else None   # AF124M 100x->110x continuation: fresh per-replica slice for steps > the scheduled 'steps'
    G = C.groups_of(c['nl'], c['K'], c['cuts']); K = len(G)
    split = c.get('stages') or [round((i + 1) * K / P) - round(i * K / P) for i in range(P)]
    if len(split) != P or sum(split) != K or min(split) < 1 or not all(G):
        raise ValueError("Each stage must own at least one nonempty layer group. Check stages and cuts.")
    switch = C.stage_switch(c, K, P)
    bnd = [sum(split[:i]) for i in range(P + 1)]; own = list(range(bnd[p], bnd[p + 1]))
    feedback_groups = [g for g in own if g < K - 1]
    dg = [] if raw else feedback_groups
    dl = c.get('diloco') or {}
    if dl.get('pipeline') and any(sum(map(len, G[a:b])) < dl.get('fragments', 1)
                                  for a, b in zip(bnd, bnd[1:])):
        raise ValueError('diloco.fragments exceeds layers on a stage')
    print(json.dumps(dict(stage=p, LAYOUT=dict(nl=c['nl'], K=K, groups_per_stage=split, layers_per_group=[len(g_) for g_ in G], decoders_total=0 if raw else K - 1, decoders_here=len(dg), intra_gpu_decoders=0 if raw else K - P))), flush=True)   # core F76
    d, m = stage_model(c, G, own, p, top)
    predictor = C.StagePredictor(c, dev) if switch and p == top else None
    MFT.start(cfg, c, 'net', p, outp)   # core F81: manifest before step 1; resume identity check (exit 79)
    with torch.random.fork_rng(devices=[]):   # = cx55core.Local proxy init (all K-1 built in order, identical init on every stage)
        torch.manual_seed(c['seed'] + 5151)
        prox = torch.nn.ModuleList() if raw else torch.nn.ModuleList([C.Proxy(c['proxy'], m.params.dim, c['ptaps'], (c['pdimg'][_] if c['pdimg'] else c['pdim']), c['L'], c['pcond'], c['pwin'], c['pnoattn']) for _ in range(K - 1)])
    if c.get('pffn'): _oMA = C.ModelArgs
    if c.get('pffn'):   # CX79 pffn (= CX69 pf): rebuild the decoders with FFN hidden width x pffn (same seed; init differs from pffn=0, off path untouched)
        _dp = c['pdim']; _hd = max(4, 4 * int(round(c['pffn'] * 4 * ((int(2 * 4 * _dp / 3) + 3) // 4) / 4))); C.ModelArgs = lambda **kw: _oMA(**kw, hidden_dim=_hd)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(c['seed'] + 5151); prox = torch.nn.ModuleList([C.Proxy(c['proxy'], m.params.dim, c['ptaps'], c['pdim'], c['L'], c['pcond'], c['pwin'], c['pnoattn']) for _ in range(K - 1)])
        C.ModelArgs = _oMA
    for g in range(len(prox)):
        if g not in dg: prox[g] = torch.nn.Identity()
    prox.to(dev, next(m.parameters()).dtype)
    print(json.dumps(dict(stage=p, body_params=sum(q.numel() for q in m.parameters()),
                          decoder_params=sum(q.numel() for q in prox.parameters()),
                          startup_peak_bytes=torch.cuda.max_memory_allocated(dev) if cuda else None)), flush=True)
    popt = torch.optim.AdamW([q for g in dg for q in prox[g].parameters()], lr=c['plr'], betas=(0.9, 0.95), weight_decay=0.0) if dg else None
    DL = c.get('diloco') or {}; RR = int(DL.get('R', 1)); RID = int(DL.get('rid', 0)); RO = 1000 * RID if RR > 1 else 0   # CX68 F33: replica r: +1000r on qgen/replay seeds, own data draws
    # ---- CX80 fault tolerance (cfg ft = {peer_timeout, hb, hb_s, outer_wait, join_timeout, join_connect_s, verify}; absent = unchanged) ----
    SHAT = []   # CX80c: running sha256 sidecar threads
    FT = c.get('ft') or {}; PT = float(FT.get('peer_timeout', 0) or 0); HBS = dict(step=int(c.get('resume_step') or 0), phase='init', members=None)
    def hb_write():
        if not FT.get('hb'): return
        try:
            tmp_ = FT['hb'] + '.tmp'; open(tmp_, 'w').write(json.dumps(dict(HBS, pid=os.getpid(), stage=p, rid=RID, t=round(time.time(), 2)))); os.replace(tmp_, FT['hb'])
        except OSError: pass
    shutdown_deadline = None
    def drain_checksums(deadline):
        for thread in list(SHAT):
            thread.join(timeout=max(0, deadline - time.monotonic()))
            if thread.is_alive():
                print('Checkpoint checksum unfinished at shutdown', file=sys.stderr, flush=True)
    def ft_exit(code, **kw):   # 75 = peer lost / timeout, 76 = re-join failed, 78 = bad checkpoint, 3 = non-finite
        HBS['phase'] = 'exit%d' % code; print(json.dumps(dict(FTEXIT=code, stage=p, rid=RID, step=HBS['step'], **kw)), flush=True); hb_write()
        drain_checksums(shutdown_deadline or time.monotonic() + 120)
        os._exit(code)
    if FT.get('hb'):
        def _hb():
            while True: hb_write(); time.sleep(float(FT.get('hb_s', 5)))
        threading.Thread(target=_hb, daemon=True).start()
    assert sync or (RR == 1 and not c.get('resume_step') and not (c.get('ckpt') or {}).get('every')), 'F32/F33: DiLoCo, ckpt and resume are lockstep-only'
    rb = {g: collections.deque(maxlen=c['rep']) for g in dg}; rrng = np.random.RandomState(c['seed'] + 5577 + RO)
    ANCPU = int(c.get('ancpu', 0)); ACK = int(c.get('actckpt', 0)); MEMP = int(c.get('memprof', 0))   # CX68 F36: anchor snapshot + pending anchor items on host; per-layer activation ckpt; memory probes
    MST = set(c.get('mstat') or []); MSV = set(c.get('msave') or []); MSD = c.get('msgdir', 'msgs'); DCOS = int(c.get('dcos', 0)); DCE = int(c.get('dcos_every', 20)); PEV = int(c.get('pevery', 0)); GNL = int(c.get('gnlog', 0))
    if MSV: os.makedirs(MSD, exist_ok=True)
    def mstat(kind, s_, t_, extra=''):   # CX79
        if s_ not in MST: return
        r_ = _mstats(t_, 0); r_.update(kind=kind + extra, step=s_, stage=p); st['mstat'].append(r_); print(json.dumps(dict(MSTAT=r_)), flush=True)
        if s_ in MSV:
            v_ = t_.detach()[:2] if t_.dim() == 3 else t_.detach(); fn_ = os.path.join(MSD, 'p%d_%s%s_s%d' % (p, kind, extra, s_))
            np.save(fn_ + '.bf16.npy', v_.to(torch.bfloat16).view(torch.int16).cpu().numpy())
            vf = v_.float(); a_ = vf.abs().amax(-1, keepdim=True).clamp_min(1e-30); np.save(fn_ + '.q8codes.npy', ((vf + a_) / (2 * a_) * 255).round().clamp_(0, 255).to(torch.uint8).cpu().numpy()); np.save(fn_ + '.q8scale.npy', a_.cpu().numpy())
    PINA = int(c.get('pinasync', 0))   # CX68 F41: host offload via async D2H into pinned buffers (stream-ordered; was blocking pageable copy + pin) -- same values, off = unchanged
    def d2h(t_): b_ = torch.empty(t_.shape, dtype=t_.dtype, pin_memory=True); b_.copy_(t_, non_blocking=True); return b_
    def hcpu(t_):
        if not (ANCPU and t_ is not None and t_.is_cuda): return t_
        return d2h(t_.detach()) if PINA else t_.detach().to('cpu').pin_memory()
    def snap_layer(li):
        if ANCPU and PINA and cuda:
            l_ = copy.deepcopy(m.layers[li])
            for q_ in l_.parameters(): q_.data = d2h(q_.data)
            return l_
        return copy.deepcopy(m.layers[li]).to('cpu') if ANCPU else copy.deepcopy(m.layers[li])
    def hdev(t_): return t_.to(dev, non_blocking=True) if (ANCPU and t_ is not None) else t_
    RBCPU = int(c.get('rbcpu', 0))   # CX68 (F31): 1 = replay entries kept in pinned host RAM as bf16 (memory-only; 0 = unchanged GPU path)
    def rb_put(e):
        if not RBCPU: return e
        cv = (lambda x: x.to(torch.bfloat16)) if RBCPU == 1 else (lambda x: x)   # CX68 F36: rbcpu=2 keeps the dtype (exact), 1 = bf16 (F31)
        return tuple(None if t_ is None else ((d2h(cv(t_.detach())) if PINA else cv(t_.detach()).to('cpu').pin_memory()) if t_.is_cuda else cv(t_.detach()), t_.dtype) for t_ in e)
    def rb_get(e):
        if not RBCPU: return e
        return tuple(None if t_ is None else t_[0].to(dev, non_blocking=True).to(t_[1]) for t_ in e)
    qgen = torch.Generator(device=dev); qgen.manual_seed(c['seed'] + 4242 + RO)
    units = [[q for li in G[g] for q in m.layers[li].parameters()] for g in own]
    if p == top: units.append([m.output.weight, m.norm.weight])
    opt = torch.optim.AdamW([q for u in units for q in u], lr=c['lr'], betas=(0.9, 0.95), weight_decay=0.1)
    B, L, UNIT, BX = c['B'], c['L'], c['unit'], c['bx']; steps = int(BX * UNIT) // (B * L); wu = max(1, steps // 20); NTOK = B * L
    if c.get('wu') is not None: wu = max(1, int(c['wu']))   # CX84 (H6): explicit warm-up steps (absent = legacy steps // 20)
    LRF = float(c.get('lrfloor') or 0.0)   # CX84 (H6): cosine floor as a fraction of the peak lr (absent / 0 = legacy cosine to 0)
    for k_ in ('ancs', 'plr2', 'repoff'):
        assert k_ not in c, 'cfg %r is a CX82 single-process schedule key the net trainer does not implement: give it as a steering v0 knob (steer.initial)' % k_
    marks = {int(k * UNIT // (B * L)): k for k in (1, 2, 5, 10, 20, 40) if k <= BX}; marks[steps] = BX
    for f in c['evalfr']: marks.setdefault(max(1, int(f * steps)), round(f * BX, 4))
    S = min(steps, c.get('nsteps') or steps); marks.setdefault(S, round(S / steps * BX, 4))
    # ---- AF124M 100x->110x continuation (ext_*): run past the scheduled 'steps' (data, lr schedule and step-<=steps maths unchanged)
    EXT_STOP = int(c.get('ext_stop') or 0); EXT_CK = set(int(x_) for x_ in (c.get('ext_ckpt') or []))
    EXT_NS = int(c.get('ext_steps') or max(0, EXT_STOP - steps))   # fresh-slice steps available (= windows // B); ext_steps lets the replay arm (ext_stop == steps) carry the ext data too
    if EXT_STOP:
        S = EXT_STOP
        if S > steps:
            assert c.get('ext_lr_hold') and c.get('ext_train'), 'ext_stop > steps needs ext_lr_hold and ext_train (else the cosine would rise again / the sampler would run out of windows)'
            assert tr_ext is not None or p not in (0, top)
        marks.setdefault(S, round(S * B * L / UNIT, 6))
    # A checkpoint saved AT S (ext_ckpt) must be resumable: the top has already sent ROWS up to S + 1 + ELAG (those rows are in the checkpoint's pending set), so keep sending them past S when the ext data covers them
    RLIM = S + 1 + ELAG if (S in EXT_CK and c.get('ext_train') and S + 1 + ELAG <= steps + EXT_NS) else S
    for st_ in (c.get('ext_marks') or []): marks.setdefault(int(st_), round(int(st_) * B * L / UNIT, 6))   # snapshot steps (multiples of H so every replica holds the synced weights)
    for x_ in c.get('xmarks', []): marks.setdefault(max(1, int(x_ * UNIT // (B * L))), x_)
    # ---- CX83 live schedule steering (lockstep): knobs of the current step in SK ({} = legacy path), version chain in RT
    SK = {}; RT = None; plr_on = [True]; ACN = [0]; EV = 0
    if c.get('steer'):
        assert sync, 'steering is lockstep-only'
        RT = SL.SteerRT(c['steer'], SL.Geo(UNIT, B, L, RR, steps), 'net', stage=p, reader=(p == 0), rid=RID, rmode=(RR > 1)); RT.resolved_log(); EV = RT.eval_every   # CX84 (C1): R>1 = consensus at the outer sync (leader = lowest present replica), see steerlib leader_payload
        EVNB, EVBE = int(c['steer'].get('eval_nb', 4)), int(c['steer'].get('eval_be', B))
        if EV:   # fixed held-out windows of the DEV split (never trained on), identical for every run / branch / seed
            _fl = np.concatenate([np.concatenate([a_, b_]) for a_, b_ in zip(d['dev_prefix'], d['dev_scored'])]).astype(np.int64); _nw = len(_fl) // (L + 1)
            assert _nw >= EVNB * EVBE, 'dev split has only %d windows of %d tokens (need %d)' % (_nw, L + 1, EVNB * EVBE)
            _ew = _fl[:EVNB * EVBE * (L + 1)].reshape(EVNB * EVBE, L + 1); EX, EY = _ew[:, :-1], _ew[:, 1:]; EUX = np.unique(EX)
            ECH = [int(d['toklen'][EY[j * EVBE:(j + 1) * EVBE]].sum()) for j in range(EVNB)]
            ECHS = [int(d['toklen'][EY[i]].sum()) for i in range(EVNB * EVBE)]
    if tr is not None:
        IXF = C.window_sampler(len(tr), L, B, steps, c['seed'], RR, RID, int(c.get('perm', 1)))   # perm=1 (default): per-replica non-repeating windows (= diloco.py / backprop control); perm=0: old with-replacement draws
        print(json.dumps(dict(DATA_SAMPLER=dict(perm=int(c.get('perm', 1)), shard_tokens=len(tr), windows=(len(tr) - 1) // L, steps=steps, B=B, rid=RID, R=RR))), flush=True)
    if tr_ext is not None:
        IXE = C.window_sampler(len(tr_ext), L, B, EXT_NS, c['seed'], RR, RID, int(c.get('perm', 1)))   # same recipe as the original data order, on the fresh slice, indexed by s - steps
        print(json.dumps(dict(EXT_SAMPLER=dict(shard_tokens=len(tr_ext), windows=(len(tr_ext) - 1) // L, steps=EXT_NS, B=B, rid=RID, R=RR))), flush=True)
    def toks(s_):
        if s_ > steps and tr_ext is not None: return np.stack([tr_ext[i:i + L + 1] for i in IXE(s_ - steps)]).astype(np.int64)
        return np.stack([tr[i:i + L + 1] for i in IXF(s_)]).astype(np.int64)
    def batch(s_):
        if tr is None: return None, None
        xy = torch.from_numpy(toks(s_)).to(dev); return xy[:, :-1].contiguous(), xy[:, 1:].contiguous()
    def lr_at0(s_):
        if s_ > steps and c.get('ext_lr_hold'): s_ = steps   # ext: hold the lr at its final scheduled value (1e-4 = lrfloor * lr)
        if 'wu' in SK or 'lrfloor' in SK:   # CX83 steer wu / lrfloor (SK empty = the legacy formula below, bit-identical)
            w_ = int(SK.get('wu', wu)); f_ = SK.get('lrfloor', LRF); return c['lr'] * (s_ / w_ if s_ <= w_ else f_ + (1 - f_) * 0.5 * (1 + math.cos(math.pi * (s_ - w_) / max(1, steps - w_))))
        if LRF: return c['lr'] * (s_ / wu if s_ <= wu else LRF + (1 - LRF) * 0.5 * (1 + math.cos(math.pi * (s_ - wu) / max(1, steps - wu))))   # CX84 (H6)
        return c['lr'] * (s_ / wu if s_ <= wu else 0.5 * (1 + math.cos(math.pi * (s_ - wu) / max(1, steps - wu))))
    LD = c.get('lr_damp')   # CX68 F34: [factor, until_step] after a NaN restart (watcher); absent = unchanged
    def lr_at(s_):
        v_ = lr_at0(s_) * LD[0] if LD and s_ <= LD[1] else lr_at0(s_)
        if 'lr_mult' in SK: v_ = v_ * SK['lr_mult']   # CX83 steer lr_mult (SK is {} unless steered)
        return v_
    fc, fs = m.freqs_cos[:L], m.freqs_sin[:L]; D = m.params.dim; ANC = c['anc']
    mbs = [slice(j * B // MB, (j + 1) * B // MB) for j in range(MB)]
    def anc_at(st_): return RT.hist.knobs(st_).get('anc', ANC) if RT is not None else ANC   # CX83: anchor period of step st_ (history is final for every step in the past)
    def anc_cnt(x_):   # number of anchor steps in [1, x_] (RT): constant period N -> x_ // N, as the legacy formula
        while len(ACN) <= x_:
            st_ = len(ACN); a_ = anc_at(st_); ACN.append(ACN[-1] + (1 if (a_ > 0 and st_ % a_ == 0) else 0))
        return ACN[x_]
    def nrb(g, s_):
        if immediate:
            if not c['syncrb']:
                return 0
            count = anc_cnt(s_ - 1) if RT is not None else ((s_ - 1) // ANC if ANC else 0)
            return min(c['rep'], count)
        if RT is not None: n = anc_cnt(s_ - (K - 1 - g)) if s_ - (K - 1 - g) >= 1 else 0; return max(0, min(c['rep'], n))
        n = (s_ - (K - 1 - g)) // ANC if ANC > 0 else 0; return max(0, min(c['rep'], n))
    emb = m.tok_embeddings if p == 0 else None; tied = m.output.weight if p == top else None
    # ---------------- network ----------------
    peers = set()
    if p > 0: peers.add(p - 1)
    if p < top: peers.add(p + 1)
    if P > 1 and p in (0, top): peers.add(top if p == 0 else 0)
    if dmode == 'direct': peers |= ({top} if p < top else set(range(top)))
    if lookahead and (getattr(m.params, 'dropout', 0.0) or (p == top and len(own) != 1)):
        raise ValueError('top_lookahead requires dropout=0 and one group on the top stage')
    hub = Hub(p); hub.stream_dtop = stream_dtop; HBS['phase'] = 'connect'
    INJ = c.get('inject') or {}; hub.inj = {int(k.split('>')[1]): float(v) for k, v in (INJ.get('link_ms') or {}).items() if int(k.split('>')[0]) == p}; INJ_SLEEP = float((INJ.get('sleep_ms') or {}).get(str(p), 0))
    try: connect_all(c, p, sorted(peers), hub)
    except OSError as e_:
        if FT: ft_exit(75, why='connect: %r' % (e_,))   # CX80
        raise
    if dmode == 'relay' and 0 < p < top: hub.relay = p - 1
    dtop_to = ([top - 1] if top > 0 else []) if dmode == 'relay' else list(range(top))
    stop_ping = threading.Event()
    def pinger():
        while not stop_ping.is_set():
            for q in list(hub.links):
                if q > p: hub.links[q].put(KINDS['PING'], 0, 0, pickle.dumps(time.time(), protocol=5))
            stop_ping.wait(c.get('ping_s', 2.0))
    threading.Thread(target=pinger, daemon=True).start()
    mon = GpuMon(dev) if cuda else None
    if mon is not None: cleanup.callback(mon.stop)
    st = dict(clip_nonfinite_skips=0, dlv_lag=[], idle=0.0, wait=collections.Counter(), step_t=[], lf=[], stale=[], nrecomp=0, emb_lag=[], rows_lag=[], tasks=collections.Counter(), task_s=collections.Counter(), mstat=[], dcos=[], gn=[], pl=[])
    # ---------------- anchors / decoder training state ----------------
    body_queue = []
    aq = []                     # items dict(due, g, z, dt, wq)
    anc = collections.OrderedDict()   # step -> dict(r={g:r}, z={g:z}, dt=..., snap=..., hin=..., items=[...])
    replay_knobs_step = 0
    pl = [None]; rep_ok = [1]; rep_done = [0]
    def add_pl(v): pl[0] = v if pl[0] is None else pl[0] + v
    def sync_dev():
        if cuda: torch.cuda.synchronize()
    def items_ready(t):   # lockstep: every anchor item due by step t must exist (its BWISH chain finished); async: deliver whatever exists
        if not sync or not feedback_groups: return True
        return not any(s_ + c['adelay'] * (K - 1 - max(feedback_groups)) <= t for s_ in anc)
    def deliver_and_replay(t):   # = cx55core.step_loss anchor-delivery block (rfd, mem54) + replay block (rrr round robin, rslot rand)
        if raw or (switch and t > switch):
            rep_done[0] = t
            return
        t0 = time.time(); keep = []
        for it in aq:
            if it['due'] > t or it['wq'] is None: keep.append(it); continue
            g_ = it['g']; iz, idt, iwq = hdev(it['z']), hdev(it['dt']), hdev(it['wq']); la, lv = C.rfd_loss(prox[g_], iz, idt, iwq, None, fc, fs, c['rfde'], 1.0, c['rfd'], c.get('rfdfix', 0), tok=c.get('rfdtok', 1))
            rb[g_].append(rb_put((iz.detach(), idt, iwq, None))); C.decoder_backward(c['aw'] * la); add_pl((c['aw'] * la).detach() if PINA else float(c['aw'] * la)); del la
            if not sync: st['dlv_lag'].append(t - it['due'])
        aq[:] = keep
        rr_set = None if not c['rrr'] else {(t * c['rrr'] + i) % (K - 1) for i in range(c['rrr'])}
        for g_ in (range(K - 1) if SK.get('rep_on', 1) else ()):   # CX83 steer rep_on
            mine = g_ in dg; n_ = len(rb[g_]) if mine else nrb(g_, t)
            if n_ == 0 or (rr_set is not None and g_ not in rr_set): continue
            for _ in range(SK.get('repk', c['repk'])):   # CX83 steer repk
                k_ = rrng.randint(n_)
                if not mine: continue
                z_, dt_, wq_, hi_ = rb_get(rb[g_][k_])
                la, lv = C.rfd_loss(prox[g_], z_, dt_, wq_, hi_, fc, fs, c['rfde'], c['aw'] * SK.get('repw', c['repw']), c['rfd'], c.get('rfdfix', 0), tok=c.get('rfdtok', 1)); C.decoder_backward(la); add_pl(la.detach() if PINA else float(la)); del la
        rep_done[0] = t; st['tasks']['replay'] += 1; st['task_s']['replay'] += time.time() - t0
    def anchor_items(s_, tw):
        a = anc[s_]; dth = hcpu(a['dt']) if (PINA and dg) else None   # F41: one host copy of dt shared by all groups
        if DCOS and s_ % DCE == 0 and not (switch and s_ > switch):   # CX79: decoder prediction vs the exact wish (unquantised), chunks of 4 sequences, fused SDPA (first-order only)
            for g in dg:
                zf, dtf, twf = hdev(a['z'][g]), hdev(a['dt']), tw[g]; num = n1 = n2 = nd = ni = ni3 = 0.0; tc = []
                fl_ = prox[g].blk.attention.flash; prox[g].blk.attention.flash = True
                for j_ in range(0, B, 4):
                    with torch.enable_grad():
                        zz = zf[j_:j_ + 4].detach().requires_grad_(True); wd = torch.autograd.grad((prox[g](zz, fc, fs, None) * dtf[j_:j_ + 4]).sum(), zz)[0].float()
                    tf_ = twf[j_:j_ + 4].float(); df_ = dtf[j_:j_ + 4].float()
                    num += float((wd * tf_).sum()); n1 += float(wd.pow(2).sum()); n2 += float(tf_.pow(2).sum()); nd += float((wd - tf_).pow(2).sum()); ni += float((df_ * tf_).sum()); ni3 += float(df_.pow(2).sum())
                    tc.append(F.cosine_similarity(wd, tf_, dim=-1).mean()); del wd, zz
                prox[g].blk.attention.flash = fl_
                r_ = dict(step=s_, g=g, cos=round(num / max((n1 * n2) ** 0.5, 1e-60), 5), tok_cos=round(float(torch.stack(tc).mean()), 5), relerr=round((nd / max(n2, 1e-60)) ** 0.5, 5),
                          id_cos=round(ni / max((ni3 * n2) ** 0.5, 1e-60), 5), norm_ratio=round((n1 / max(n2, 1e-60)) ** 0.5, 4))
                st['dcos'].append(r_); print(json.dumps(dict(DCOS=r_)), flush=True)
                if RT is not None and RT.dir: SL.append_jsonl(os.path.join(RT.dir, 'metrics_p%d.jsonl' % p), dict(kind='dcos', **r_))
        for g in feedback_groups:
            wq = quant_r(tw[g], c['abits'], a['r'][g]) if c['abits'] < 32 else tw[g]
            if immediate and not raw and not (switch and s_ > switch):
                # Replay for this step has already run. Fit the on-time sample
                # with the same double backward as Local, then store it for t+1.
                z = a['z'][g].detach().requires_grad_(True)
                pred = C.decoder_feedback(prox[g](z, fc, fs, None), a['dt'], z, create_graph=True)
                fit = c['aw'] * C.anchor_fit_loss(pred, wq)
                fit.backward()
                add_pl(fit.detach() if PINA else float(fit))
                if c['syncrb']:
                    rb[g].append(rb_put((z.detach(), a['dt'], wq, None)))
            if correct_body:
                tokens = batch(s_)[0] if g == 0 and not da1 and (immediate or c['abr_emb']) else None
                saved = None if tokens is not None else (a['hin'] if g == own[0] else a['z'][g - 1])
                predicted = torch.cat(a['pred'][g]) if subtract_prediction else None
                correction = C.delayed_feedback(wq, predicted)
                delay = int(da1) if immediate else K - 1 - g
                body_queue.append((s_ + delay, g, hcpu(saved) if saved is not None else None,
                                   hcpu(tokens) if tokens is not None else None, hcpu(correction)))
            if immediate or raw:
                continue
            aq.append(dict(due=s_ + c['adelay'] * (K - 1 - g), g=g, z=hcpu(a['z'][g]), dt=(dth if PINA else hcpu(a['dt'])), wq=hcpu(wq)))
        del anc[s_]
    def anchor_open(s_, dt_like):   # qgen draws in the single-process order (g = 0..K-2, one B x L x D uniform tensor per cut)
        r = {}
        for g in range(K - 1):
            v = torch.rand((B, L, D), generator=qgen, device=dev, dtype=dt_like)
            if g in feedback_groups: r[g] = v
        anc[s_] = dict(r=r, z={}, dt=None, snap=None, hin=None)
    def bwish_task():   # lower stage: finish the anchor chain for the oldest stashed anchor whose BWISH arrived
        for s_ in list(anc.keys()):
            a = anc[s_]
            if a['snap'] is None or a['dt'] is None or not hub.has('BWISH', (s_, 0)): continue
            t0 = time.time(); gin = unpack(hub.pop('BWISH', (s_, 0)), dev)
            BW = int(c.get('bwmb', 1))
            if PINA and a.get('ev') is not None: a['ev'].synchronize()   # F41: the async snapshot D2H must be complete before the host reads it
            if BW > 1:   # CX68 F40: same chain in BW batch chunks (layers/RMSNorm/attention are per-sequence, so each chunk's grads are the full-batch grads' rows), optional per-layer act-ckpt (actckpt); snapshot layers copied to the device once
                Ls = {li: ((a['snap'][li].to(dev) if PINA else copy.deepcopy(a['snap'][li]).to(dev)) if ANCPU else a['snap'][li]) for g in own for li in G[g]}; parts = None
                for j_ in range(BW):
                    sl_ = slice(j_ * B // BW, (j_ + 1) * B // BW); hq = a['hin'][sl_].clone().requires_grad_(p > 0); h2 = hq; o2 = []
                    for g in own:
                        for li in G[g]: h2 = torch.utils.checkpoint.checkpoint(Ls[li], h2, fc, fs, use_reentrant=False) if ACK else Ls[li](h2, fc, fs)
                        o2.append(h2)
                    tg = o2[:-1] + ([hq] if p > 0 else [])
                    gj = [x_.detach() for x_ in torch.autograd.grad(o2[-1], tg, grad_outputs=gin[sl_])] if tg else []; del o2, h2, hq
                    parts = [[x_] for x_ in gj] if parts is None else [pp + [x_] for pp, x_ in zip(parts, gj)]
                gs = [torch.cat(pp, 0) for pp in (parts or [])]; del Ls
            else:
                hq = a['hin'].clone().requires_grad_(p > 0); h2 = hq; o2 = []
                for g in own:
                    for li in G[g]: h2 = (copy.deepcopy(a['snap'][li]).to(dev) if ANCPU else a['snap'][li])(h2, fc, fs)
                    o2.append(h2)
                tg = o2[:-1] + ([hq] if p > 0 else [])
                gs = torch.autograd.grad(o2[-1], tg, grad_outputs=gin) if tg else []
            tw = {own[-1]: gin}
            for i in range(len(own) - 1): tw[own[i]] = gs[i].detach()
            if p > 0: hub.send(p - 1, 'BWISH', s_, 0, pack(gs[-1], 'fp32' if WB == 'fp32' else WB)); mstat('BWISH', s_, gs[-1]) if MST else None
            anchor_items(s_, tw); st['tasks']['bwish'] += 1; st['task_s']['bwish'] += time.time() - t0
            return True
        return False
    def idle_work():
        with torch.enable_grad():   # CX83: idle work needs autograd even when the wait happens inside the forward-only eval pass (torch.no_grad)
            if p < top and anc and bwish_task(): return True
            t = rep_ok[0]
            if RT is not None and t > replay_knobs_step:
                return False  # The next step's steering payload can still change replay.
            if feedback_groups and rep_done[0] < t <= S and items_ready(t): deliver_and_replay(t); return True
            if not feedback_groups and rep_done[0] < t <= S: deliver_and_replay(t); return True   # dummy draws only (keeps rrng in step)
            return False
    def wait_until(pred, tag, peer=None):
        tw0 = time.time()
        while True:
            if exchange is not None: checked_outer(exchange.check)
            if pred(): return
            # A guard vote must not race the next step's replay into this
            # checkpoint. The checkpoint loop explicitly drains BWISH itself.
            if tag not in ('guard', 'ckpt') and idle_work():
                continue
            sync_dev(); t0 = time.time()
            def closed():
                return bool(hub.closed) if peer is None else peer in hub.closed
            with hub.cv: hub.cv.wait_for(lambda: pred() or closed(), timeout=1.0)
            dt_ = time.time() - t0; st['idle'] += dt_; st['wait'][tag] += dt_
            if closed() and not pred():
                if FT: ft_exit(75, why='peer closed %s while waiting for %s' % (sorted(hub.closed), tag))   # CX80: clean exit; the orchestrator restarts this replica
                raise RuntimeError('peer closed %s while waiting for %s' % (sorted(hub.closed), tag))
            if PT and time.time() - tw0 > PT and not pred(): ft_exit(75, why='timeout %.0f s waiting for %s' % (time.time() - tw0, tag))   # CX80: frozen / partitioned peer
    def ensure_replay(t):
        while rep_done[0] < t:
            if items_ready(t): deliver_and_replay(t); break
            if not bwish_task(): wait_until(lambda: rep_done[0] >= t or items_ready(t) or any(hub.has('BWISH', (s_, 0)) for s_ in anc), 'bwish')
    def apply_delayed_body(step):
        ensure_replay(step)  # Wait for the same due BWISH as decoder delivery.
        pending = []
        for record in body_queue:
            due, group, saved, tokens, feedback = record
            if due > step:
                pending.append(record)
                continue
            loss = C.delayed_body_loss(m, G[group], hdev(saved), hdev(tokens), hdev(feedback),
                                       fc, fs, c.get('e1g', 1.0) if da1 else c['bw'], actckpt=ACK)
            loss.backward()
        body_queue[:] = pending

    def wishes(outs, dtop, anchor_predictions=None, history_input=None):   # cx55core step_loss bc=top + proxy decoder wish (mem54/rfd: fused SDPA for this forward)
        tot = None
        for gi, g in enumerate(own):
            if g == K - 1: continue
            if raw or (switch and s > switch):
                dd = dtop
            else:
                zl = outs[gi].detach().requires_grad_(True)
                fl54 = (bool(c['mem54']) or bool(c['rfd'])) and c['adelay'] > 0
                if fl54: prox[g].blk.attention.flash = True
                yp = prox[g](zl, fc[:zl.shape[1]], fs[:zl.shape[1]], None)
                wdec = C.decoder_feedback(yp, dtop, zl); dd = wdec.detach()
                if fl54: prox[g].blk.attention.flash = False
                del yp
                if history_input is not None:
                    dd = C.history_feedback(m.layers[G[g][-1]], opt, history_input, dd)
                scheduled = (p in c.get('projection_stages', ()) and s > c['projection_after'])
                if c.get('wperp') or scheduled:
                    dd = C.wperp_project(dd, outs[gi])
            if anchor_predictions is not None:
                if subtract_prediction:
                    anchor_predictions[g].append(dd)
                dd = C.anchor_prediction(dd, subtract_prediction)
            term = C.body_feedback_loss(outs[gi], dd, c['bw']); tot = term if tot is None else tot + term
        return tot
    def memprobe(s_):   # CX68 F36: bytes per component on the device (GB)
        gb = lambda ts: sum(t_.numel() * t_.element_size() for t_ in ts if torch.is_tensor(t_) and t_.device.type == 'cuda') / 2**30
        ow = [q for u in units for q in u] + ([emb.weight] if emb is not None else [])
        ost = [v for q in ow for v in opt.state.get(q, {}).values()]
        dw = [q for g in dg for q in prox[g].parameters()]; dst = [v for q in dw for v in (popt.state.get(q, {}).values() if popt else [])]
        sn = [q for a in anc.values() if a['snap'] for l_ in a['snap'].values() for q in l_.parameters()]
        av = [t_ for a in anc.values() for k_ in ('r', 'z') for t_ in a[k_].values()] + [a[k_] for a in anc.values() for k_ in ('dt', 'hin')]
        aqv = [it[k_] for it in aq for k_ in ('z', 'dt', 'wq')]; rbv = [t_ for g in dg for e in rb[g] for t_ in e if torch.is_tensor(t_)]
        r_ = dict(stage=p, step=s_, weights=gb(ow), adamw=gb(ost), grads=gb([q.grad for q in ow if q.grad is not None]), dec_w=gb(dw), dec_adamw=gb(dst), dec_grads=gb([q.grad for q in dw if q.grad is not None]),
                  anchor_snap=gb(sn), anchor_open=gb(av), anchor_pending=gb(aqv), replay=gb(rbv), alloc_now=torch.cuda.memory_allocated() / 2**30 if cuda else 0,
                  peak=torch.cuda.max_memory_allocated() / 2**30 if cuda else 0, reserved=torch.cuda.memory_reserved() / 2**30 if cuda else 0, n_anc=len(anc), n_aq=len(aq))
        print(json.dumps(dict(MEMPROF={k: (round(v, 3) if isinstance(v, float) else v) for k, v in r_.items()})), flush=True)
    def fwd_own(h0, layers=None):
        ins, outs = [], []; h = h0; Lr = m.layers if layers is None else layers
        for gi, g in enumerate(own):
            if gi > 0: h = h.detach()
            ins.append(h)
            for li in G[g]: h = torch.utils.checkpoint.checkpoint(Lr[li], h, fc, fs, use_reentrant=False) if (ACK and torch.is_grad_enabled()) else Lr[li](h, fc, fs)
            outs.append(h)
        return ins, outs
    def readout(otop, y_):
        hn = m.norm(otop); lg = m.output(hn)
        if MB == 1: Lf = F.cross_entropy(lg.view(-1, lg.size(-1)), y_.reshape(-1), ignore_index=-1)
        else: Lf = F.cross_entropy(lg.view(-1, lg.size(-1)), y_.reshape(-1), ignore_index=-1, reduction='sum') / NTOK
        dtop = torch.autograd.grad(Lf, otop, retain_graph=True)[0].detach(); return Lf, dtop
    def top_true_wish(s_, hin_full, y_):   # top stage: the full-BP part above the highest cut (= cx55core.true_wish restricted to own layers)
        TW = int(c.get('twmb', 1))
        if TW > 1:   # CX68 F38: same gradient in TW batch chunks (sum-reduced CE / NTOK per chunk; float-noise equal), frees each chunk's graph + logits
            parts = None
            for j_ in range(TW):
                sl_ = slice(j_ * B // TW, (j_ + 1) * B // TW); hq = hin_full[sl_].clone().requires_grad_(p > 0); h2 = hq; o2 = []
                for g in own:
                    for li in G[g]: h2 = m.layers[li](h2, fc, fs)
                    o2.append(h2)
                lg = m.output(m.norm(o2[-1])); Lf2 = F.cross_entropy(lg.view(-1, lg.size(-1)), y_[sl_].reshape(-1), ignore_index=-1, reduction='sum') / NTOK
                tg = ([hq] if p > 0 else []) + o2[:-1]; gs = [g_.detach() for g_ in torch.autograd.grad(Lf2, tg)] if tg else []; del lg, Lf2, o2, h2
                parts = [[x] for x in gs] if parts is None else [pp + [x] for pp, x in zip(parts, gs)]
            gs = [torch.cat(pp, 0) for pp in (parts or [])]
            if predictor is not None:
                anc[s_]['stage_target'] = gs[0].detach()
            if p > 0: hub.send(p - 1, 'BWISH', s_, 0, pack(gs[0], WB)); mstat('BWISH', s_, gs[0]) if MST else None; gs = gs[1:]
            return {own[i]: gs[i] for i in range(len(own) - 1)}
        hq = hin_full.clone().requires_grad_(p > 0); h2 = hq; o2 = []
        for g in own:
            for li in G[g]: h2 = m.layers[li](h2, fc, fs)
            o2.append(h2)
        lg = m.output(m.norm(o2[-1])); Lf2 = F.cross_entropy(lg.view(-1, lg.size(-1)), y_.view(-1), ignore_index=-1)
        tg = ([hq] if p > 0 else []) + o2[:-1]; gs = torch.autograd.grad(Lf2, tg)
        if predictor is not None:
            anc[s_]['stage_target'] = gs[0].detach()
        if p > 0: hub.send(p - 1, 'BWISH', s_, 0, pack(gs[0], WB)); gs = gs[1:]
        return {own[i]: gs[i].detach() for i in range(len(own) - 1)}
    def save_mark(s_):
        if s_ not in marks: return
        sd = {}
        for g in own:
            for li in G[g]:
                for n_, q in m.layers[li].named_parameters(): sd['layers.%d.%s' % (li, n_)] = q.detach().cpu().clone()
        if p == top: sd['norm.weight'] = m.norm.weight.detach().cpu().clone(); sd['output.weight'] = tied.detach().cpu().clone()
        torch.save(dict(stage=p, step=s_, x=marks[s_], params=sd, t=time.time()), '%s_p%d_%gx.pt' % (outp, p, marks[s_]))
    def clip_step(s_):
        norms, skipped = C.clip_body_groups(units, c.get('clipv', 1.0), dev)
        st['clip_nonfinite_skips'] += len(skipped)
        if GNL: st['gn'].append(norms.float())
        opt.step()
        if pl[0] is not None and (PEV <= 1 or s_ % PEV == 0):   # CX79 pevery (CX69 pev): decoder grads accumulate, step every PEV steps
            if GNL: st['pl'].append((s_, pl[0]))
            popt.step(); popt.zero_grad(set_to_none=True); pl[0] = None
        rep_ok[0] = s_ + 1
    def rows_of(s_):
        rows = toks(s_)[:, :-1]
        origin = s_ - (K - 1)
        if not immediate and c['abr'] and c['abr_emb'] and origin > 0:
            # Include the anchor batch when the embedding is recomputed. With
            # ELAG the next steering decision may still be unknown at send time.
            period = anc_at(origin)
            # Only a steered future anchor is unknown. Extra q8d refreshes
            # change the mirror even before any feedback has been delivered.
            uncertain = RT is not None and origin > s_ - 1 - ELAG
            if uncertain or (period and origin % period == 0):
                rows = np.concatenate((rows, toks(origin)[:, :-1]))
        return np.unique(rows)
    assert (WR in ('fp32', 'fp32z') and not ELAG) or (sync and (bool(FT) or (not c.get('resume_step') and not (c.get('ckpt') or {}).get('every')))), 'F42/CX80: wire_rows/elag are lockstep-only; checkpoint/resume needs cfg ft (mirror + pending ROWS are saved)'
    Cm = (tied.detach().float().clone() if p == top else (emb.weight.detach().float().clone() if p == 0 else None)) if (WR == 'q8d' and P > 1) else None   # mirror of the rows stage 0 holds (identical init on every stage)
    rows_hist = {}   # CX80 (ft): ROWS messages the top sent and stage 0 may not have consumed yet (saved in the checkpoint, re-sent on resume)
    def send_rows(t_):   # top: rows of batch t_ from the CURRENT tied weights (ELAG: t_ = s + 2)
        ux1 = rows_of(t_); ix_ = torch.from_numpy(ux1).to(dev); v_ = tied.detach()[ix_]
        if WR == 'q8d':
            mstat('ROWSD', t_, v_.float() - Cm[ix_]) if MST else None; pk_ = pack(v_.float() - Cm[ix_], 'q8'); Cm[ix_] += unpack(pk_, dev); msg_ = (ux1, pk_)
        else: msg_ = (ux1, pack(v_, 'fp32z' if WR == 'fp32z' else 'fp32'))
        hub.send(0, 'ROWS', t_, 0, msg_)
        if FT:
            rows_hist[t_] = msg_
            for k_ in [k_ for k_ in rows_hist if k_ < t_ - ELAG - 2]: del rows_hist[k_]
    def apply_rows_to_emb(ux, rows):   # stage 0
        ix_ = torch.from_numpy(ux).to(dev); r_ = unpack(rows, dev)
        if Cm is not None: Cm[ix_] += r_; r_ = Cm[ix_]
        with torch.no_grad(): emb.weight[ix_] = r_.to(emb.weight.dtype)
    # Tag f: an outer update replaces the top's tied matrix with the replica average. The top then
    # sends the whole averaged matrix as MIRROR(s, 1) right before ROWS(s + 1 + ELAG). Both copies of
    # the C3 mirror Cm restart from it, and stage 0's embedding becomes an exact copy of it.
    MCHK = bool(c.get('mirror_check'))   # test hook: log sha256 of both copies (off by default)
    mirror_hist = {}   # ft: MIRROR payloads stage 0 may not have consumed yet (saved in the checkpoint, re-sent on resume)
    def tsha(t_): return hashlib.sha256(t_.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16] if t_.dim() else ''
    def tied_resync(s_):   # top, right after an outer update at s_
        with torch.no_grad():
            full_ = tied.detach().float().clone()
            if Cm is not None: Cm.copy_(full_)
        pay_ = full_.cpu().numpy()
        hub.send(0, 'MIRROR', s_, 1, pay_)
        if FT:
            mirror_hist[s_] = pay_
            for k_ in [k_ for k_ in mirror_hist if k_ + 1 + ELAG < s_]: del mirror_hist[k_]
        if MCHK: print(json.dumps(dict(stage=p, rid=RID, MIRROR_SENT=s_, tied=tsha(tied), Cm=(tsha(Cm) if Cm is not None else None))), flush=True)
    def mirror_due(ms_):   # stage 0: an outer update at ms_ means MIRROR(ms_, 1) precedes ROWS(ms_ + 1 + ELAG)
        if P <= 1 or RR <= 1 or ms_ < 1: return False
        if exchange is not None: return hub.has('MIRROR', (ms_, 1))   # fragment schedule: same FIFO link, so it is already here
        if ms_ % OH: return False
        # Forced checkpoints can fall between sending the mirror and
        # consuming its first delta. Test the delivery step, not just the
        # averaging step. Older checkpoints and elastic joins have no replay.
        return ms_ > s0 or (MRES[0] and not JS and ms_ + 1 + ELAG > s0)
    def apply_mirror(ms_):   # stage 0, before ROWS(ms_ + 1 + ELAG)
        wait_until(lambda: hub.has('MIRROR', (ms_, 1)), 'mirror', top)
        full_ = torch.from_numpy(np.asarray(hub.pop('MIRROR', (ms_, 1)))).to(dev)
        with torch.no_grad():
            if Cm is not None: Cm.copy_(full_)
            emb.weight.copy_(full_.to(emb.weight.dtype))
        if MCHK: print(json.dumps(dict(stage=p, rid=RID, MIRROR_APPLIED=ms_, emb=tsha(emb.weight), Cm=(tsha(Cm) if Cm is not None else None))), flush=True)
    # ---------------- CX68 F33: DiLoCo outer sync between the replicas of THIS stage (all-to-all, fixed rid order -> identical result on every replica) ----------------
    codec = DL.get('compression', 'none')
    OH = int(DL.get('H', 100)); OW = DL.get('wire', 'bf16'); hub_o = None
    # CX80 elastic DiLoCo (diloco.elastic=1, needs cfg ft): a missing / frozen / non-finite replica is skipped for that round (mean over the agreed present set),
    # its link is dropped; it comes back with diloco.join_step=J (multiple of H): at outer step J the lowest present replica sends it the global params + outer
    # momentum (STATE), it continues from step J. Pending joiners are not waited for before J.
    EL = bool(int(DL.get('elastic', 0))) and RR > 1; JS = int(DL.get('join_step', 0) or 0) if EL else 0; ojoin = {}; odrop = set()
    JFULL = bool(int(DL.get('join_full', 0))) and bool(JS); ofull = set()   # CX80b
    assert not EL or (FT and OW == 'bf16' and not DL.get('frozen')), 'CX80 elastic DiLoCo: needs cfg ft and bf16 outer wire'
    assert not JS or JS % OH == 0, 'join_step must be a multiple of H'
    def send_ckfile(q):   # CX80c: stream the newest verified local main checkpoint of this stage to joiner q (64 MB chunks, backpressure)
        time.sleep(1.0)
        with hub_o.cv: l_ = hub_o.links.get(q)
        if l_ is None: return
        with hub_o.cv: low_ = min([r_ for r_ in hub_o.links if r_ not in hub_o.closed and r_ not in ojoin and r_ != q] + [RID])
        if low_ != RID: return   # only the lowest present replica streams
        cands = sorted(f_ for f_ in glob.glob(os.path.join(CKD, 'ck_r%d_p%d_s*.pt' % (RID, p))) if not f_.endswith('.rb.pt') and os.path.exists(f_ + '.sha256')) if CKE else []
        if not cands: hub_o.send(q, 'FILE', -1, RID, None); print(json.dumps(dict(stage=p, rid=RID, file_to=q, none=True)), flush=True); return
        fn_ = cands[-1]; t0_ = time.time(); n_ = 0; CH_ = 64 << 20
        try:
            with open(fn_, 'rb') as f_:
                while True:
                    b_ = f_.read(CH_)
                    if not b_: break
                    while l_.sq.qsize() > 2 and q not in hub_o.closed: time.sleep(0.02)
                    if q in hub_o.closed: return
                    hub_o.send(q, 'FILE', n_, RID, b_); n_ += 1
            hub_o.send(q, 'FILE', -1, RID, dict(name=os.path.basename(fn_), n=n_, size=os.path.getsize(fn_), sha=open(fn_ + '.sha256').read().split()[0]))
            print(json.dumps(dict(stage=p, rid=RID, file_to=q, file=os.path.basename(fn_), chunks=n_, queued_s=round(time.time() - t0_, 1))), flush=True)
        except (OSError, KeyError) as e_: print(json.dumps(dict(stage=p, rid=RID, file_to=q, err=repr(e_)[:120])), flush=True)
    def recv_ckfile():   # CX80c joiner: -> path of the received + verified checkpoint, or None
        t0_ = time.time(); fh = {}; hs = {}; done = None; TMO = float(FT.get('join_timeout', 1800))
        while time.time() - t0_ < TMO and done is None:
            with hub_o.cv: hub_o.cv.wait_for(lambda: bool(hub_o.inbox['FILE']) or set(hub_o.links) <= hub_o.closed, timeout=5)
            items = hub_o.pop_all('FILE')
            for (i_, frm_), b_ in sorted([x for x in items if x[0][0] >= 0], key=lambda x: (x[0][1], x[0][0])):
                if frm_ not in fh: fh[frm_] = open(os.path.join(CKD or '.', 'join_r%d_p%d_from%d.pt.part' % (RID, p, frm_)), 'wb'); hs[frm_] = hashlib.sha256()
                fh[frm_].write(b_); hs[frm_].update(b_)
            for (i_, frm_), meta in [x for x in items if x[0][0] < 0]:
                if meta is None: done = (frm_, None); break
                fh[frm_].close(); fp_ = fh[frm_].name; ok_ = hs[frm_].hexdigest() == meta['sha']
                print(json.dumps(dict(stage=p, rid=RID, file_from=frm_, file=meta['name'], bytes=meta['size'], sha_ok=ok_, recv_s=round(time.time() - t0_, 1))), flush=True)
                done = (frm_, fp_ if ok_ else None); break
            if set(hub_o.links) <= hub_o.closed: break
        return done[1] if done else None
    AKO = auth_key(c)
    def o_mesh():
        HS = struct.Struct('!ii')
        ls_ = socket.socket(socket.AF_INET, socket.SOCK_STREAM); ls_.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); ls_.bind((os.environ.get('AF_BIND_ADDRESS', '127.0.0.1'), int(DL['oport']))); ls_.listen(16)
        def acc_():
            while True:
                try: sk, _ = ls_.accept()
                except OSError: return
                try:
                    b = auth_accept(sk, AKO, HS.size); tune(sk); q, jq = HS.unpack(b)   # CX84 (H5): authenticated hello
                    if not (0 <= q < RR) or q == RID: raise OSError('bad replica id %d' % q)
                except OSError:
                    try: sk.close()
                    except OSError: pass
                    continue
                with hub_o.cv:
                    old_ = hub_o.links.get(q)
                    if jq: ojoin[q] = abs(jq); (ofull.add(q) if jq < 0 else ofull.discard(q))   # CX80b: negative = full-state join
                    if jq < 0: threading.Thread(target=send_ckfile, args=(q,), daemon=True).start()   # CX80c
                    odrop.discard(q); hub_o.closed.discard(q); hub_o.bye.discard(q); hub_o.add(q, sk); hub_o.cv.notify_all()
                if old_ is not None:
                    try: old_.sock.close()
                    except OSError: pass
                print(json.dumps(dict(stage=p, rid=RID, outer_accept=q, join=jq, t=round(time.time(), 1))), flush=True)
        threading.Thread(target=acc_, daemon=True).start()
        tg_ = [r_ for r_ in range(RR) if r_ != RID] if JS else [r_ for r_ in range(RID + 1, RR)]
        tmo = float(FT.get('join_connect_s', 120)) if JS else float(c.get('accept_timeout', 1800))
        for q in tg_:
            host, port = DL['ohosts'][q]; t0 = time.time(); sk = None
            while time.time() - t0 < tmo:
                try: sk = socket.create_connection((host, int(port)), timeout=10); break
                except OSError: time.sleep(1)
            if sk is None:
                if JS: print(json.dumps(dict(stage=p, rid=RID, outer_unreachable=q)), flush=True); continue
                ft_exit(75, why='outer connect to replica %d failed' % q)
            if AKO is not None: auth_connect(sk, AKO, HS.pack(RID, -JS if JFULL else JS)); tune(sk)
            else: tune(sk); sk.sendall(HS.pack(RID, -JS if JFULL else JS))
            with hub_o.cv: hub_o.add(q, sk)
        if not JS:
            with hub_o.cv: ok_ = hub_o.cv.wait_for(lambda: len(hub_o.links) >= RR - 1, timeout=float(c.get('accept_timeout', 1800)))
            if not ok_: ft_exit(75, why='outer mesh incomplete %s' % sorted(hub_o.links))
        elif not hub_o.links: ft_exit(76, why='join: no replica reachable')
    if DL.get('frozen'): OH, OW = 25, 'fp32'   # frozen v1 toggle: H=25, fp32 params, exact cx59core.outer_sync math
    oparams = [q for u in units for q in u]
    if RR > 1:
        hub_o = Hub(RID)
        if EL: o_mesh()   # CX80: persistent listener (re-joins), joiner connects to every replica
        else: connect_all(dict(c, hosts=DL['ohosts'], lport=DL['oport']), RID, [r_ for r_ in range(RR) if r_ != RID], hub_o)
        if RT is not None:   # CX84 (C1): edits are accepted only at outer syncs; earliest legal apply step = next outer step -> next poll + margin + 1
            RT.H = OH
            if p == 0: RT.log('R_CONSENSUS', H=OH, poll=RT.poll, margin=RT.margin, elastic=EL)
        gp = [torch.nn.Parameter(q.detach().cpu().double().clone()) for q in oparams]
        oopt = outer.outer_optimizer(gp, float(DL.get('olr', 0.7)), float(DL.get('omom', 0.5)), DL.get('onest', 1))
    exchange = None
    if DL.get('pipeline'):
        layers = [list(m.layers[li].parameters()) for g in own for li in G[g]]
        if p == top:
            layers[-1].extend([m.output.weight, m.norm.weight])
        exchange = outer.FragmentExchange(DL, hub_o, layers, gp, oopt, float(c.get('outer_timeout') or PT or 300))
        cleanup.callback(exchange.close)

    def checked_outer(fn, *args):
        try:
            return fn(*args)
        except FloatingPointError as exc:
            ft_exit(3, why=str(exc))
        except (ConnectionError, TimeoutError) as exc:
            ft_exit(75, why=str(exc))
    def outer_boundary(step):
        if exchange is not None:
            return exchange.launches(step) or exchange.due(step)
        return RR > 1 and step % OH == 0
    olog = []; OFIRST = [0]   # CX80b: rounds done by this process
    SRP = {}   # CX84: own steering payload of the current outer step
    def srec_send(s_, exp):   # CX84 (C1): stage 0 of every replica sends its chain (the expected-lowest also reads new edits) BEFORE its OUT tensors (same TCP link -> it arrives first)
        pl_ = RT.leader_payload(s_, read=(RID == min(list(exp) + [RID]))); SRP[s_] = pl_
        for r_ in exp: hub_o.send(r_, 'SREC', s_, RID, pl_)
    def srec_take(s_, mem):   # CX84 (C1): after the averaging set is agreed every member applies the payload of the lowest member
        ld = mem[0]
        if ld == RID: pl_ = SRP.pop(s_)
        else:
            k_ = (s_, ld)
            with hub_o.cv: hub_o.cv.wait_for(lambda: k_ in hub_o.inbox['SREC'] or ld in hub_o.closed, timeout=60)
            if not hub_o.has('SREC', k_):
                if FT: ft_exit(75, why='steering: no SREC from leader r%d at outer step %d' % (ld, s_))
                raise RuntimeError('steering: no SREC from leader r%d at outer step %d' % (ld, s_))
            pl_ = hub_o.pop('SREC', k_); SRP.pop(s_, None)
        for k2 in [k2 for k2 in hub_o.keys('SREC') if k2[0] <= s_]: hub_o.pop('SREC', k2)
        try: RT.apply_leader(pl_, s_)
        except SL.SteerError as e_:
            RT.log('STEER_DIVERGED', reason=str(e_))
            if FT: ft_exit(75, why='steering chain diverged: %s' % e_)
            raise
    def outer_step(s_):
        if exchange is not None:
            if RT is not None and p == 0 and s_ % OH == 0:
                srec_send(s_, list(hub_o.links))
                srec_take(s_, list(range(RR)))
            event = checked_outer(exchange.advance, s_)
            if event is not None:
                olog.append(event)
                print(json.dumps(dict(stage=p, rid=RID, outer=event)), flush=True)
            return
        if RR <= 1 or s_ % OH != 0: return
        if EL: return outer_step_el(s_)   # CX80
        t0 = time.time(); NT = len(oparams)
        with torch.no_grad():
            if OW == 'fp32': mine = [q.detach().float().cpu() for q in oparams]
            else: mine = [(g.detach() - q.detach().cpu().double()).float().to(torch.bfloat16) for g, q in zip(gp, oparams)]   # delta = global - local, bf16 on the wire
            if RT is not None and p == 0: srec_send(s_, list(hub_o.links))   # CX84 (C1)
            for i, t_ in enumerate(mine):
                payload = outer.encode_delta(t_, codec) if OW != 'fp32' else t_.numpy()
                checked_outer(hub_o.broadcast_outer, hub_o.links, s_, RID * 100000 + i,
                              payload, float(c.get('outer_timeout') or PT or 300))
            got = {RID: mine}
            for r_ in range(RR):
                if r_ == RID: continue
                lst = []
                for i in range(NT):
                    k_ = (s_, r_ * 100000 + i)
                    with hub_o.cv: hub_o.cv.wait_for(lambda: k_ in hub_o.inbox['OUT'] or bool(hub_o.closed), timeout=c.get('outer_timeout', 3600))
                    if k_ not in hub_o.inbox['OUT']: ft_exit(75, why='outer sync: replica %d missing at step %d' % (r_, s_))
                    a_ = hub_o.pop('OUT', k_)
                    lst.append(outer.decode_delta(a_, mine[i].shape, codec) if OW != 'fp32' else torch.from_numpy(np.array(a_)))
                got[r_] = lst
            if RT is not None and p == 0: srec_take(s_, list(range(RR)))   # CX84 (C1): non-elastic: everybody is present, leader = replica 0
            if OW == 'fp32':   # exact cx59core.outer_sync: mean of replica params in fp64 (rid order), g.grad = g - mean, SGD(nesterov) step, copy into the local params
                info = outer.outer_sync(gp, oopt, [got[r_] if r_ != RID else oparams for r_ in range(RR)])
            else:
                dn = outer.delta_sync(gp, oopt, oparams, [got[r] for r in range(RR)])
                info = dict(outer_grad_norm=dn)
        chk = float(sum(float(g.detach().double().sum()) for g in gp))
        olog.append(dict(step=s_, s=round(time.time() - t0, 3), chk=chk, **info)); print(json.dumps(dict(stage=p, rid=RID, outer=olog[-1])), flush=True)
    def _shut(sk_):
        try: sk_.shutdown(socket.SHUT_RDWR)
        except OSError: pass
    def outer_step_el(s_):   # CX80: same math as outer_step (bf16) over the agreed present set; with everybody present = identical to outer_step
        t0 = time.time(); HBS['phase'] = 'outer'; hb_write(); NT = len(oparams); OWT = float(FT.get('outer_wait', 300))
        if not OFIRST[0] and not JS: OWT = max(OWT, float(c.get('accept_timeout', 1800)))   # CX80b: first round of a fresh/global start waits for everybody (start skew is not a failure)
        if any(v_ == 'DROP' for _, v_ in hub_o.pop_all('ODROP')): ft_exit(75, why='dropped from the averaging set by another replica')   # CX80b: no split brain
        jw_ = (FT.get('hb') or '') + '.joinwait'
        if FT.get('hb') and os.path.exists(jw_):   # CX80b: the orchestrator announced a joiner for this step -> wait for its HELLO
            try: want_ = [tuple(map(int, l_.split())) for l_ in open(jw_) if l_.strip()]
            except (OSError, ValueError): want_ = []
            for rq_, jq_ in want_:
                if jq_ != s_ or rq_ == RID: continue
                HBS['phase'] = 'joinwait'; hb_write(); tw_ = time.time()
                with hub_o.cv: okw_ = hub_o.cv.wait_for(lambda: ojoin.get(rq_) == jq_, timeout=float(FT.get('join_timeout', 1800)))
                print(json.dumps(dict(stage=p, rid=RID, joinwait=rq_, step=s_, ok=bool(okw_), wait_s=round(time.time() - tw_, 1))), flush=True); HBS['phase'] = 'outer'
        with torch.no_grad():
            mine = [(g.detach() - q.detach().cpu().double()).float().to(torch.bfloat16) for g, q in zip(gp, oparams)]
            if not all(bool(torch.isfinite(t_.float()).all()) for t_ in mine): ft_exit(3, why='non-finite outer delta')
            with hub_o.cv: exp = sorted(r_ for r_ in hub_o.links if r_ not in hub_o.closed and r_ not in odrop and not (r_ in ojoin and ojoin[r_] >= s_))
            if RT is not None and p == 0: srec_send(s_, exp)   # CX84 (C1)
            failed = set()
            send_deadline = time.monotonic() + OWT
            for i, t_ in enumerate(mine):
                failed.update(hub_o.broadcast_outer(
                    [r_ for r_ in exp if r_ not in failed], s_, RID * 100000 + i,
                    outer.encode_delta(t_, codec), max(0, send_deadline - time.monotonic()), elastic=True))
            got = {RID: mine}; dl_ = time.time() + OWT
            for r_ in exp:
                if r_ in failed: continue  # agreement below handles dropout
                lst = []
                for i in range(NT):
                    k_ = (s_, r_ * 100000 + i)
                    with hub_o.cv: hub_o.cv.wait_for(lambda: k_ in hub_o.inbox['OUT'] or r_ in hub_o.closed, timeout=max(0.0, dl_ - time.time()))
                    if not hub_o.has('OUT', k_): break
                    lst.append(outer.decode_delta(hub_o.pop('OUT', k_), mine[i].shape, codec))
                if len(lst) == NT and all(bool(torch.isfinite(t_.float()).all()) for t_ in lst): got[r_] = lst
            mys = sorted(got)   # agreement round: averaging set = intersection of every announced received-set; silent replicas are dropped
            for r_ in mys:
                if r_ != RID: hub_o.send(r_, 'OSET', s_, RID, mys)
            fin = set(mys); dl2 = time.time() + min(OWT, 60.0)
            for r_ in mys:
                if r_ == RID: continue
                with hub_o.cv: hub_o.cv.wait_for(lambda: (s_, r_) in hub_o.inbox['OSET'] or r_ in hub_o.closed, timeout=max(0.0, dl2 - time.time()))
                if hub_o.has('OSET', (s_, r_)): fin &= set(hub_o.pop('OSET', (s_, r_)))
                else: fin.discard(r_)
            if any(v_ == 'DROP' for _, v_ in hub_o.pop_all('ODROP')): ft_exit(75, why='dropped from the averaging set by another replica')
            fin.add(RID); dropped = []
            for r_ in exp:
                if r_ not in fin:
                    odrop.add(r_); dropped.append(r_)
                    with hub_o.cv: l_ = hub_o.links.get(r_)
                    if l_ is not None:   # CX80b: tell it first (it exits 75 at its next round -> orchestrator re-joins it), then cut the link
                        try: hub_o.send(r_, 'ODROP', s_, RID, 'DROP')
                        except Exception: pass
                        threading.Timer(5.0, _shut, args=(l_.sock,)).start()
            for k_ in [k_ for k_ in hub_o.keys('OUT') if k_[0] <= s_]: hub_o.pop('OUT', k_)   # late parts of dropped replicas
            mem = sorted(fin)
            if RT is not None and p == 0: srec_take(s_, mem)   # CX84 (C1): leader = lowest agreed member
            dn = outer.delta_sync(gp, oopt, oparams, [got[r] for r in mem])
            for r_, J_ in sorted(ojoin.items()):   # joiners due now (J_ == s_: STATE) or late (J_ < s_: reject -> it exits 76, orchestrator retries)
                if J_ > s_: continue
                if RID == mem[0]:   # CX80c: STATE in pieces (one outer tensor + its momentum per message), small header last
                    pay = None
                    if J_ >= s_:
                        osd = oopt.state_dict(); l_ = hub_o.links.get(r_)
                        for i_, g in enumerate(gp):
                            while l_ is not None and l_.sq.qsize() > 2 and r_ not in hub_o.closed: time.sleep(0.02)
                            hub_o.send(r_, 'STATE', J_, 1000000 + i_, (g.detach().numpy(), {kk: (vv.numpy() if torch.is_tensor(vv) else vv) for kk, vv in osd['state'].get(i_, {}).items()}))
                        pay = dict(step=s_, n=len(gp), olog=olog[-3:], mem=mem)
                        if RT is not None and p == 0: pay['steer'] = RT.join_payload()   # CX84 (C1): the joiner takes the leader's schedule chain
                    hub_o.send(r_, 'STATE', J_, RID, pay)
                    if pay is not None and s_ >= S:   # CX80b: last step: do not exit before the joiner has the state
                        with hub_o.cv: hub_o.cv.wait_for(lambda: (J_, r_) in hub_o.inbox['JOIN'] or r_ in hub_o.closed, timeout=float(FT.get('join_timeout', 1800)))
                        print(json.dumps(dict(stage=p, rid=RID, final_join_ack=r_, ok=hub_o.has('JOIN', (J_, r_)))), flush=True)
                del ojoin[r_]
        chk = float(sum(float(g.detach().double().sum()) for g in gp)); HBS['members'] = mem; HBS['phase'] = 'step'; OFIRST[0] += 1
        olog.append(dict(step=s_, s=round(time.time() - t0, 3), chk=chk, members=mem, dropped=dropped, outer_grad_norm=dn)); print(json.dumps(dict(stage=p, rid=RID, outer=olog[-1])), flush=True)
    def do_join(J_):   # CX80 joiner: wait for STATE(J_) from the lowest present replica, adopt global params + outer momentum
        HBS['phase'] = 'join'; t0 = time.time()
        if JFULL:   # A survivor sends only the main file. Strict replay uses global recovery.
            if dg and c['rep']:
                if not c.get('allow_replay_free_resume'):
                    ft_exit(78, why='full join without replay requires coordinated checkpoint recovery')
                C.replay_free_resume(c, 'full survivor join clears replay')
            fp_ = recv_ckfile()
            if fp_:
                F_ = torch.load(fp_, map_location='cpu', weights_only=False, mmap=True); assert F_['stage'] == p
                C.check_body_resume(F_.get('cfg'), c, cfg)
                with torch.no_grad():
                    for k, v in own_state().items(): v.copy_(F_['params'][k])
                opt.load_state_dict(F_['opt'])
                for g in dg:
                    prox[g].load_state_dict(F_['dec'][g])
                    for q, gr in zip(prox[g].parameters(), F_['dec_grad'][g]): q.grad = gr.to(dev) if gr is not None else None
                    rb[g].clear()
                if popt is not None and F_.get('popt') is not None:
                    popt.load_state_dict(F_['popt'])
                    C.resume_plr_from_cfg(popt, c, 'solnet join')
                print(json.dumps(dict(stage=p, rid=RID, JOIN_FULL=J_, from_step=F_['step'], t_s=round(time.time() - t0, 1))), flush=True); del F_
                try: os.remove(fp_)
                except OSError: pass
            else: print(json.dumps(dict(stage=p, rid=RID, JOIN_FULL=J_, inner='fresh (no survivor checkpoint)')), flush=True)
        with hub_o.cv: hub_o.cv.wait_for(lambda: any(k_[0] == J_ and k_[1] < 1000000 for k_ in hub_o.inbox['STATE']) or set(hub_o.links) <= hub_o.closed, timeout=float(FT.get('join_timeout', 1800)))
        ks = [k_ for k_ in hub_o.keys('STATE') if k_[0] == J_ and k_[1] < 1000000]
        if not ks: ft_exit(76, why='join %d: no STATE (timeout or every replica closed)' % J_)
        pay = hub_o.pop('STATE', ks[0])
        if pay is None: ft_exit(76, why='join %d rejected: replicas already past it' % J_)
        ost_ = {}
        with torch.no_grad():
            for i_, g in enumerate(gp):
                if not hub_o.has('STATE', (J_, 1000000 + i_)): ft_exit(76, why='join %d: STATE piece %d missing' % (J_, i_))
                a_, sd_ = hub_o.pop('STATE', (J_, 1000000 + i_)); g.copy_(torch.from_numpy(a_))
                if sd_: ost_[i_] = {kk: (torch.from_numpy(vv) if isinstance(vv, np.ndarray) else vv) for kk, vv in sd_.items()}
            for q, g in zip(oparams, gp): q.copy_(g)
        osd = oopt.state_dict(); osd['state'] = ost_; oopt.load_state_dict(osd)
        olog.extend(pay['olog']); HBS['members'] = pay['mem'] + [RID]
        if RT is not None and p == 0:
            if pay.get('steer') is None: ft_exit(76, why='join %d: leader sent no steering chain' % J_)
            try: RT.adopt_join(pay['steer'], J_)
            except SL.SteerError as e_: ft_exit(76, why='join %d: %s' % (J_, e_))
        try: hub_o.send(ks[0][1], 'JOIN', J_, RID, 1)   # CX80b: ack
        except Exception: pass
        print(json.dumps(dict(stage=p, rid=RID, JOINED=J_, frm=ks[0][1], wait_s=round(time.time() - t0, 1))), flush=True)
    # ---------------- CX68 F32: full-state checkpoint / resume (lockstep) ----------------
    CK = c.get('ckpt') or {}; CKE = int(CK.get('every', 0)); CKD = CK.get('dir', os.path.dirname(os.path.abspath(outp)) or '.'); CKK = int(CK.get('keep', 2))
    assert not EXT_STOP or RR == 1 or EXT_STOP % OH == 0, 'ext_stop must be a multiple of H (final outer sync)'
    if CKE: os.makedirs(CKD, exist_ok=True); assert sync, 'ckpt: lockstep only (F32)'; assert RR == 1 or CKE % OH == 0, 'ckpt every must be a multiple of H'
    if FT and CKE:   # CX80: a .tmp left by a kill during torch.save is garbage
        for f_ in glob.glob(os.path.join(CKD, 'ck_r%d_p%d_s*.pt*.tmp' % (RID, p))): os.remove(f_)
    def sha_sidecar(fn_):   # CX80: <ckpt>.sha256 = "hex size"; written after the rename; a checkpoint without it is not complete
        h_ = hashlib.sha256()
        with open(fn_, 'rb') as f_:
            for b_ in iter(lambda: f_.read(1 << 22), b''): h_.update(b_)
        open(fn_ + '.sha256.tmp', 'w').write('%s %d\n' % (h_.hexdigest(), os.path.getsize(fn_))); os.replace(fn_ + '.sha256.tmp', fn_ + '.sha256')
        return h_.hexdigest()
    def code_sha():
        h = hashlib.sha256()
        for f in ('solnet.py', 'steerlib.py', 'solcore.py', 'diloco_core.py', 'model.py', 'cx16.py'):
            fp = os.path.join(HERE, f)
            if os.path.exists(fp): h.update(open(fp, 'rb').read())
        return h.hexdigest()
    def ckname(s_): return os.path.join(CKD, 'ck_r%d_p%d_s%07d.pt' % (RID, p, s_))
    def cpu_t(x):
        if torch.is_tensor(x): return x.detach().cpu()
        if isinstance(x, tuple): return tuple(cpu_t(v) for v in x)
        if isinstance(x, list): return [cpu_t(v) for v in x]
        if isinstance(x, dict): return {k: cpu_t(v) for k, v in x.items()}
        return x
    def dev_t(x, pin=False):
        if torch.is_tensor(x): return (x.pin_memory() if pin and cuda else x) if pin else x.to(dev)
        if isinstance(x, tuple): return tuple(dev_t(v, pin) for v in x)
        if isinstance(x, list): return [dev_t(v, pin) for v in x]
        if isinstance(x, dict): return {k: dev_t(v, pin) for k, v in x.items()}
        return x
    def own_state():
        sd = {}
        for g in own:
            for li in G[g]:
                for n_, q in m.layers[li].named_parameters(): sd['layers.%d.%s' % (li, n_)] = q
        if p == 0: sd['tok_embeddings.weight'] = emb.weight
        if p == top: sd['norm.weight'] = m.norm.weight; sd['output.weight'] = tied
        return sd
    detector = None
    if guarded:
        if getattr(m.params, 'dropout', 0.0):
            raise ValueError('Network guard probes require dropout=0')
        detector = bguard.Guard(dict(C.DEF, **c), steps, UNIT, B, L, outp)
        # Network checkpoints follow ckpt.every, including forced stops.
        detector.ckx = set()
        checkpoint_vote = bguard.CheckpointVote(detector)
        # Fixed-reference probe (gd_ref, default on): the top owns the tied table and the targets, so only it needs the reference tokens.
        REFX = REFY = None
        if detector.ref and p == top:
            _rw = torch.from_numpy(bguard.reference_window(d, L, tr)).to(dev)
            REFX, REFY = _rw[None, :-1].contiguous(), _rw[None, 1:].contiguous()

    @torch.no_grad()
    def probe_stage(hidden, targets=None):
        # Use the same first sequence before and after the update. The incoming
        # activation is fixed so a change measures this stage's own weights.
        # targets: the reference targets for the fixed-reference probe (default: the live first sequence).
        rms, logits = [], []
        mask = torch.ones(L, L, dtype=torch.bool, device=dev).triu(1)
        for g in own:
            for li in G[g]:
                layer = m.layers[li]
                if detector.c['gd_alog']:
                    scores = C.attention_probe_logits(layer, hidden, fc, fs)
                    logits.append(float(scores.masked_fill(mask, 0).abs().max()))
                hidden = layer(hidden, fc, fs)
            rms.append(float(layer.pre_rms) if isinstance(layer, C.CutLayer)
                       else float(hidden.float().square().mean().sqrt()))
        loss = None
        if p == top:
            scores = m.output(m.norm(hidden))
            loss = float(F.cross_entropy(scores.flatten(0, 1), (y[:1] if targets is None else targets).flatten(), ignore_index=-1))
        return rms, logits, loss

    def guard_vote(step, decision, phase=0):
        # Reduce the four bguard severities. All stages must agree
        # before *any* writes, including pruning a previous good checkpoint.
        def receive(direction):
            key = (step, 2 * phase + direction)
            wait_until(lambda: hub.has('GUARD', key), 'guard', p + 1 if direction else p - 1)
            return hub.pop('GUARD', key)
        if p:
            decision = max(decision, receive(0))
        if p < top:
            hub.send(p + 1, 'GUARD', step, 2 * phase, decision)
            decision = receive(1)
        elif RR > 1:
            # Each top has reduced its pipeline. Exchange only that verdict,
            # then broadcast the global maximum down each pipeline.
            for peer in hub_o.links:
                hub_o.send(peer, 'GUARD', step, phase * RR + RID, decision)
            deadline = time.monotonic() + float(c.get('outer_timeout') or PT or 300)
            for peer in hub_o.links:
                key = (step, phase * RR + peer)
                with hub_o.cv:
                    hub_o.cv.wait_for(lambda: key in hub_o.inbox['GUARD'] or peer in hub_o.closed,
                                      timeout=max(0, deadline - time.monotonic()))
                if not hub_o.has('GUARD', key):
                    ft_exit(75, why=f'missing guard vote from replica {peer}')
                decision = max(decision, hub_o.pop('GUARD', key))
        if p:
            hub.send(p - 1, 'GUARD', step, 2 * phase + 1, decision)
        if decision == bguard.ROLLBACK:
            links = [hub.links[p - 1]] if p else []
            if p == top and RR > 1:
                links.extend(hub_o.links.values())
            for link in links:
                flushed = threading.Event()
                link.sq.put(flushed)
                flushed.wait(timeout=10)
            ft_exit(81, why='instability detected before checkpoint')
        return decision

    @torch.no_grad()
    def guard_fresh_input(step, hidden, tokens, mirror_sent):
        # The top owns the updated tied weights. Read the probe's first
        # sequence without changing the delayed embedding or its delta base.
        # Reuse the queued table when available. A final step or a fragment
        # launch without application has no new table, so send just those rows.
        key = (step, -1)
        if p == top and (not mirror_sent or MCHK):
            fresh = tied[tokens[:1]].float()
            if not mirror_sent:
                hub.send(0, 'GUARD', step, -1, pack(fresh, 'fp32'))
            if MCHK:
                print(json.dumps(dict(stage=p, rid=RID, GUARD_TABLE=step, digest=tsha(fresh))), flush=True)
        if p == 0:
            if mirror_sent:
                wait_until(lambda: hub.has('MIRROR', (step, 1)), 'guard', top)
                with hub.cv:
                    table = hub.inbox['MIRROR'][(step, 1)]  # apply_mirror consumes it later
                fresh = torch.from_numpy(table[tokens[:1].cpu().numpy()]).to(dev)
            else:
                wait_until(lambda: hub.has('GUARD', key), 'guard', top)
                fresh = unpack(hub.pop('GUARD', key), dev)
            if MCHK:
                print(json.dumps(dict(stage=p, rid=RID, GUARD_INPUT=step, digest=tsha(fresh),
                                      before=tsha(hidden.float()))), flush=True)
            hidden = fresh.to(hidden.dtype)
        else:
            wait_until(lambda: hub.has('ACT', key), 'guard', p - 1)
            hidden = unpack(hub.pop('ACT', key), dev).to(hidden.dtype)
        if p < top:
            h_ = hidden
            for g in own:
                for li in G[g]: h_ = m.layers[li](h_, fc, fs)
            hub.send(p + 1, 'ACT', step, -1, pack(h_, 'fp32'))
        return hidden

    @torch.no_grad()
    def guard_ref(step, dtype):
        # Fixed-reference probe after the update AND after averaging: the same held-out sequence at every check, propagated through the whole current
        # pipeline. The top sends the current tied rows of the reference tokens to stage 0 FIRST (it then waits on its own predecessor, so sending later
        # would deadlock), stage 0 starts from them, every stage forwards its output to the next under its own key (step, -2), separate from the live
        # probe's fresh input (step, -1) and the training activations (step, j >= 0). Every stage of a replica runs it at the same checks (detector.due).
        key = (step, -2)
        hidden = None
        if p == top:
            fresh = tied[REFX].float()
            if p == 0:
                hidden = fresh
            else:
                hub.send(0, 'GUARD', step, -2, pack(fresh, 'fp32'))
        if hidden is None:
            if p == 0:
                wait_until(lambda: hub.has('GUARD', key), 'guard', top)
                hidden = unpack(hub.pop('GUARD', key), dev)
            else:
                wait_until(lambda: hub.has('ACT', key), 'guard', p - 1)
                hidden = unpack(hub.pop('ACT', key), dev)
        hidden = hidden.to(dtype)
        if p < top:
            h_ = hidden
            for g in own:
                for li in G[g]: h_ = m.layers[li](h_, fc, fs)
            hub.send(p + 1, 'ACT', step, -2, pack(h_, 'fp32'))
        rms, logits, loss = probe_stage(hidden, REFY if p == top else None)
        return dict(rms=rms, alog=logits, loss=loss)

    def guard_before_average(step, hidden, before):
        # A single replica's damaged update can be masked by averaging.
        # Check the update locally before publishing it to the other replicas.
        rms, logits, loss = probe_stage(hidden)
        r = bguard._growth_ratio(rms, before[0])
        a = bguard._growth_ratio(logits, before[1])
        threshold = detector.c['gd_warm_jump' if step < detector.warm else 'gd_rms']
        limit = detector.c['gd_alog']
        bad = (not math.isfinite(r) or not math.isfinite(a) or
               (threshold > 0 and r > threshold) or (limit > 0 and a > limit) or
               (p == top and (not math.isfinite(loss) or
                              loss > before[2] * (1 + detector.c['gd_warm_rel']))))
        detector._gd_local = (step, rms, r, a)   # post-local-update readings, logged by the check after averaging
        if bad:
            print('GUARD before average', step, RID, p, r, a, loss, flush=True)
        guard_vote(step, bguard.ROLLBACK if bad else bguard.CLEAR, phase=1)

    def guard_step(step, hidden, before):
        post_rms, post_logits, post_loss = probe_stage(hidden)
        pre_rms, pre_logits, pre_loss = before
        detector._gd_rms, detector._gd_alog = post_rms, post_logits
        ref = guard_ref(step, hidden.dtype) if detector.ref else None
        rd = lambda v_: [round(float(x_), 4) for x_ in v_]
        # Same live sequence: pre-update, post-local-update (outer boundaries, before averaging) and post-update / post-average RMS.
        extra = dict(rms_pre=rd(pre_rms), rms_post=rd(post_rms))
        local = getattr(detector, '_gd_local', None)
        if local is not None and local[0] == step:
            extra.update(rms_local=rd(local[1]), local_update_rms_ratio=round(local[2], 3) if math.isfinite(local[2]) else 'inf',
                         local_update_alog_ratio=round(local[3], 3) if math.isfinite(local[3]) else 'inf')
        if ref is not None and ref['loss'] is not None:
            extra['ref_loss'] = round(ref['loss'], 5) if math.isfinite(ref['loss']) else 'inf'
        # Only the top has a loss. Other stages monitor activations and logits.
        loss = Lsum if p == top else 1.0
        fired = detector.observe(step, loss, detector,
                                 bguard._growth_ratio(post_rms, pre_rms),
                                 bguard._growth_ratio(post_logits, pre_logits), ref=ref, extra=extra)
        if p == top and (not math.isfinite(post_loss) or
                         post_loss > pre_loss * (1 + detector.c['gd_warm_rel'])):
            print('GUARD post-update loss spike', step, pre_loss, post_loss, flush=True)
            fired = True
        return guard_vote(step, bguard.ROLLBACK if fired else detector.network_vote)

    def save_ckpt(s_, verdict):
        forced = PODSTOP[0] or (RT is not None and RT.should_stop(s_))
        if not forced and (not CKE or (s_ >= S and s_ not in EXT_CK) or s_ % CKE):
            return
        os.makedirs(CKD, exist_ok=True)
        t0 = time.time()
        while anc:   # finish every open anchor chain (BWISH) first: same math, only earlier; afterwards nothing step-dependent is in flight except ROWS(s+1), which the top re-sends on resume
            if not bwish_task(): wait_until(lambda: any(hub.has('BWISH', (s2, 0)) for s2 in anc), 'ckpt')
        sync_dev()
        # The writer is synchronous. Leave model and optimizer storage where it
        # lives: torch.save stages CUDA tensors one storage at a time. Readers
        # map to CPU. Only the checksum threads continue after the save returns.
        ck = dict(step=s_, stage=p, rid=RID, cfg=c, code_sha256=code_sha(), t=time.time(),
                  params={k: v.detach() for k, v in own_state().items()}, opt=opt.state_dict(),
                  dec={g: prox[g].state_dict() for g in dg}, dec_grad={g: [q.grad.detach() if q.grad is not None else None for q in prox[g].parameters()] for g in dg},
                  popt=(popt.state_dict() if popt is not None else None), rb={g: [cpu_t(e) for e in rb[g]] for g in dg}, aq=cpu_t(aq), body_queue=cpu_t(body_queue), pl=pl[0], rep_ok=rep_ok[0], rep_done=rep_done[0],
                  rng=dict(rrng=rrng.get_state(), qgen=qgen.get_state().cpu(), torch=torch.get_rng_state(), numpy=np.random.get_state(), cuda=(torch.cuda.get_rng_state_all() if cuda else None)),
                  outer=(dict(gp=[g.detach() for g in gp], oopt=oopt.state_dict(), olog=olog) if RR > 1 else None),
                  metrics=dict(lf=st['lf'], step_t=st['step_t'], idle=st['idle']), steer=(RT.state_dict() if RT is not None else None))   # CX83: schedule + version history
        if predictor is not None:
            ck['stage_predictor'] = predictor.state_dict()
        if exchange is not None:
            ck['outer']['pending'] = checked_outer(exchange.state_dict)
        if guarded:
            ck['guard_state'] = detector.detector_state()
            ck['checkpoint_vote'] = checkpoint_vote.state_for_save(s_, verdict)
        if c.get('reseed'): ck['reseed'] = c['reseed']   # CX84 (M1)
        if FT: ck['rows'] = dict(Cm=(Cm.detach().cpu().clone() if Cm is not None else None), pend={k_: v_ for k_, v_ in rows_hist.items() if k_ > s_},
                                 mirror={k_: v_ for k_, v_ in mirror_hist.items() if k_ + 1 + ELAG > s_})   # CX80: C3 mirror + unconsumed ROWS; tag f: unconsumed MIRROR
        HBS['phase'] = 'ckpt'; hb_write(); fn = ckname(s_)
        if CK.get('split_rb'):   # the shipper preserves both files and their checksums
            rbd = ck.pop('rb'); torch.save(rbd, fn + '.rb.tmp'); os.replace(fn + '.rb.tmp', fn[:-3] + '.rb.pt'); del rbd
            if FT: SHAT.append(threading.Thread(target=sha_sidecar, args=(fn[:-3] + '.rb.pt',), daemon=True)); SHAT[-1].start()
        torch.save(ck, fn + '.tmp'); os.replace(fn + '.tmp', fn); HBS['phase'] = 'step'
        if FT: SHAT[:] = [t_ for t_ in SHAT if t_.is_alive()]; SHAT.append(threading.Thread(target=sha_sidecar, args=(fn,), daemon=True)); SHAT[-1].start()
        old = sorted(f_ for f_ in glob.glob(os.path.join(CKD, 'ck_r%d_p%d_s*.pt' % (RID, p))) if not f_.endswith('.rb.pt'))[:-CKK] if CKK > 0 else []
        for f in old:
            # Keep the last fully clear generation alongside rolling saves
            # while a prolonged, loss-only warning is being monitored.
            if guarded and checkpoint_vote.clean_step and f == ckname(checkpoint_vote.clean_step):
                continue
            for x_ in (f, f + '.sha256', f[:-3] + '.rb.pt', f[:-3] + '.rb.pt.sha256'):   # CX80 / CX80b
                if os.path.exists(x_): os.remove(x_)
        print(json.dumps(dict(stage=p, rid=RID, ckpt=fn, bytes=os.path.getsize(fn), save_s=round(time.time() - t0, 2))), flush=True)
    # CX84 (F67): pod-side deadline. File runs/<RUN>.deadline = {"deadline": unix, "grace_s": .., "run": RUN}; written at launch and refreshed (extended) by the orchestrator heartbeat.
    PODDL = (c.get('pod_deadline') or {}).get('file') or ''
    PODSTOP = [False]
    def pod_deadline_hit():
        try: d_ = json.load(open(PODDL))
        except (OSError, ValueError): return False
        fn_ = os.path.basename(PODDL)   # scope by exact run id: the stamp file is runs/<RUN>.deadline
        if d_.get('run') and fn_.endswith('.deadline') and d_['run'] != fn_[:-len('.deadline')]: return False
        return time.time() > float(d_['deadline']) + float(d_.get('grace_s', 3600))
    s0 = 0; MRES = [False]   # tag f: MRES = the checkpoint carries the pending MIRROR state
    if c.get('resume_step'):
        s0 = int(c['resume_step'])
        if FT and FT.get('verify', 1) and not os.path.exists(ckname(s0) + '.sha256'): ft_exit(78, why='checkpoint has no sha256 sidecar (incomplete) ' + ckname(s0))   # CX84 (L5)
        if FT and FT.get('verify', 1) and os.path.exists(ckname(s0) + '.sha256'):   # CX80: refuse a corrupt / partial checkpoint (exit 78 -> orchestrator picks an older step)
            want = open(ckname(s0) + '.sha256').read().split()[0]; h_ = hashlib.sha256()
            with open(ckname(s0), 'rb') as f_:
                for b_ in iter(lambda: f_.read(1 << 22), b''): h_.update(b_)
            if h_.hexdigest() != want: ft_exit(78, why='checkpoint sha256 mismatch ' + ckname(s0))
        ck = torch.load(ckname(s0), map_location='cpu', weights_only=False, mmap=True); assert ck['step'] == s0 and ck['stage'] == p   # CX80c: mmap so a 17 GB 1B main file does not OOM a 61 GB pod
        C.check_body_resume(ck.get('cfg'), c, cfg)
        if predictor is not None:
            predictor.load_state_dict(ck['stage_predictor'])
        if guarded:
            if RR > 1 and (ck['rid'] != RID or int(ck['cfg']['diloco']['R']) != RR):
                raise ValueError('Guarded recovery requires the matching replica and replica count')
            if 'guard_state' not in ck:
                raise ValueError('Guarded resume requires a checkpoint with detector history')
            detector.restored(ck['guard_state'])   # an older guard_state (no reference history) starts a fresh reference window, all else kept
            checkpoint_vote.restore(s0, ck.get('checkpoint_vote', {}))
        with torch.no_grad():
            for k, v in own_state().items(): v.copy_(ck['params'][k])
        opt.load_state_dict(ck['opt'])
        for g in dg:
            prox[g].load_state_dict(ck['dec'][g])
            for q, gr in zip(prox[g].parameters(), ck['dec_grad'][g]): q.grad = gr.to(dev) if gr is not None else None
        if popt is not None: popt.load_state_dict(ck['popt'])
        if popt is not None:   # the checkpoint's param_groups carry the old lr: the cfg plr must win (a changed plr was silently ignored on resume)
            for g_ in popt.param_groups:
                if g_['lr'] != c['plr']: print(json.dumps(dict(stage=p, rid=RID, PLR_FROM_CFG=c['plr'], plr_in_ckpt=g_['lr'])), flush=True)
                g_['lr'] = c['plr']
        def replay_error(reason):
            if FT and not c.get('allow_replay_free_resume'):
                ft_exit(78, why='refusing replay-free resume: ' + reason)
            C.replay_free_resume(c, reason)

        if RT is not None and ck.get('steer') is not None:
            RT.load_state(ck['steer'])
        if ck.get('rb') is None:   # split checkpoint
            rbf = ckname(s0)[:-3] + '.rb.pt'; ok_rb = os.path.exists(rbf)
            if ok_rb and FT and FT.get('verify', 1):
                ok_rb = os.path.isfile(rbf + '.sha256')
                if ok_rb:
                    with open(rbf + '.sha256') as side:
                        digest = side.read().split()
                    with open(rbf, 'rb') as stream:
                        sha = hashlib.sha256()
                        for block in iter(lambda: stream.read(1 << 22), b''):
                            sha.update(block)
                    ok_rb = bool(digest) and sha.hexdigest() == digest[0]
            if not ok_rb and dg and c['rep']:
                replay_error('missing or unverified replay file ' + rbf)
            ck['rb'] = torch.load(rbf, map_location='cpu', weights_only=False, mmap=True) if ok_rb else {g: [] for g in dg}
            print(json.dumps(dict(stage=p, rid=RID, replay='file' if ok_rb else 'absent')), flush=True)
        for g in dg:
            # nrb counts entries available before immediate delivery, so query
            # the next replay step for immediate anchors saved on this step.
            if c['rep'] and (g not in ck['rb'] or (not ck['rb'][g] and nrb(g, s0 + int(immediate)))):
                replay_error(f'empty or missing replay at cut {g} after step {s0}')
            if not ck['rb'].get(g):
                continue
            for e in ck['rb'][g]: rb[g].append(tuple(None if t_ is None else ((t_[0].pin_memory() if cuda else t_[0], t_[1]) if isinstance(t_, tuple) else t_.to(dev)) for t_ in e))
        body_queue[:] = dev_t(ck.get('body_queue', []), pin=bool(ANCPU))
        aq[:] = dev_t(ck['aq'], pin=bool(ANCPU)); pl[0] = ck['pl']; rep_ok[0] = ck['rep_ok']; rep_done[0] = ck['rep_done']   # CX80: ancpu keeps pending anchor items on the host (values unchanged)
        R_ = ck['rng']; rrng.set_state(R_['rrng']); qgen.set_state(R_['qgen']); torch.set_rng_state(R_['torch']); np.random.set_state(R_['numpy'])
        if cuda and R_['cuda'] is not None: torch.cuda.set_rng_state_all(R_['cuda'])
        if RR > 1:
            with torch.no_grad():
                for g, v in zip(gp, ck['outer']['gp']): g.copy_(v)
            old_dl = ck['cfg']['diloco']
            for key, default in [('H', 100), ('fragments', 1), ('overlap', 0), ('local_mix', 0.5)]:
                if DL.get(key, default) != old_dl.get(key, default) and (exchange or old_dl.get('pipeline')):
                    raise ValueError(f'cannot change diloco.{key} when resuming a pipelined run')
            if exchange is not None:
                exchange.restore(ck['outer'].get('pending'), s0)
            oopt.load_state_dict(ck['outer']['oopt']); olog[:] = ck['outer']['olog']
        st['lf'] = list(ck['metrics']['lf']); st['step_t'] = list(ck['metrics']['step_t'])
        print(json.dumps(dict(stage=p, rid=RID, RESUMED=s0, code_sha_match=(ck['code_sha256'] == code_sha()))), flush=True)
        FK = (c.get('steer') or {}).get('fork') if RT is not None else None
        if FK and int(FK['step']) == s0: RT.fork_reset(s0, FK.get('record'))   # CX84 (H1): branch from the parent's checkpoint: parent versions applying after N are dropped
        if c.get('reseed') and ck.get('reseed') != c['reseed']:   # CX83 noise-control branch: identical state, different stochastic-rounding / replay draws from here on (CX84 M1: once, not again when it resumes its own checkpoints)
            qgen.manual_seed(c['seed'] + 4242 + RO + 7919 * int(c['reseed'])); rrng.seed(c['seed'] + 5577 + RO + 7919 * int(c['reseed']))
            if RT is not None: RT.log('RESEED', salt=int(c['reseed']))
        if FT and ck.get('rows') is not None:   # CX80: restore the C3 mirror; the top re-sends the ROWS stage 0 had not consumed (exact bytes)
            if Cm is not None and ck['rows'].get('Cm') is not None: Cm.copy_(ck['rows']['Cm'].to(dev))
            MRES[0] = 'mirror' in ck['rows']   # older checkpoints: no MIRROR is pending (the next outer update re-syncs)
            if p == top and P > 1 and not JS:
                mp_ = ck['rows'].get('mirror') or {}
                for t_ in sorted(ck['rows']['pend']):   # same order as the original stream: MIRROR(t - 1 - ELAG) before ROWS(t)
                    if t_ - 1 - ELAG in mp_: hub.send(0, 'MIRROR', t_ - 1 - ELAG, 1, mp_[t_ - 1 - ELAG]); mirror_hist[t_ - 1 - ELAG] = mp_[t_ - 1 - ELAG]
                    hub.send(0, 'ROWS', t_, 0, ck['rows']['pend'][t_]); rows_hist[t_] = ck['rows']['pend'][t_]
        elif p == top and s0 < S and P > 1 and not JS: ux1 = rows_of(s0 + 1); hub.send(0, 'ROWS', s0 + 1, 0, (ux1, pack(tied.detach()[torch.from_numpy(ux1).to(dev)], 'fp32')))
    if JS:   # CX80 re-join: adopt the global state at outer step JS, continue from JS (own decoders / replay / AdamW from its checkpoint, or fresh)
        do_join(JS); s0 = JS; HBS['step'] = JS; rep_ok[0] = JS + 1; rep_done[0] = JS; aq[:] = []; body_queue.clear()
        if WR == 'q8d' and P > 1:   # C3 mirror re-sync: the top sends its full tied matrix once
            if p == top: Cm.copy_(tied.detach().float()); hub.send(0, 'MIRROR', JS, 0, Cm.cpu().numpy())
            elif p == 0:
                with hub.cv: hub.cv.wait_for(lambda: (JS, 0) in hub.inbox['MIRROR'] or bool(hub.closed), timeout=max(PT, 600))
                if not hub.has('MIRROR', (JS, 0)): ft_exit(75, why='join: no MIRROR from top')
                Cm.copy_(torch.from_numpy(hub.pop('MIRROR', (JS, 0))).to(dev))
                with torch.no_grad(): emb.weight.copy_(Cm.to(emb.weight.dtype))
        if p == top and P > 1:
            for t_ in range(JS + 1, min(S, JS + 1 + ELAG) + 1): send_rows(t_)
    print('stage', p, 'own groups', own, 'decoders', dg, 'steps', S, 'of', steps, 'mb', MB, 'sync', sync, 'dtop', dmode, 'wire', wire, flush=True)
    t_start = time.time(); last_rows = {}
    # =============================== LOCKSTEP ===============================
    def steer_sync(s_, start=False):   # CX83: stage 0 reads / validates, then the payload travels 0 -> 1 -> ... -> top on the lockstep link BEFORE ACT(s_); key (s_, 1) = start, (s_, 0) = poll
        k_ = (s_, 1 if start else 0)
        if p == 0:
            if start:
                if not RT.hist.recs: RT.init_fresh(c['steer'].get('initial'))
                if s0 > 0: RT.read_new(s0, replay=True)   # resume / fork: versions accepted before the kill but not in the checkpoint
                pl_ = RT.start_payload(); RT.write_state(s0)
            else: pl_ = RT.read_new(s_)
        else:
            wait_until(lambda: hub.has('STEER', k_), 'steer'); pl_ = hub.pop('STEER', k_)
            if start: RT.adopt(pl_, s0)
            else: RT.apply_payload(pl_, s_)
        if p < top: hub.send(p + 1, 'STEER', s_, 1 if start else 0, pl_)
        if p == 0 and not start: RT.apply_payload(pl_, s_)
    TLC = (c.get('steer') or {}).get('tele'); TL = None
    if RT is not None and TLC:   # CX83 telemetry config: {every: steps, every_s: seconds}; a summary leaves a stage when EITHER is reached
        TL = dict(every=int(TLC.get('every', 50)), every_s=float(TLC.get('every_s', 45)), i_step=len(st['step_t']), t=time.time(), w0=collections.Counter(st['wait']), idle0=st['idle'], sent0=collections.Counter(), sendt0=collections.Counter(),
                  bwb0=collections.Counter(), bwt0=collections.Counter(), pong0={}, gpu0=0, outer0=0.0, last_step=s0, cost=0.0, n=0, nrows=0)
        TL_UP, TL_DOWN = ('act', 'rows', 'steer'), ('dtop', 'embg', 'bwish')
        if p == 0 and TLC.get('hf'):   # HF copy of the rolling telemetry (batched, background; coordinator only)
            TL['hfup'] = SL.HFTeleUploader(RT, TLC['hf']['path'], os.path.join(RT.dir, 'telemetry.jsonl' if RR == 1 else 'telemetry_r%d.jsonl' % RID), min_s=TLC['hf'].get('min_s', 900), max_per_h=TLC['hf'].get('max_per_h', 60), put=TLC['hf'].get('put'))
    def tele_row(s_):
        now_ = time.time(); wall = max(1e-9, now_ - TL['t']); n = max(1, len(st['step_t']) - TL['i_step']); sm = float(np.mean(st['step_t'][TL['i_step']:])) if len(st['step_t']) > TL['i_step'] else 0.0
        dw = {k: st['wait'][k] - TL['w0'].get(k, 0.0) for k in st['wait']}; up = sum(dw.get(k, 0.0) for k in TL_UP); dn = sum(dw.get(k, 0.0) for k in TL_DOWN); idle = st['idle'] - TL['idle0']
        with hub.lock:
            sent = collections.Counter(); [sent.update({q: v}) for (k_, q), v in hub.sent.items()]; sendt = collections.Counter(hub.sendt); bwb = collections.Counter(hub.bwb); bwt = collections.Counter(hub.bwt)
        links = {}
        for q in sorted(hub.links):
            pg = hub.pong.get(q, []); i0 = TL['pong0'].get(q, 0); rt_ = [t3 - t0 - (t2 - t1) for (t0, t1, t2, t3) in pg[i0:]]; TL['pong0'][q] = len(pg)
            db, dt = bwb[q] - TL['bwb0'][q], bwt[q] - TL['bwt0'][q]
            links[str(q)] = dict(rtt_ms=(round(1000 * float(np.median(rt_)), 3) if rt_ else None), bw_MBps=(round(db / dt / 1e6, 1) if dt > 0 and db > 0 else None), sent_MB=round((sent[q] - TL['sent0'][q]) / 1e6, 3), send_block_s=round(sendt[q] - TL['sendt0'][q], 4))
        gpu = None
        if mon is not None and mon.v:
            g_ = [(u, mm) for (t_, u, mm) in mon.v[TL['gpu0']:]]; TL['gpu0'] = len(mon.v)
            if g_: gpu = dict(util=round(float(np.mean([u for u, _ in g_])), 1), mem_mib=max(mm for _, mm in g_), peak_alloc_mib=int(torch.cuda.max_memory_allocated() / 2**20))
        row = dict(kind='tele', stage=p, rid=RID, step=s_, x=round(RT.geo.x_of_step(s_), 6), t=round(now_, 2), wall_s=round(wall, 3), n_steps=n, step_s=round(sm, 5), compute_s=round(max(0.0, sm - (up + dn) / n), 5),
                   wait_up_s=round(up / n, 5), wait_down_s=round(dn / n, 5), idle_frac=round(min(1.0, idle / wall), 4), busy_frac=round(max(0.0, 1 - idle / wall), 4), links=links, gpu=gpu,
                   outer_s=round((st.get('outer_s', 0.0) - TL['outer0']) / n, 5) if RR > 1 else None, pid=os.getpid(), tele_cpu_frac=round(TL['cost'] / max(1e-9, now_ - t_start), 6))
        TL.update(t=now_, i_step=len(st['step_t']), w0=collections.Counter(st['wait']), idle0=st['idle'], sent0=sent, sendt0=sendt, bwb0=bwb, bwt0=bwt, outer0=st.get('outer_s', 0.0), last_step=s_)
        return row
    def tele_emit(row):
        if p == 0: SL.append_jsonl(os.path.join(RT.dir, 'telemetry.jsonl' if RR == 1 else 'telemetry_r%d.jsonl' % RID), row); TL['nrows'] += 1
        else: hub.send(p - 1, 'TELE', row['step'], row['stage'], row)   # CX84 (M2): key by the ORIGIN stage
    def tele_tick(s_):
        tc = time.time()
        for (k_, _), row in hub.pop_all('TELE'): tele_emit(row)   # forward / collect summaries of the stages above (tiny messages, no waiting)
        if s_ - TL['last_step'] >= TL['every'] or time.time() - TL['t'] >= TL['every_s']: tele_emit(tele_row(s_))
        TL['cost'] += time.time() - tc
    def eval_pass(s_):   # CX83: forward-only pass of the fixed held-out batches through all stages (fp32 wire, current weights after update s_)
        te_ = time.time(); bits = []
        with torch.no_grad():
            if p == top and P > 1: hub.send(0, 'ROWS', -s_, 0, (EUX, pack(tied.detach()[torch.from_numpy(EUX).to(dev)], 'fp32')))
            if p == 0:
                if P > 1: wait_until(lambda: hub.has('ROWS', (-s_, 0)), 'evrows'); ux_, rows_ = hub.pop('ROWS', (-s_, 0)); Wev = unpack(rows_, dev)
                else: Wev = tied.detach()[torch.from_numpy(EUX).to(dev)]
            for j in range(EVNB):
                if p == 0:
                    ii = torch.from_numpy(np.searchsorted(EUX, EX[j * EVBE:(j + 1) * EVBE])).to(dev); h0 = Wev[ii]
                else: wait_until(lambda: hub.has('ACT', (-s_, j)), 'evact'); h0 = unpack(hub.pop('ACT', (-s_, j)), dev)
                ins_, outs_ = fwd_own(h0)
                if p < top: hub.send(p + 1, 'ACT', -s_, j, pack(outs_[-1], 'fp32'))
                else:
                    lg = m.output(m.norm(outs_[-1])); yy = torch.from_numpy(EY[j * EVBE:(j + 1) * EVBE]).to(dev)
                    nl_ = F.cross_entropy(lg.reshape(-1, lg.size(-1)).float(), yy.reshape(-1), reduction='none').view(yy.shape).sum(1)
                    bits += [float(v_) / math.log(2) for v_ in nl_]
        if p == top:
            row = dict(protocol='replica-window-monitor', step=s_, x=round(RT.geo.x_of_step(s_), 6), bpc=sum(bits) / max(1, sum(ECHS)), n=len(bits), bits=bits, chars=ECHS, version=(RT.hist.active(s_) or {}).get('version'), chain=RT.hist.chain_hash()[:12],
                       eval_s=round(time.time() - te_, 2), rid=RID, t=round(time.time(), 2))
            SL.append_jsonl(os.path.join(RT.dir, 'evals.jsonl' if RR == 1 else 'evals_r%d.jsonl' % RID), row); print(json.dumps(dict(EVAL=dict(step=s_, bpc=round(row['bpc'], 5), n=len(bits), s=row['eval_s']))), flush=True)
    completed = s0
    if sync:
        TP = c.get('tprof'); tprof = [None]   # CX68 F41: [start_step, n_steps] torch.profiler window; prints per-op CPU/CUDA totals + GPU-kernel-busy fraction (absent = nothing)
        for s in range(s0 + 1, S + 1):
            if exchange is not None: checked_outer(exchange.check)
            HBS['step'] = s   # CX80 heartbeat
            if HBS['phase'] in ('init', 'connect'): HBS['phase'] = 'step'   # 11 Dec 2026: lockstep runs stayed in 'connect' until a checkpoint save, so recovery checks timed out
            if TP and s == TP[0] and cuda:
                sync_dev(); tprof[0] = (torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]), time.time()); tprof[0][0].__enter__()
            if RT is not None:   # CX83: start sync once, then the poll every RT.poll steps; knobs of this step
                if s == s0 + 1: steer_sync(s, start=True)
                if RT.poll_due(s): steer_sync(s)
                SK.clear(); SK.update(RT.knobs(s))
                replay_knobs_step = s
                if popt is not None:
                    if 'plr_mult' in SK: [g_.__setitem__('lr', c['plr'] * SK['plr_mult']) for g_ in popt.param_groups]; plr_on[0] = True
                    elif plr_on[0]: [g_.__setitem__('lr', c['plr']) for g_ in popt.param_groups]; plr_on[0] = False
            ts0 = time.time(); [g_.__setitem__('lr', lr_at(s)) for g_ in opt.param_groups]
            if INJ_SLEEP: time.sleep(INJ_SLEEP / 1000.0)   # CX83 test hook: artificially slow worker (compute-bound straggler)
            A_ = SK.get('anc', ANC)   # CX83 steer anc (SK empty = ANC)
            opt.zero_grad(set_to_none=True); x, y = batch(s); is_anc = A_ > 0 and s % A_ == 0
            if guarded:
                # Forced stops can arrive after the update. Probe all steps when
                # the supervisor may request one outside the regular cadence.
                if s % CKE == 0 or outer_boundary(s) or PODDL or RT is not None or s == S:
                    detector.ckx.add(s)
                checking = detector.due(s)
            if immediate:
                ensure_replay(s)
            predictions = {g: [] for g in feedback_groups} if is_anc and correct_body else None
            if p == 0 and s >= 2 + ELAG:
                wait_until(lambda: hub.has('ROWS', (s, 0)), 'rows'); ux, rows = hub.pop('ROWS', (s, 0))
                if mirror_due(s - 1 - ELAG): apply_mirror(s - 1 - ELAG)   # tag f: ROWS(s) is relative to the re-synced mirror
                if WR in ('fp32', 'fp32z'):
                    with torch.no_grad(): emb.weight[torch.from_numpy(ux).to(dev)] = unpack(rows, dev)
                else: apply_rows_to_emb(ux, rows)
            if p < top:
                history_inputs = {}
                use_history = switch and 200 < s <= switch and not is_anc
                fw = []
                for j, sl in enumerate(mbs):
                    if p == 0: h0 = m.dropout(emb(x[sl]))
                    else: wait_until(lambda: hub.has('ACT', (s, j)), 'act'); h0 = unpack(hub.pop('ACT', (s, j)), dev)
                    if guarded and checking and j == 0:
                        guard_input = h0[:1].detach()
                        before = probe_stage(guard_input)
                    if use_history:
                        hook = C.capture_history(m.layers[G[own[0]][-1]], history_inputs, j)
                        try:
                            ins, outs = fwd_own(h0)
                        finally:
                            hook.remove()
                    else:
                        ins, outs = fwd_own(h0)
                    fw.append((h0, outs)); hub.send(p + 1, 'ACT', s, j, pack(outs[-1], WA))
                    if j == 0 and MST: mstat('ACT', s, outs[-1])
                if is_anc:
                    anchor_open(s, fw[0][1][0].dtype); a = anc[s]
                    a['pred'] = predictions
                    a['snap'] = {li: snap_layer(li) for g in own for li in G[g]}
                    if PINA and cuda: a['ev'] = torch.cuda.Event(); a['ev'].record()
                    a['hin'] = torch.cat([h0_.detach() for h0_, _ in fw], 0)
                    for gi, g in enumerate(own):
                        if g in feedback_groups: a['z'][g] = torch.cat([o[gi].detach() for _, o in fw], 0)
                dts = []
                for j in range(MB):
                    wait_until(lambda: hub.has('DTOP', (s, j)), 'dtop'); dt_ = unpack(hub.pop('DTOP', (s, j)), dev); dts.append(dt_)
                    tot = wishes(fw[j][1], dt_, predictions, history_inputs.pop(j, None)); tot.backward(); fw[j] = None
                if is_anc: anc[s]['dt'] = torch.cat(dts, 0) if MB > 1 else dts[0]
                del dts, fw
                if immediate and is_anc:
                    while s in anc:
                        if not bwish_task():
                            wait_until(lambda: s not in anc or hub.has('BWISH', (s, 0)), 'synchronous anchor')
                if correct_body: apply_delayed_body(s)
                if p == 0:
                    ux = rows_of(s); gw = emb.weight.grad
                    hub.send(top, 'EMBG', s, 0, (ux, pack(gw[torch.from_numpy(ux).to(dev)], WE))); mstat('EMBG', s, gw[torch.from_numpy(ux).to(dev)]) if MST else None; emb.weight.grad = None
                ensure_replay(s)
            else:
                # Keep at most one backward pending. Send the next microbatch's
                # feedback first only if its input is ready. Never reorder gradient
                # accumulation, cross an optimizer step, or defer anchor work.
                pending = None
                hins = []; Lsum = 0.0; z_ = {g: [] for g in feedback_groups}; dts = []
                for j, sl in enumerate(mbs):
                    wait_until(lambda: hub.has('ACT', (s, j)), 'act'); h0 = unpack(hub.pop('ACT', (s, j)), dev); hins.append(h0)
                    if guarded and checking and j == 0:
                        guard_input = h0[:1].detach()
                        before = probe_stage(guard_input)
                    ins, outs = fwd_own(h0); Lf, dtop = readout(outs[-1], y[sl])
                    if switch and s > switch and not is_anc:
                        signal = predictor.predict(h0, dtop, fc, fs)
                        pk = pack_stage_feedback(signal, predictor.wire)
                    else:
                        signal = dtop
                        pk = pack(dtop, WD)
                    if j == 0 and MST: mstat('DTOP', s, signal)
                    for q in dtop_to: hub.send(q, 'DTOP', s, j, pk)
                    tot = wishes(outs, dtop, predictions); tot = Lf if tot is None else Lf + tot; Lsum += float(Lf)
                    if is_anc:
                        dts.append(dtop)
                        for gi, g in enumerate(own):
                            if g in feedback_groups: z_[g].append(outs[gi].detach())
                    if pending is not None:
                        pending.backward()
                        pending = None
                    if lookahead and not is_anc and j + 1 < MB and hub.has('ACT', (s, j + 1)):
                        pending = tot
                        st['lookahead_hits'] = st.get('lookahead_hits', 0) + 1
                    else:
                        tot.backward()
                    del outs, ins, tot
                st['lf'].append(Lsum)
                if c.get('nanguard', 1) and not math.isfinite(Lsum): print(json.dumps(dict(NANGUARD=1, stage=p, step=s, loss=Lsum)), flush=True); os._exit(3)   # CX68 F31
                if is_anc:
                    anchor_open(s, hins[0].dtype); a = anc[s]; a['dt'] = torch.cat(dts, 0)
                    for g in feedback_groups: a['z'][g] = torch.cat(z_[g], 0)
                    a['hin'] = torch.cat(hins, 0); a['pred'] = predictions
                    tw = top_true_wish(s, a['hin'], y)
                    anchor_items(s, tw)
                if predictor is not None:
                    sample = (a['hin'], a['dt'], a.pop('stage_target')) if is_anc else None
                    predictor.update(fc, fs, sample)
                    del sample
                del hins, dts, z_
                if correct_body: apply_delayed_body(s)
                ensure_replay(s)
                wait_until(lambda: hub.has('EMBG', (s, 0)), 'embg'); ux, rows = hub.pop('EMBG', (s, 0)); ix = torch.from_numpy(ux).to(dev)
                tied.grad[ix] = tied.grad[ix] + unpack(rows, dev)
            clip_step(s)
            if guarded and outer_boundary(s):
                guard_before_average(s, guard_input, before)
            _to = time.time(); nol_ = len(olog)
            outer_step(s)
            st['outer_s'] = st.get('outer_s', 0.0) + time.time() - _to
            mirror_sent = P > 1 and len(olog) > nol_ and s + 1 + ELAG <= RLIM
            if p == top and mirror_sent:
                tied_resync(s)   # tag f: before ROWS(s + 1 + ELAG), which is relative to the new mirror
            if p == top and s + 1 + ELAG <= RLIM:
                send_rows(s + 1 + ELAG)
            verdict = bguard.CLEAR
            if guarded:
                if checking:
                    post_input = guard_input
                    if outer_boundary(s) and P > 1:
                        post_input = guard_fresh_input(s, guard_input, x, mirror_sent)
                    verdict = guard_step(s, post_input, before)
                    detector.ckx.discard(s)
                else:
                    detector.observe(s, Lsum if p == top else 1.0, detector)
            completed = s
            save_mark(s); sync_dev(); st['step_t'].append(time.time() - ts0)
            if TL is not None: tele_tick(s)
            if RT is not None:   # CX83 held-out eval, metrics, check interval
                if EV and s % EV == 0: eval_pass(s)
                if p == top and RT.poll_due(s) and RT.dir:
                    lw = st['lf'][-RT.poll:]; gu_ = None
                    if cuda:
                        try: gu_ = int(torch.cuda.utilization())
                        except Exception: gu_ = None
                    SL.append_jsonl(os.path.join(RT.dir, 'metrics.jsonl' if RR == 1 else 'metrics_r%d.jsonl' % RID), dict(kind='train', step=s, x=round(RT.geo.x_of_step(s), 6), loss=float(np.mean(lw)), n=len(lw), s_per_step=round(float(np.mean(st['step_t'][-RT.poll:])), 4), gpu_util=gu_, rid=RID, wall=round(time.time() - t_start, 1)))
                if p == top and RT.check_due(s): SL.on_check(RT, s)
            if PODDL and pod_deadline_hit():   # CX84 (F67): pod-side deadline passed (+ grace) without an orchestrator extension -> checkpoint + stop the GPU work
                PODSTOP[0] = True; print(json.dumps(dict(POD_DEADLINE=1, stage=p, rid=RID, step=s, t=time.time())), flush=True)
            forced_save = PODSTOP[0] or (RT is not None and RT.should_stop(s))
            if not guarded or checkpoint_vote.allow(s, verdict, forced_save or s % CKE == 0):
                save_ckpt(s, verdict)
            elif PODSTOP[0] or (RT is not None and RT.should_stop(s)):
                ft_exit(81, why='guard refused a suspect forced checkpoint')
            if PODSTOP[0]: HBS['phase'] = 'podstop'; hb_write(); break
            if RT is not None and RT.should_stop(s):
                RT.log('STOP', step=s); HBS['phase'] = 'stopped'; hb_write(); break   # CX83 clean stop: all stages leave at the same step, right after the forced checkpoint
            if TP and tprof[0] is not None and s == TP[0] + TP[1] - 1:
                sync_dev(); pr_, tp0 = tprof[0]; pr_.__exit__(None, None, None); tw_ = time.time() - tp0; tprof[0] = None; ka = pr_.key_averages()
                kern = sum(e.self_device_time_total for e in ka if e.device_type == torch.autograd.DeviceType.CUDA) / 1e6
                print(json.dumps(dict(TPROF=dict(stage=p, steps=[TP[0], s], wall_s=round(tw_, 2), gpu_kernel_s=round(kern, 2), gpu_kernel_frac=round(kern / tw_, 3)))), flush=True)
                print(ka.table(sort_by='self_cuda_time_total', row_limit=18, max_name_column_width=60), flush=True); print(ka.table(sort_by='self_cpu_time_total', row_limit=14, max_name_column_width=60), flush=True)
            if MEMP and (s <= 3 or s % 10 == 0): memprobe(s)
            if s % c.get('log_every', 50) == 0 or s == S:
                print(json.dumps(dict(stage=p, step=s, wall=round(time.time() - t_start, 1), idle=round(st['idle'], 1), lf=(st['lf'][-1] if st['lf'] else None),
                                      s_per_step=round(float(np.mean(st['step_t'][-50:])), 4), mem=(int(torch.cuda.max_memory_allocated()) if cuda else 0), sent_B=int(sum(hub.sent.values())), rcvd_B=int(sum(hub.rcvd.values())), t=round(time.time(), 1))), flush=True)
    # =============================== ASYNC ===============================
    else:
        pend = {}; act0 = {}; fwd_next = 1; bwd_next = 1
        def apply_rows():
            for (s_, _), (ux, rows) in hub.pop_all('ROWS'):
                with torch.no_grad(): emb.weight[torch.from_numpy(ux).to(dev)] = unpack(rows, dev)
                last_rows['s'] = s_
        def do_fwd(s_):   # lower stage forward under no_grad (backward recomputes with current weights)
            x_, _ = batch(s_)
            if p == 0: apply_rows(); hin = None
            else: hin = unpack(hub.pop('ACT', (s_, 0)), dev)
            with torch.no_grad():
                h0 = m.dropout(emb(x_)) if p == 0 else hin; ins, outs = fwd_own(h0)
            hub.send(p + 1, 'ACT', s_, 0, pack(outs[-1], WA)); pend[s_] = (hin, time.time())
            if FL > 0: act0[s_] = outs[-1].detach().clone()
            if ANC > 0 and s_ % ANC == 0:
                anchor_open(s_, outs[0].dtype); a = anc[s_]
                a['snap'] = {li: snap_layer(li) for g in own for li in G[g]}; a['hin'] = h0.detach().clone()
                if PINA and cuda: a['ev'] = torch.cuda.Event(); a['ev'].record()
                for gi, g in enumerate(own):
                    if g in feedback_groups: a['z'][g] = outs[gi].detach().clone()
        def do_bwd(s_):
            ts0 = time.time(); [g_.__setitem__('lr', lr_at(s_)) for g_ in opt.param_groups]; opt.zero_grad(set_to_none=True)
            dtop = unpack(hub.pop('DTOP', (s_, 0)), dev); hin, tf_ = pend.pop(s_); x_, _ = batch(s_)
            if s_ in anc: anc[s_]['dt'] = dtop
            st['stale'].append(fwd_next - 1 - s_)
            if p == 0: apply_rows(); h0 = m.dropout(emb(x_))
            else: h0 = hin
            ins, outs = fwd_own(h0); st['nrecomp'] += 1
            if FL > 0:
                da = outs[-1].detach() - act0.pop(s_); dtop = dtop + FL * (da.shape[0] * da.shape[1]) * dtop * (dtop * da).sum(-1, keepdim=True)
            ensure_replay(s_)
            tot = wishes(outs, dtop); tot.backward(); del outs, ins, tot
            if p == 0:
                ux = rows_of(s_); gw = emb.weight.grad
                hub.send(top, 'EMBG', s_, 0, (ux, pack(gw[torch.from_numpy(ux).to(dev)], 'fp32'))); emb.weight.grad = None
            clip_step(s_); save_mark(s_); st['step_t'].append(time.time() - ts0)
        def do_top(s_):
            ts0 = time.time(); [g_.__setitem__('lr', lr_at(s_)) for g_ in opt.param_groups]; opt.zero_grad(set_to_none=True)
            _, y_ = batch(s_); h0 = unpack(hub.pop('ACT', (s_, 0)), dev)
            ins, outs = fwd_own(h0); Lf, dtop = readout(outs[-1], y_)
            pk = pack(dtop, WD)
            for q in dtop_to: hub.send(q, 'DTOP', s_, 0, pk)
            if ANC > 0 and s_ % ANC == 0:
                anchor_open(s_, h0.dtype); a = anc[s_]; a['dt'] = dtop
                for gi, g in enumerate(own):
                    if g in feedback_groups: a['z'][g] = outs[gi].detach()
                tw = top_true_wish(s_, h0, y_); anchor_items(s_, tw)
            ensure_replay(s_)
            tot = wishes(outs, dtop); tot = Lf if tot is None else Lf + tot; st['lf'].append(float(Lf))
            if c.get('nanguard', 1) and not math.isfinite(st['lf'][-1]): print(json.dumps(dict(NANGUARD=1, stage=p, step=s_, loss=st['lf'][-1])), flush=True); os._exit(3)   # CX68 F31: watcher resumes from the last full-state checkpoint
            tot.backward(); del outs, ins, tot
            for (se, _), (ux, rows) in hub.pop_all('EMBG'):
                tied.grad.index_add_(0, torch.from_numpy(ux).to(dev), unpack(rows, dev)); st['emb_lag'].append(s_ - se)
            clip_step(s_)
            if s_ < S: ux1 = rows_of(s_ + 1); hub.send(0, 'ROWS', s_ + 1, 0, (ux1, pack(tied.detach()[torch.from_numpy(ux1).to(dev)], 'fp32')))
            save_mark(s_); st['step_t'].append(time.time() - ts0)
        while bwd_next <= S:
            if p == top:
                if hub.has('ACT', (bwd_next, 0)): do_top(bwd_next); bwd_next += 1
                elif not idle_work(): wait_until(lambda: hub.has('ACT', (bwd_next, 0)), 'act')
            else:
                if bwd_next in pend and hub.has('DTOP', (bwd_next, 0)): do_bwd(bwd_next); bwd_next += 1
                elif fwd_next <= S and (fwd_next - bwd_next < W if p == 0 else hub.has('ACT', (fwd_next, 0))): do_fwd(fwd_next); fwd_next += 1
                elif not idle_work():
                    wait_until(lambda: (bwd_next in pend and hub.has('DTOP', (bwd_next, 0))) or (fwd_next <= S and (fwd_next - bwd_next < W if p == 0 else hub.has('ACT', (fwd_next, 0))))
                               or (p < top and any(hub.has('BWISH', (s_, 0)) for s_ in anc)), 'any')
                    continue
            s = bwd_next - 1
            if s > 0 and (s % c.get('log_every', 50) == 0 or s == S) and st.get('_lg') != s:
                st['_lg'] = s; print(json.dumps(dict(stage=p, step=s, wall=round(time.time() - t_start, 1), idle=round(st['idle'], 1), lf=(st['lf'][-1] if st['lf'] else None),
                                      stale=(float(np.mean(st['stale'][-50:])) if st['stale'] else 0), mem=(int(torch.cuda.max_memory_allocated()) if cuda else 0), sent_B=int(sum(hub.sent.values())), rcvd_B=int(sum(hub.rcvd.values())), t=round(time.time(), 1))), flush=True)   # CX68: bytes + wall clock per log line
        completed = bwd_next - 1
    # ---------------- finish ----------------
    shutdown_deadline = time.monotonic() + 30
    if exchange is not None:
        checked_outer(exchange.finish, max(0, shutdown_deadline - time.monotonic()))
    sync_dev(); wall = time.time() - t_start; stop_ping.set()
    if HBS['phase'] not in ('podstop', 'stopped'): HBS['phase'] = 'done'
    hb_write()
    while p < top and anc and any(hub.has('BWISH', (s_, 0)) for s_ in anc): bwish_task()   # forward the last BWISHes down so lower stages do not block
    close_network([hub] if hub_o is None else [hub, hub_o], shutdown_deadline)
    drain_checksums(shutdown_deadline)

    gu = [u for (t_, u, mm) in (mon.v if mon else []) if t_start + 5 < t_ < t_start + wall]
    rtt = {str(q): [round(t3 - t0 - (t2 - t1), 6) for (t0, t1, t2, t3) in v] for q, v in hub.pong.items()}
    res = dict(clip_nonfinite_skips=st["clip_nonfinite_skips"], cfg=c, stage=p, own=own, decoders=dg, steps=completed, sched_steps=steps, wall_s=round(wall, 2), idle_s=round(st['idle'], 2), busy_frac=1 - st['idle'] / max(wall, 1e-9),
               wait_s={k: round(v, 2) for k, v in st['wait'].items()}, tasks=dict(st['tasks']), task_s={k: round(v, 2) for k, v in st['task_s'].items()},
               gpu_util_mean=(float(np.mean(gu)) if gu else None), gpu_util_n=len(gu), gpu_mem_max_mib=(max(mm for (_, _, mm) in mon.v) if mon and mon.v else None),
               sent_bytes={'%s>%s' % k: v for k, v in hub.sent.items()}, sent_n={'%s>%s' % k: v for k, v in hub.nsent.items()}, rcvd_bytes={'%s<%s' % k: v for k, v in hub.rcvd.items()},
               rtt=rtt, step_t=st['step_t'], lf=st['lf'], stale=st['stale'], nrecomp=st['nrecomp'], emb_lag=st['emb_lag'], dlv_lag=st['dlv_lag'], marks={str(k): v for k, v in marks.items() if k <= completed},
               peak_mem=(int(torch.cuda.max_memory_allocated()) if cuda else 0), t_start=t_start, mstat=st['mstat'], dcos=st['dcos'],
               gn=[[round(float(v_), 5) for v_ in x_] for x_ in st['gn']], pl=[(s_, float(v_)) for s_, v_ in st['pl']],
               lat=[(k, q, s_, j, n, round(tw, 4), round(tr_, 4)) for (k, q, s_, j, n, tw, tr_) in hub.lat[:4000]])
    if predictor is not None:
        res.update(stage_predictor_updates=predictor.updates,
                   stage_predictor_params=sum(q.numel() for q in predictor.model.parameters()))
    if lookahead and p == top:
        res['lookahead_hits'] = st.get('lookahead_hits', 0)
    if hub_o is not None:
        res.update(outer_log=olog, outer_s=st.get('outer_s', 0.0),
                   outer_sent_bytes=sum(v for (kind, _), v in hub_o.sent.items() if kind == 'OUT'))
    json.dump(res, open('%s_p%d.json' % (outp, p), 'w'))
    print('DONE stage', p, 'wall', round(wall, 1), 'idle', round(st['idle'], 1), 'busy', round(res['busy_frac'], 3), 'gpu', res['gpu_util_mean'], flush=True)

if __name__ == '__main__':
    p, outp = int(sys.argv[1]), sys.argv[2]; arg = sys.argv[3]
    if arg.startswith('@'):
        with open(arg[1:]) as config_file:
            cfg = json.load(config_file)
    else:
        cfg = json.loads(arg)
    import manifest as MFT   # core F81
    MFT.check_keys(cfg, C.DEF, 'solnet.py')
    if cfg.get('data54'): patch(cfg.pop('data54'))
    amp = MFT.amp_requested(cfg); cfg.pop('amp', None); cfg.pop('amp54', None)   # CX99/F81
    if cfg.get('memcap_gb') and torch.cuda.is_available():   # CX68 F36: emulate a smaller card (e.g. 24 GB) on a big GPU
        target = torch.device(cfg.get('device', 'cuda'))
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(cfg['memcap_gb']) * 2**30 / torch.cuda.get_device_properties(target).total_memory), target)
    if cfg.pop('tf32', False): torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    if amp:
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False): main(p, outp, dict(cfg, amp54=True))
    else: main(p, outp, cfg)
