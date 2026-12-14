"""Anticipated Feedback on FineWeb. Use --demo for a short CPU run without a dataset.

Two identical GPTs see the same text. One uses ordinary backprop (BP). In the other
(AF), a decoder estimates the gradient between two groups of layers. By default, every
tenth step an exact gradient trains both the lower layers and the decoder. Start at
af_backward() to see the learning rule. The BP model is only a measuring stick.
"""
import argparse
import copy
import math
import random
import time
from collections import deque
from itertools import cycle
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# Edit here. Larger examples (width, depth, heads, mlp_ratio):
# (256, 8, 8, 2) for a wider model, (768, 12, 12, 4) for about 124M parameters.
width, depth, heads, mlp_ratio = 128, 4, 4, 2
batch_size, length = 4, 64
anchor_every = 10       # default. Try 40 for one quarter as many anchors.
anchor_switch = None    # e.g. (5000, 40) keeps 10 through step 5000, then uses 40
delivery = "immediate"  # immediate, decoder-only, da1 or delayed-abr
replay_size = 16        # saved anchor batches, 0 disables replay
steps = 5000
token_multiple = None   # set to 20 or 200 to replace steps with tokens per non-embedding weight
lr, decoder_lr = 0.0006, 0.001
seed = 42

vocab = 50257  # GPT-2 tokenizer

class Block(nn.Module):
    """Pre-norm transformer block with causal attention and QK normalization."""
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, mlp_ratio * width),
                                 nn.GELU(), nn.Linear(mlp_ratio * width, width))
        self.register_buffer("mask", torch.ones(length, length).triu(1).bool())

    def forward(self, x):
        b, t, d = x.shape
        qkv = self.qkv(self.norm(x)).view(b, t, 3, heads, d // heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # [batch, heads, time, head width]
        q, k = F.rms_norm(q, (d // heads,)), F.rms_norm(k, (d // heads,))
        # Explicit attention lets us differentiate twice when fitting the decoder.
        scores = q @ k.transpose(-1, -2) / math.sqrt(d // heads)
        weights = scores.masked_fill(self.mask[:t, :t], -torch.inf).softmax(dim=-1)
        x = x + self.out((weights @ v).transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(x)

class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.position = nn.Parameter(torch.randn(length, width) * 0.02)
        self.lower = nn.Sequential(*(Block() for _ in range(depth // 2)))
        self.upper = nn.Sequential(*(Block() for _ in range(depth - depth // 2)))
        self.norm = nn.LayerNorm(width)

    def inputs(self, x):
        return self.embed(x) + self.position[:x.size(1)]

    def readout(self, top):
        return F.linear(self.norm(top), self.embed.weight)  # tied token weights

    def forward(self, x):
        return self.readout(self.upper(self.lower(self.inputs(x))))

class Decoder(nn.Module):
    """Learn a local proxy for the upper layers. Only its derivative matters."""
    def __init__(self):
        super().__init__()
        self.block = Block()
        self.proj = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.proj.weight)  # identity proxy until the first anchor

    def forward(self, cut, broadcast, learn=False):
        z = cut.detach().requires_grad_()
        proxy = z + self.proj(self.block(z))
        # Map the top gradient back through the proxy: J_proxy(z).T @ broadcast.
        # Keep this derivative's graph only when training the decoder itself.
        return torch.autograd.grad(proxy, z, broadcast.detach(), create_graph=learn)[0]

def loss(logits, targets):
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())

def af_backward(model, decoder, x, y, anchor):
    inputs = model.inputs(x)
    cut = model.lower(inputs)
    # Same activations, separate graphs. Only anchors need the upper block's input gradient.
    boundary = cut.detach().requires_grad_(anchor)
    top = model.upper(boundary)
    top.retain_grad()
    loss(model.readout(top), y).backward()  # trains the upper layers, stops at the cut

    broadcast = top.grad  # d(loss)/d(top), available every step
    use_true = anchor and delivery == "immediate"
    feedback = boundary.grad if use_true else decoder(cut, broadcast)
    cut.backward(feedback)  # trains the lower layers exactly once
    if not anchor:
        return None, None

    example = (cut.detach(), broadcast, boundary.grad)
    if delivery in ("da1", "delayed-abr"):
        # We already used a prediction. Deliver just the missing part next step.
        saved = inputs.detach() if delivery == "da1" else x
        return None, (example, saved, boundary.grad - feedback)
    return example, None  # decoder-only uses the prediction even on anchors

def deliver(model, pending):
    example, saved, residual = pending
    # Recompute with today's weights. DA1 stops at the saved input. Delayed ABR
    # recomputes from token IDs so the embedding also receives the correction.
    inputs = saved if delivery == "da1" else model.inputs(saved)
    model.lower(inputs).backward(residual)
    return example

def fit_decoder(decoder, optimizer, example):
    cut, broadcast, target = example
    prediction = decoder(cut, broadcast, learn=True)
    # Replaying a saved example uses this same normalized loss.
    scale = target.square().sum().clamp_min(1e-20)
    error = (prediction - target).square().sum() / scale
    raw = (broadcast - target).square().sum() / scale  # identity baseline on the same batch
    optimizer.zero_grad(set_to_none=True)
    error.backward()  # no path back into either language model
    optimizer.step()
    return torch.stack([error.detach(), raw])

def train(shards, args, device):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    with torch.device("meta" if args.dry_run else "cpu"):
        model = TinyGPT()
    total = sum(p.numel() for p in model.parameters())
    body = total - model.embed.weight.numel() - model.position.numel()
    n = batch_size * length
    count = args.steps if args.x is None else math.ceil(args.x * body / n)
    # Keep validation separate even when we cycle through the data again.
    valid_tokens = shards[0][:16 * n + 1]
    shards = [shards[0][16 * n + 1:], *shards[1:]]
    available = sum((len(shard) - 1) // n for shard in shards)
    print(f"{device} | {total:,} params/model ({body:,} non-embedding) | {n} tokens/step")
    print(f"{count:,} steps | {count*n:,} tokens/model ({count*n/body:.2f}x) | "
          f"{count/available:.3g} data passes | anchor every {anchor_every} | replay {replay_size}")
    if anchor_switch is not None:
        after, new_interval = anchor_switch
        if not 0 < after < count or new_interval < 1:
            raise ValueError("Choose a switch inside the run and a positive interval.")
        print(f"After step {after}, use every {new_interval}th global step as an anchor.")
    if count > available:
        print("Training data will repeat. Supply more shards with --data for fresh tokens.")
    if args.dry_run:
        return
    model.to(device)
    reference = copy.deepcopy(model)
    decoder = Decoder().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    bp_opt = torch.optim.AdamW(reference.parameters(), lr=lr)
    dec_opt = torch.optim.AdamW(decoder.parameters(), lr=decoder_lr)
    memory, errors = deque(maxlen=replay_size), []
    pending = None
    if args.out:
        from safetensors.torch import save_file
        args.out.mkdir(parents=True, exist_ok=False)

    def batches(tokens):
        for i in range(0, len(tokens) - n, n):
            ids = tokens[i:i + n + 1]
            if ids.max() >= vocab:
                raise ValueError("Expected GPT-2 token IDs from 0 to 50256.")
            data = torch.tensor(ids.astype("int64"), device=device)
            yield data[:-1].view(batch_size, length), data[1:].view(batch_size, length)

    valid = list(batches(valid_tokens))
    stream = (pair for shard in cycle(shards) for pair in batches(shard))

    @torch.no_grad()
    def evaluate(net):
        return torch.stack([loss(net(x), y) for x, y in valid]).mean().item()

    print(f"Delivery {delivery} | gradient errors measured only on fresh arrivals")
    print("Positive gap = BP leads. Gradient errors compare the decoder with the raw broadcast.")
    print(" step   sec  lower      decoder   val_AF   val_BP      gap   grad_err  raw_err")
    start = time.monotonic()
    for step in range(1, count + 1):
        x, y = next(stream)
        bp_opt.zero_grad(set_to_none=True)
        loss(reference(x), y).backward()
        bp_opt.step()

        # Keep the optimizer, decoder and replay memory when the interval changes.
        interval = new_interval if anchor_switch and step > after else anchor_every
        anchor = step % interval == 0
        opt.zero_grad(set_to_none=True)
        example, outgoing = af_backward(model, decoder, x, y, anchor)
        # A delayed correction adds to this batch's gradients before the one Adam step.
        corrected = pending is not None
        if corrected:
            example = deliver(model, pending)
        pending = outgoing
        opt.step()

        # Measure fresh anchors before fitting. Never count a replay as a new measurement.
        source = "idle"
        if example is not None:
            memory.append(example)
            errors.append(fit_decoder(decoder, dec_opt, example))
            source = "anchor"
        elif memory:
            fit_decoder(decoder, dec_opt, rng.choice(memory))
            source = "replay"

        if step in (1, anchor_every, anchor_every + 1, 20, 50, 100, count) or step % 250 == 0:
            af, bp = evaluate(model), evaluate(reference)
            lower = "exact" if anchor and delivery == "immediate" else "predicted"
            if corrected:
                lower = "pred+corr"
            line = f"{step:5} {time.monotonic()-start:5.0f}  {lower:10} {source:7}"
            line += f" {af:8.4f} {bp:8.4f} {af-bp:+8.4f}"
            if errors:
                learned, raw = torch.stack(errors).mean(0).tolist()
                if not math.isfinite(learned + raw):
                    raise FloatingPointError("Non-finite gradient error")
                line += f" {learned:10.4f} {raw:8.4f}"
                errors.clear()
            print(line, flush=True)
            if not math.isfinite(af + bp):
                raise FloatingPointError("Non-finite validation loss")
        if args.out and step in (100, 1000, count):
            for name, net in [("af", model), ("bp", reference), ("decoder", decoder)]:
                weights = {k: v.cpu() for k, v in net.state_dict().items()}
                save_file(weights, args.out / f"{name}-{step}.safetensors")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--demo", action="store_true", help="run 50 CPU steps on generated text")
    source.add_argument("--data", type=Path, nargs="+", help="one or more FineWeb shards")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int)
    budget.add_argument("--x", type=float, default=token_multiple)
    parser.add_argument("--anchor-every", type=int, default=anchor_every, help="full backward pass every K steps (default 10)")
    parser.add_argument("--delivery", default=delivery, choices=["immediate", "decoder-only", "da1", "delayed-abr"])
    parser.add_argument("--no-replay", action="store_true", help="fit the decoder only on fresh anchors")
    parser.add_argument("--dry-run", action="store_true", help="show model and budget, then exit")
    parser.add_argument("--out", type=Path, help="optional new directory for weights")
    args = parser.parse_args()
    if args.demo:
        # Same learning rule, tiny byte vocabulary. No FineWeb file or GPU needed.
        if args.out:
            parser.error("Use --out with FineWeb only. Demo weights have different dimensions.")
        width, depth, heads, mlp_ratio = 32, 4, 2, 2
        vocab, length, batch_size, steps = 256, 32, 4, 50
        torch.set_num_threads(1)
    if args.steps is not None:
        args.x = None  # an explicit step count overrides the token_multiple setting
    else:
        args.steps = steps
    anchor_every, delivery = args.anchor_every, args.delivery
    replay_size = 0 if args.no_replay else replay_size
    device = "cpu" if args.demo else ("cuda" if torch.cuda.is_available() else "mps")
    if delivery not in ("immediate", "decoder-only", "da1", "delayed-abr"):
        parser.error("Unknown delivery setting.")
    if not args.dry_run and device == "mps" and not torch.backends.mps.is_available():
        parser.error("Use a CUDA or Apple Metal GPU.")
    if min(width, heads, mlp_ratio, length, batch_size, anchor_every) < 1 or depth < 2 or width % heads:
        parser.error("Use positive dimensions, at least two layers and width divisible by heads.")
    if replay_size < 0 or (args.out and args.out.exists()):
        parser.error("Choose nonnegative replay_size and a new --out directory.")
    if args.steps < 1 or (args.x is not None and not 0 < args.x < math.inf):
        parser.error("Choose a positive training budget.")
    if args.demo:
        print("CPU demo | generated text, byte tokens | for learning the mechanics only")
        rng = random.Random(seed)
        text = "".join(f"card {rng.randrange(10)} sends feedback to card {rng.randrange(10)}.\n"
                       for _ in range(1024))
        train([np.frombuffer(text.encode("ascii"), dtype=np.uint8)], args, device)
        raise SystemExit(0)
    args.data = args.data or [Path("fineweb_train_000001.bin")]
    if len({path.resolve() for path in args.data}) != len(args.data):
        parser.error("Supply each shard once to keep validation out of training.")
    shards = []
    for path in args.data:
        if not path.is_file():
            parser.error(f"Missing {path}. See README.md for the FineWeb download.")
        header = np.fromfile(path, dtype="<i4", count=256)
        size = path.stat().st_size
        if size <= 1024 or tuple(header[:2]) != (20240520, 1) or size != 1024 + 2 * int(header[2]):
            parser.error(f"Invalid or incomplete FineWeb shard: {path}")
        shards.append(np.memmap(path, mode="r", dtype="<u2", offset=1024))
    if len(shards[0]) < 17 * batch_size * length + 2:
        parser.error("The first shard must hold 16 validation batches and one training batch.")
    train(shards, args, device)
