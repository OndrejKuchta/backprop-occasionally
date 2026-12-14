"""Paper reference for tied AF/BP language models. See core/README.md."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

CORE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CORE / "sol"))
from solcore import evaluate_ps, ModelArgs, Transformer

FIXTURE = CORE / "tests/fixtures/tok_fwgpt2.npz"
SHA256 = "a46d8875b8b141321c1e064a451d6d9fca7326396401fbdcc73a06a4ec55da8e"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dataset(split):
    if not FIXTURE.exists():
        raise FileNotFoundError("Run core/tools/prepare_eval.py first. See core/README.md.")
    if digest(FIXTURE) != SHA256:
        raise ValueError("unexpected FineWeb evaluation data")
    with np.load(FIXTURE, allow_pickle=True) as data:
        sizes = data["toklen"]
        streams, lengths = [], []
        for prefix, targets in zip(data[split+"_prefix"], data[split+"_scored"], strict=True):
            streams.append((np.concatenate([prefix, targets]), len(prefix)))
            lengths.append(int(sizes[targets].sum()))
    return streams, lengths


def assemble(parts):
    state, owners, steps = {}, {}, {}
    for part in parts:
        stage = part.get("stage")
        if stage is not None:
            step = part["step"]
            values = tuple(step) if isinstance(step, (list, tuple)) else (step,)
            if stage in steps or len(set(values)) != 1:
                raise ValueError("duplicate stage or inconsistent replica steps")
            steps[stage] = values
        elif len(parts) != 1:
            raise ValueError("multi-file evaluation requires stage metadata")
        for key, value in part.get("params", part.get("body", part)).items():
            if key in state:
                raise ValueError("duplicate parameter " + key)
            if not torch.is_tensor(value) or value.dtype != torch.float32:
                raise ValueError("expected FP32 tensor for " + key)
            state[key], owners[key] = value, stage
    if steps and (set(steps) != set(range(len(parts))) or len(set(steps.values())) != 1):
        raise ValueError("missing stage or mixed snapshot steps")
    emb, out = "tok_embeddings.weight", "output.weight"
    if steps:
        # Stage zero can contain a sparse, stale mirror. The last stage owns the tie.
        if owners.get(out) != max(steps) or owners.get(emb, 0) != 0:
            raise ValueError("wrong tied-weight owner")
        state[emb] = state[out]
    elif emb in state and out in state and not torch.equal(state[emb], state[out]):
        raise ValueError("ambiguous tied weights")
    return state, steps[0][0] if steps else parts[0].get("step")


def build(state, head_dim=None):
    vocab, dim = state["output.weight"].shape
    gain = state.get("layers.0.attention.q_norm.weight")
    if gain is not None:
        if head_dim and head_dim != gain.numel():
            raise ValueError("head width disagrees with QK norm")
        head_dim = gain.numel()
    if not head_dim or head_dim <= 0 or dim % head_dim:
        raise ValueError("provide a valid --head-dim for weights without QK norm")
    nl = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("layers."))
    kv = state["layers.0.attention.wk.weight"].shape[0]
    model = Transformer(ModelArgs(dim=dim, n_layers=nl, n_heads=dim//head_dim,
                                  n_kv_heads=kv//head_dim, vocab_size=vocab,
                                  multiple_of=4, max_seq_len=1024, qknorm=gain is not None))
    model.load_state_dict(state, strict=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", nargs="+", type=Path)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--head-dim", type=int)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu",
                        help="CPU is the reference. GPU modes are for cross-checks.")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    streams, lengths = dataset(args.split)
    state, step = assemble([torch.load(p, map_location="cpu", weights_only=True, mmap=True)
                            for p in args.weights])
    model = build(state, args.head_dim)
    del state
    if model.vocab_size != 50257:
        raise ValueError("paper protocol requires the FineWeb GPT-2 vocabulary")
    model.to(args.device)
    score, details = evaluate_ps(model, streams, sum(lengths), 1024, args.device)
    print(json.dumps(dict(protocol="fw-gpt2-bpb-v1", split=args.split, data_sha256=SHA256,
                          weights_sha256=[digest(p) for p in args.weights], step=step,
                          torch_version=torch.__version__, device=args.device, precision="fp32",
                          reference=args.device == "cpu",
                          threads=4, context=1024, documents=len(streams), bytes=sum(lengths),
                          targets=sum(len(a)-pl for a, pl in streams), bpb=score,
                          document_bits=details["bits"], document_bytes=lengths), allow_nan=False))


if __name__ == "__main__":
    main()
