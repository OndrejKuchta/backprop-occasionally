"""Rebuild the reference NPZ from the FineWeb GPT-2 validation shard."""
import argparse
import io
import hashlib
import numpy as np
from eval_bpb import FIXTURE, SHA256


def build(path):
    import tiktoken
    header = np.fromfile(path, dtype="<i4", count=256)
    if len(header) != 256 or tuple(header[:2]) != (20240520, 1):
        raise ValueError("Expected the llm.c GPT-2 FineWeb validation file")
    a = np.memmap(path, mode="r", dtype="<u2", offset=1024)
    if len(a) != header[2]:
        raise ValueError("Incomplete shard")
    enc = tiktoken.get_encoding("gpt2")
    sizes = np.array([len(enc.decode_single_token_bytes(i)) for i in range(enc.n_vocab)], dtype=np.int64)
    cuts = np.flatnonzero(a == 50256)[:601]
    docs = [np.array(a[left+1:right], dtype=np.int64)[:1024] for left, right in zip(cuts, cuts[1:])]
    docs = [d for d in docs if len(d) >= 16][:500]
    if len(docs) != 500:
        raise ValueError("Too few documents")
    def objects(items):
        result = np.empty(len(items), dtype=object)
        for i, item in enumerate(items):
            result[i] = item
        return result
    buf = io.BytesIO()
    np.savez(buf, train=a[:100000].astype(np.int64), toklen=sizes, tokstr=np.array(['']),
             dev_prefix=objects([np.array([50256])] * 250), dev_scored=objects(docs[:250]),
             test_prefix=objects([np.array([50256])] * 250), test_scored=objects(docs[250:]))
    if hashlib.sha256(buf.getvalue()).hexdigest() != SHA256:
        raise ValueError("Fixture differs from the paper. Check the shard, Python and NumPy versions.")
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_bytes(buf.getvalue())
    print("Verified", SHA256)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation_shard")
    build(parser.parse_args().validation_shard)
