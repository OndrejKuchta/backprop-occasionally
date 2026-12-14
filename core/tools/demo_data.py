"""Generate deterministic, local-only inputs for the full trainer."""
from pathlib import Path
import numpy as np


def generate(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    train, evaluation = folder / 'train.npy', folder / 'eval.npz'
    if train.exists() or evaluation.exists():
        raise FileExistsError("Choose an empty directory for demo data")
    rng = np.random.default_rng(42)
    def sample(size):
        return rng.integers(0, 256, size, dtype=np.uint16)
    tokens = sample(65536)
    np.save(train, tokens)
    np.savez(evaluation, train=tokens[:512], toklen=np.ones(256, dtype=np.int64),
             dev_prefix=sample((4, 1)), dev_scored=sample((4, 64)),
             test_prefix=sample((4, 1)), test_scored=sample((4, 64)))
    return str(train), str(evaluation)


if __name__ == '__main__':
    import sys
    print(generate(sys.argv[1]))
