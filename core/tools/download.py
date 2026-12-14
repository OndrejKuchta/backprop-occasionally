"""Download one set of evaluation weights from a pinned Hugging Face revision."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen


def verify(path, item):
    if path.stat().st_size != item["bytes"]:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == item["sha256"]


def main():
    root = Path(__file__).resolve().parents[2]
    models = json.loads((root / "experiments/weights.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=models)
    parser.add_argument("--out", type=Path, default=root / "checkpoints")
    args = parser.parse_args()
    folder = args.out / args.model
    folder.mkdir(parents=True, exist_ok=True)
    for item in models[args.model]:
        dest = folder / Path(item["url"]).name
        if not dest.exists():
            print(f"Downloading {dest.name} ({item['bytes']/1e6:.0f} MB)", flush=True)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                part = Path(tmp) / "download"
                with urlopen(item["url"], timeout=120) as response, part.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
                if not verify(part, item):
                    raise ValueError(f"Download failed verification for {dest}")
                part.rename(dest)
        elif not verify(dest, item):
            raise ValueError(f"Existing file failed verification. Move it aside first: {dest}")
        print(f"Verified {dest}")


if __name__ == "__main__":
    main()
