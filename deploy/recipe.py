"""Full AF runs. Build training slices locally from the pinned public FineWeb stream."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'core/tools'))
from mkcfg import resolve

REV = '889765ea1f903759787add96995d81171b632d0c'
DATA = 'kjj0/fineweb10B-gpt2'
SHARD = 100_000_000
STEPS = {'124m': 59400, '3b': 46400}


def bounds(model, replica):
    n = STEPS[model] * (16 if model == '124m' else 8) * 1024
    start = replica * (1_000_000_000 if model == '124m' else n)
    return start, start + n + 1


def config(model, rank, ips, run, resume=0):
    if len(ips) != 32 or len(set(ips)) != 32 or not 0 <= rank < 32:
        raise ValueError('Expected eight replicas with four distinct hosts each')
    r, p = divmod(rank, 4)
    big = model == '3b'
    c = resolve('net', ['layout_' + model])
    c.update(unit=380108800 if big else 77875968, bx=1 if big else 12.497,
             lr=.0003 if big else .001, plr=.0001, device='cuda', guard=1,
             rfdtok=1, log_every=10, evalfr=[], ext_ckpt=[STEPS[model]],
             run_dir='output', run_id=run, train='train.npy', data54='eval.npz',
             auth_file='peer.key', resume_step=resume, lport=29500,
             hosts=[[ip, 29500] for ip in ips[4*r:4*r+4]],
             projection_after=25600 if big else 44700,
             projection_stages=[0, 1, 2] if big else [2])
    if big:
        c.update(abr=0, actckpt=1, ancpu=1, rbcpu=1, twmb=4, bwmb=4,
                 threads=2, outer_timeout=600, dcos=1, dcos_every=20)
    c['diloco'].update(R=8, rid=r, elastic=0, pipeline=0, compression='none',
                       overlap=0, oport=29501, ohosts=[[ip, 29501] for ip in ips[p::4]])
    c['ft'].update(hb='output/hb.json')
    c['ckpt'].update(dir='output/checkpoints', every=400 if big else 50, keep=2)
    if int(c['bx'] * c['unit']) // (c['B'] * c['L']) != STEPS[model]:
        raise ValueError('Schedule mismatch')
    return c


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def prepare(model, directory):
    import numpy as np
    directory.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f'https://huggingface.co/api/datasets/{DATA}/tree/{REV}?limit=1000', timeout=60) as f:
        hashes = {x['path']: x['lfs']['oid'] for x in json.load(f) if 'lfs' in x}
    for r in range(8):
        start, end = bounds(model, r)
        target = directory / f'r{r}.npy'
        tmp = target.with_suffix('.partial')
        dest = np.lib.format.open_memmap(tmp, 'w+', dtype='<u2', shape=(end-start,))
        for i in range(start//SHARD, (end-1)//SHARD + 1):
            name = f'fineweb_train_{i+1:06d}.bin'
            src = directory / name
            expected = hashes[name]
            if not src.exists() or sha(src) != expected:
                with urllib.request.urlopen(f'https://huggingface.co/datasets/{DATA}/resolve/{REV}/{name}', timeout=120) as f, src.open('wb') as out:
                    shutil.copyfileobj(f, out)
                if sha(src) != expected:
                    raise ValueError(f'Bad checksum for {name}')
            if np.fromfile(src, '<i4', 3).tolist() != [20240520, 1, SHARD]:
                raise ValueError(f'Bad header for {name}')
            a, b = max(start, i*SHARD), min(end, (i+1)*SHARD)
            dest[a-start:b-start] = np.memmap(src, '<u2', 'r', offset=1024)[a-i*SHARD:b-i*SHARD]
        del dest
        tmp.replace(target)
        print(target, sha(target), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=STEPS)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    prepare(args.model, args.directory / args.model)
