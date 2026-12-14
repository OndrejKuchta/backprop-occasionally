"""Private AF workers on RunPod. Only create and destroy change pod inventory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import urllib.error
import urllib.request

from recipe import ROOT, STEPS, bounds, config, sha

TRAINER = ('bguard cx16 cx59run diloco diloco_core manifest model sol solckpt '
           'solcore solnet steerlib').split()

IMAGE = 'runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404'
FIXTURE = ROOT / 'core/tests/fixtures/tok_fwgpt2.npz'


def api(method, suffix='', body=None):
    req = urllib.request.Request('https://api.runpod.io/v2/pods' + suffix,
        data=json.dumps(body).encode() if body else None, method=method,
        headers={'Authorization': 'Bearer ' + os.environ['RUNPOD_API_KEY'],
                 'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=60) as response:
        return json.load(response) if method != 'DELETE' else None


def request(name, site, stop):
    return dict(name=name, cloud='SECURE', dataCenterIds=[site],
                image=IMAGE, disk=180, startSsh=True, startJupyter=False,
                globalNetworking=True, ports=['22/tcp'], stopAt=stop,
                gpu=dict(id='NVIDIA GeForce RTX 4090', count=1,
                         minCudaVersion='12.8', minRamPerGpu=48))


def inventory(state):
    return sorted(state.glob('pod-??.json'))


def lookup(record):
    saved = json.loads(record.read_text())
    if not re.fullmatch('[a-zA-Z0-9-]+', saved['id']):
        raise ValueError('Invalid pod ID')
    pod = api('GET', '/' + saved['id'])
    if (pod['id'], pod['name']) != (saved['id'], saved['name']):
        raise ValueError('Pod ownership mismatch')
    return pod


def connection(state, pod, copy=False):
    direct = pod['ssh']['direct']
    host = ipaddress.IPv4Address(direct['host'])
    if direct['username'] != 'root':
        raise ValueError('Expected the image root user')
    cmd = ['scp' if copy else 'ssh', '-P' if copy else '-p', str(int(direct['port'])),
           '-oBatchMode=yes', '-oConnectTimeout=20', '-oForwardAgent=no',
           '-oStrictHostKeyChecking=accept-new', '-oUserKnownHostsFile=' + str(state/'known_hosts')]
    return cmd, 'root@' + str(host)


def ssh(state, pod, command):
    cmd, host = connection(state, pod)
    subprocess.run(cmd + [host, command], check=True, stdin=subprocess.DEVNULL)


def parallel(fn, workers=32):
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(fn, range(32)))


def execute(args):
    state = args.state.expanduser().resolve()
    if state.is_relative_to(ROOT):
        raise ValueError('Keep state outside the repository')
    if args.action == 'plan':
        print(json.dumps(config(args.model, 0, [f'worker-{i}' for i in range(32)], 'preview'), indent=2))
        return
    if args.action in ('create', 'launch', 'destroy') and not args.apply:
        raise ValueError('Explicit --apply required')
    if args.action == 'create':
        if not args.site or not 1 <= args.hours <= 72:
            raise ValueError('Set --site and --hours (1–72)')
        import numpy as np
        if sha(FIXTURE) != 'a46d8875b8b141321c1e064a451d6d9fca7326396401fbdcc73a06a4ec55da8e':
            raise ValueError('Rebuild evaluation fixture')
        for r in range(8):
            a, b = bounds(args.model, r)
            arr = np.load(state/args.model/f'r{r}.npy', mmap_mode='r')
            if arr.shape != (b-a,) or arr.dtype != '<u2':
                raise ValueError('Wrong training slice')
        run = 'af-' + secrets.token_hex(5)
        stop = (datetime.now(timezone.utc) + timedelta(hours=args.hours)).isoformat()
        state.mkdir(mode=0o700, parents=True, exist_ok=True)
        if state.stat().st_mode & 0o077:
            raise ValueError('Run chmod 700 on the state directory')
        with (state/'run.json').open('x') as out:
            json.dump(dict(run=run, model=args.model), out)
        (state/'peer.key').write_text(secrets.token_hex(32))
        print('Creating 32 paid workers under', run, 'until', stop, flush=True)
        for i in range(32):
            name = f'{run}-{i:02d}'
            pod = api('POST', body=request(name, args.site, stop))
            (state/f'pod-{i:02d}.json').write_text(json.dumps(dict(id=pod['id'], name=name)))
            print(name, pod.get('cost'), 'USD/hour', flush=True)
        return
    meta = json.loads((state/'run.json').read_text())
    model, run = meta['model'], meta['run']
    records = inventory(state)
    if args.action == 'destroy':
        for record in records:
            try:
                pod = lookup(record)
                api('DELETE', '/' + pod['id'])
            except urllib.error.HTTPError as error:
                if error.code != 404:
                    raise
            record.unlink()
        return
    pods = [lookup(f) for f in records]
    if args.action == 'status':
        for pod in pods:
            print(pod['name'], pod['status'], pod.get('dataCenterId'), pod.get('cost'))
        return
    if len(pods) != 32:
        raise ValueError('Incomplete fleet')
    if args.action == 'fetch':
        def download(i):
            dest = state/'results'/f'{i:02d}'
            dest.mkdir(parents=True, exist_ok=True)
            cmd, host = connection(state, pods[i], True)
            subprocess.run(cmd + ['-r', host + ':/root/af/output', str(dest)], check=True)
        parallel(download, 4)
        return
    if args.action == 'progress':
        parallel(lambda i: ssh(state, pods[i], f'echo rank-{i}; cd /root/af/output && tail -1 train.log && if test -f exit; then cat exit; fi'))
        return
    ips = [str(ipaddress.IPv4Address(p['globalNetworking']['ip'])) for p in pods]
    if not all(ipaddress.ip_address(ip).is_private and not ipaddress.ip_address(ip).is_loopback for ip in ips):
        raise ValueError('Private worker addresses required')
    if args.resume < 0 or args.resume >= STEPS[model]:
        raise ValueError('Invalid resume step')

    def upload(i):
        r, p = divmod(i, 4)
        cfg = config(model, i, ips, run, args.resume)
        local = state/f'worker-{i}'
        local.mkdir(exist_ok=True)
        (local/'config.json').write_text(json.dumps(cfg))
        files = [local/'config.json', state/'peer.key', *(ROOT/'core/sol'/f'{name}.py' for name in TRAINER)]
        check = f'test -s output/checkpoints/ck_r{r}_p{p}_s{args.resume:07d}.pt.sha256' if args.resume else 'test ! -e output/train.log'
        ssh(state, pods[i], 'set -e; mkdir -p /root/af/output; cd /root/af; '
            'if test -f pid && kill -0 "$(cat pid)" 2>/dev/null; then exit 1; fi; ' + check)
        cmd, host = connection(state, pods[i], True)
        subprocess.run(cmd + list(map(str, files)) + [host + ':/root/af/'], check=True)
        for path, name in [(FIXTURE, 'eval.npz')] + ([(state/model/f'r{r}.npy', 'train.npy')] if p in (0,3) else []):
            subprocess.run(cmd + [str(path), host + ':/root/af/' + name], check=True)
        ssh(state, pods[i], 'cd /root/af && chmod 600 peer.key && '
            'python3 -c "import torch, solnet; assert torch.cuda.is_available()"')
    parallel(upload, 6)

    def start(i):
        ssh(state, pods[i], f"""cd /root/af || exit 1
umask 077
rm -f output/exit
export AF_BIND_ADDRESS={ips[i]}
nohup sh -c 'python3 -u solnet.py {i%4} output/model @config.json; echo $? >output/exit' >>output/train.log 2>&1 </dev/null &
echo $! >pid""")
    parallel(start)


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan','create','status','launch','progress','fetch','destroy'])
    parser.add_argument('state', type=Path)
    parser.add_argument('--model', choices=STEPS, default='124m')
    parser.add_argument('--site')
    parser.add_argument('--hours', type=int, default=0)
    parser.add_argument('--resume', type=int, default=0)
    parser.add_argument('--apply', action='store_true')
    execute(parser.parse_args())
