"""Run a tiny model in one process or split it across two local processes."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from demo_data import generate

SOL = Path(__file__).resolve().parents[1] / "sol"


def endpoints():
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.socket()) for _ in range(2)]
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        return [sock.getsockname() for sock in sockets]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new directory for inputs, logs and results")
    parser.add_argument("--single", action="store_true", help="use the single-process trainer")
    parser.add_argument("--gpus", action="store_true", help="use CUDA devices 0 and 1 for the two stages")
    args = parser.parse_args()
    if args.gpus:
        import torch
        if args.single or torch.cuda.device_count() < 2:
            parser.error("--gpus needs two visible CUDA devices and two stages")
    root = args.out.resolve()
    root.mkdir(parents=True)
    train, data = generate(root)
    cfg = dict(dim=64, nl=4, K=2, B=4, L=64, bx=1, unit=12800, device="cpu",
               seed=100, train=train, data54=data, lr=.001, bc="top", bc_only=True,
               clip="group", proxy="tf", pdim=64, pdist=0, anc=10, abits=4,
               adelay=1, plr=.001, mem54=1, rep=16, repk=1, rfd=2, rfdfix=1,
               rrr=3, rrsel="rr", rslot="rand", evalfr=[], run_dir=str(root),
               run_id="demo", threads=1, perm=1)
    if not args.single:
        cfg.update(hosts=endpoints(), log_every=10, ping_s=.5)
    jobs = []
    with ExitStack() as stack:
        try:
            for rank in range(1 if args.single else 2):
                stage = cfg.copy()
                if not args.single:
                    stage.update(lport=cfg["hosts"][rank][1])
                env = dict(os.environ, AF_BIND_ADDRESS="127.0.0.1")
                if args.gpus:
                    stage.update(device="cuda")
                    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")[rank]
                path = root / f"stage{rank}.json"
                path.write_text(json.dumps(stage, indent=2) + "\n")
                cmd = ([SOL / "sol.py", root / "result.json"] if args.single else
                       [SOL / "solnet.py", str(rank), root / "result"])
                log = stack.enter_context((root / f"stage{rank}.log").open("w"))
                jobs.append(subprocess.Popen([sys.executable, *cmd, "@"+str(path)],
                            env=env,
                            stdout=log, stderr=subprocess.STDOUT))
            deadline = time.monotonic() + 180
            while any(p.poll() is None for p in jobs):
                if any(p.returncode for p in jobs) or time.monotonic() > deadline:
                    raise SystemExit(f"Run failed or timed out. Check {root}/stage*.log")
                time.sleep(.1)
            if any(p.returncode for p in jobs):
                raise SystemExit(f"Run failed. Check {root}/stage*.log")
        finally:
            for p in jobs:
                if p.poll() is None:
                    p.kill()
                p.wait()
    ids = {json.loads(p.read_text())["config_id"] for p in root.glob("manifest*.json")}
    if not args.gpus and len(ids) != 1:
        raise SystemExit("Check the stage manifests for different configurations.")
    print(f"Finished 50 steps in {len(jobs)} process(es). Results in {root}")


if __name__ == "__main__":
    main()
