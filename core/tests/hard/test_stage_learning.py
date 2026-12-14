"""Compare the production single-process and TCP trainers on identical batches on the selected device."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

SOL = Path(__file__).resolve().parents[2] / "sol"


class StageLearning(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        tokens = np.random.RandomState(9).randint(64, size=8192).astype("uint16")
        # Optional diagnostic for Metal, whose embedding backward uses unordered
        # adds for repeated IDs. The default fixture still exercises repeats.
        vocab = 64
        if os.environ.get("NCA_STAGE_UNIQUE_IDS") == "1":
            vocab = 512
            tokens = np.random.RandomState(9).permutation(vocab).astype("uint16")
        np.save(self.root / "train.npy", tokens)
        docs = tokens[:512].reshape(4, 128)
        np.savez(self.root / "data.npz", train=tokens, toklen=np.ones(vocab),
                 dev_prefix=docs[:, :4], test_prefix=docs[:, :4],
                 dev_scored=docs[:, 4:], test_scored=docs[:, 4:])
        self.cfg = dict(dim=32, nl=2, B=2, L=8, bx=7, unit=16, device=os.environ.get("NCA_STAGE_TEST_DEVICE", "cpu"),
                        threads=1, seed=100, perm=1, K=2, proxy="tf", bc="top", bc_only=True,
                        clip="group", pdist=0, anc=2, abits=4, adelay=1, mem54=1,
                        rep=4, repk=1, rrr=1, rrsel="rr", rslot="rand", rfd=2,
                        rfdfix=1, evalfr=[], wu=1, lr=0.002, manifest=0,
                        train=str(self.root / "train.npy"), data54=str(self.root / "data.npz"))

    def run_processes(self, commands, expected=0, by_rank=False):
        children = []
        try:
            devices = os.environ.get("NCA_STAGE_TEST_GPUS", "").split(",")
            for rank, cmd in enumerate(commands):
                env = os.environ.copy()
                if devices[0]:
                    stage = int(cmd[1]) if Path(cmd[0]).name == "solnet.py" else 0
                    env["CUDA_VISIBLE_DEVICES"] = devices[(rank if by_rank else stage) % len(devices)]
                log = tempfile.TemporaryFile(mode="w+")
                self.addCleanup(log.close)
                children.append((subprocess.Popen([sys.executable, "-B", *cmd],
                                 cwd=self.root, env=env, stdout=log, stderr=subprocess.STDOUT), log))
            for child, log in children:
                if child.wait(timeout=150 if self.cfg["device"] == "cuda" else 45) != expected:
                    log.seek(0)
                    self.fail(log.read())
        finally:
            for child, _ in children:
                if child.poll() is None:
                    child.kill()
                child.wait()

    def stage_count(self):
        return len(self.cfg["stages"]) if "stages" in self.cfg else self.cfg["K"]

    def network(self, directory, *, inject=False, endpoints_only=False, **extra):
        directory.mkdir(exist_ok=True)
        stages = self.stage_count()
        sockets = [socket.socket() for _ in range(stages)]
        try:
            for sock in sockets:
                sock.bind(("127.0.0.1", 0))
            hosts = [sock.getsockname() for sock in sockets]
        finally:
            for sock in sockets:
                sock.close()
        cfg = dict(self.cfg, hosts=hosts, ckpt=dict(dir=str(directory), every=1, keep=0),
                   ping_s=0.02, xmarks=[7])
        cfg.update(extra)
        commands = [[SOL / "solnet.py", str(p), directory / "net",
                     json.dumps(dict(cfg, lport=hosts[p][1],
                                     train="missing-middle.npy" if endpoints_only and 0 < p < stages-1
                                     else cfg["train"]))] for p in range(stages)]
        if inject:
            # Damage just stage 0 after AdamW on a checkpoint step. The peer
            # must also veto the save even though its own update was healthy.
            wrapper = self.fault_wrapper()
            commands[0][0] = wrapper
            self.run_processes(commands, expected=81)
            return
        self.run_processes(commands)
        return json.loads((directory / f"net_p{stages - 1}.json").read_text())["lf"]

    def fault_wrapper(self):
        wrapper = self.root / "solnet.py"
        wrapper.write_text(f"""
import runpy, sys, torch
sys.path.insert(0, {str(SOL)!r})
original = torch.optim.AdamW.step
def step(opt, *args, **kwargs):
    result = original(opt, *args, **kwargs)
    opt.calls = getattr(opt, 'calls', 0) + 1
    if opt.calls == 4:
        with torch.no_grad():
            for group in opt.param_groups:
                for param in group['params']:
                    param.mul_(100)
    return result
torch.optim.AdamW.step = step
runpy.run_path({str(SOL / 'solnet.py')!r}, run_name='__main__')
""")
        return wrapper

    def compare_trainers(self, abr):
        self.cfg["abr"] = abr
        local = self.root / "local"
        cfg = dict(self.cfg, ck=list(range(1, 7)), ckdir=str(local), steplog=1)
        self.run_processes([[SOL / "sol.py", self.root / "local.json", json.dumps(cfg)]])
        dist = self.root / "net"
        losses = self.network(dist)
        ref = json.loads((self.root / "local.json").read_text())
        np.testing.assert_allclose(losses, [v for _, v in ref["step_losses"]], atol=1e-6, rtol=0)
        for step in range(1, 7):
            ck = torch.load(next(local.glob(f"*_{step}x.pt")), map_location="cpu", weights_only=False)
            for p in range(self.stage_count()):
                stage = self.stage(dist, p, step)
                for k, v in stage["params"].items():
                    if k != "tok_embeddings.weight":  # Sparse mirror; top owns the tied weights.
                        torch.testing.assert_close(v, ck["body"][k], atol=1e-6, rtol=1e-5)
                for g, decoder in stage["dec"].items():
                    for k, v in decoder.items():
                        torch.testing.assert_close(v, ck["decoders"][f"{g}.{k}"], atol=2e-5, rtol=1e-5)
                if stage["rep_done"] == step:  # idle replay may prefetch step + 1
                    for g, items in stage["rb"].items():
                        torch.testing.assert_close(items, ck["replay"][g], atol=1e-6, rtol=1e-5)
        return dist, losses

    @staticmethod
    def stage(directory, p, step):
        return torch.load(directory / f"ck_r0_p{p}_s{step:07d}.pt", map_location="cpu", weights_only=False)

    def test_deadline_forces_checkpoint_and_reports_the_completed_step(self):
        stamp = self.root / "run.deadline"
        stamp.write_text(json.dumps(dict(run="run", deadline=1, grace_s=0)))
        folder = self.root / "deadline"
        ckdir = folder / "checkpoints"
        losses = self.network(folder, pod_deadline=dict(file=str(stamp)),
                              ckpt=dict(dir=str(ckdir), every=0))
        self.assertEqual(len(losses), 1)
        for stage in range(self.stage_count()):
            result = json.loads((folder / f"net_p{stage}.json").read_text())
            self.assertEqual((result["steps"], result["sched_steps"]), (1, 7))
            self.assertEqual(result["marks"], {"1": 1})
            self.assertEqual(self.stage(ckdir, stage, 1)["step"], 1)

    def test_replay_waits_for_current_steering_settings(self):
        folder = self.root / "steered"
        schedule = {"rep_on": [{"at": 0, "v": 1}, {"at": "3x", "v": 0}]}
        self.network(folder, steer=dict(dir=str(self.root / "steer"), initial=schedule, poll=1))
        control = self.root / "no-replay"
        self.cfg["repk"] = 0
        self.network(control)
        # First anchor at 2; replay switches off exactly when it arrives.
        for step in (3, 4, 5, 6):
            expected = self.stage(control, 0, step)
            actual = self.stage(folder, 0, step)
            self.assertEqual(actual["rep_done"], step)
            torch.testing.assert_close(actual["dec"], expected["dec"], rtol=0, atol=0)

    def test_local_replay_uses_steered_count_and_weight(self):
        for arm in ("static", "steered"):
            folder = self.root / arm
            cfg = dict(self.cfg, ck=[6], ckdir=str(folder))
            if arm == "static":
                cfg.update(repk=2, repw=0.25)
            else:
                cfg["steer"] = dict(dir=str(self.root / "control"), initial={
                    "repk": [{"at": 0, "v": 2}], "repw": [{"at": 0, "v": 0.25}]})
            self.run_processes([[SOL / "sol.py", self.root / f"{arm}.json", json.dumps(cfg)]])
        expected = torch.load(next((self.root / "static").glob("*_6x.pt")), map_location="cpu", weights_only=False)
        actual = torch.load(next((self.root / "steered").glob("*_s00000006.pt")), map_location="cpu", weights_only=False)
        for key in ("body", "decoders", "decoder_opt", "replay"):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    def test_jittered_anchor_with_distillation(self):
        local = self.root / "local"
        cfg = dict(self.cfg, abr=1, adj=8, pdist=0.2, ck=[2], ckdir=str(local))
        self.run_processes([[SOL / "sol.py", self.root / "local.json", json.dumps(cfg)]])
        state = torch.load(next(local.glob("*_2x.pt")), map_location="cpu", weights_only=False)
        self.assertEqual(len(state["body_queue"]), 1)
        due = state["anchor_queue"][0][0]
        self.assertGreater(due, 3)
        self.assertEqual(due, state["body_queue"][0][0])

    def test_native_bf16_wires(self):
        sys.path.insert(0, str(SOL))
        try:
            from solnet import pack, unpack
        finally:
            sys.path.pop(0)
        values = torch.randn(4, 8).bfloat16().T
        for wire in ("bf16", "fp32"):
            restored = unpack(pack(values, wire), "cpu")
            torch.testing.assert_close(restored, values.float(), rtol=0, atol=0)

    def test_bfloat16_resume(self):
        if self.cfg['device'] != 'cuda':
            self.skipTest('requires CUDA bf16 autocast')
        self.cfg.update(abr=1, amp=True, qknorm=1, wire='bf16')
        folder = self.root / 'net'
        self.check_resume(folder, self.network(folder))
    def test_wide_body_independent_decoder(self):
        self.cfg.update(dim=128, pdim=64, body_head_dim=64, qknorm=1, plr=1e-4)
        folder, losses = self.compare_trainers(1)
        self.check_resume(folder, losses)

    def test_qk_parity(self):
        self.cfg.update(qknorm=1)
        self.compare_trainers(1)
    def test_cutnorm_parity(self):
        self.cfg.update(cutnorm=2)
        self.compare_trainers(1)

    def test_immediate_uncompressed_anchor_matches_backprop_body(self):
        snapshots = []
        for groups in (1, 2):
            folder = self.root / str(groups)
            cfg = dict(self.cfg, K=groups, adelay=0, anc=1, abr=1, abits=32,
                       clip='global', ck=[1], ckdir=str(folder))
            self.run_processes([[SOL / 'sol.py', self.root / f'arm{groups}.json', json.dumps(cfg)]])
            ck = torch.load(next(folder.glob('*_1x.pt')), map_location='cpu', weights_only=False)
            snapshots.append(ck)
        for key in ('body', 'body_opt'):
            torch.testing.assert_close(snapshots[0][key], snapshots[1][key], atol=1e-6, rtol=1e-5)

    def test_body_changes_on_delayed_anchor_delivery(self):
        off, on = self.root / 'off', self.root / 'on'
        self.network(off, abr=0)
        self.network(on, abr=1)
        for step in (1, 2):
            a, b = self.stage(off, 0, step), self.stage(on, 0, step)
            torch.testing.assert_close(a['params'], b['params'], atol=0, rtol=0)
        self.assertTrue(b['body_queue'])
        a, b = self.stage(off, 0, 3), self.stage(on, 0, 3)
        layer = 'layers.0.attention.wq.weight'
        self.assertFalse(torch.equal(a['params'][layer], b['params'][layer]))

    def test_clip_skips_only_nonfinite_gradients(self):
        sys.path.insert(0, str(SOL))
        try:
            import solcore
        finally:
            sys.path.pop(0)
        device = self.cfg['device']
        params = [torch.nn.Parameter(torch.ones(4, device=device)) for _ in range(4)]
        opt = torch.optim.AdamW(params, lr=0.1)
        for p in params:
            p.grad = torch.ones_like(p)
        opt.step()
        before = [p.detach().clone() for p in params]
        params[0].grad = None
        params[1].grad.fill_(float('inf'))
        params[2].grad.fill_(float('nan'))
        norms, skipped = solcore.clip_body_groups([[p] for p in params], 1, device)
        self.assertEqual(norms.device.type, device)
        self.assertEqual(skipped, [1, 2])
        opt.step()
        for p, original in zip(params[:3], before):
            torch.testing.assert_close(p, original, rtol=0, atol=0)
            self.assertEqual(int(opt.state[p]['step']), 1)
        self.assertFalse(torch.equal(params[3], before[3]))

    def test_guard_measures_cut_and_uncut_body(self):
        for groups in (2, 1):
            cfg = dict(self.cfg, K=groups, guard=1, gd_warm=0,
                       gd_chk=1, gd_ckx=100, gd_rel=100, gd_rms=1000, gd_alog=1000,
                       qknorm=1, cutnorm=1, cutnormK=2, bc='top' if groups > 1 else 'none')
            out = self.root / f'guard-{groups}.json'
            self.run_processes([[SOL / 'sol.py', out, json.dumps(cfg)]])
            result = json.loads(out.read_text())
            self.assertTrue(result['guard']['checks'])
            for check in result['guard']['checks']:
                self.assertEqual(len(check['rms']), 2)
                self.assertEqual(len(check['alog']), 2)
                self.assertTrue(all(np.isfinite(check['alog'])))

    def test_frozen_group(self):
        cfg = dict(self.cfg, kmax=1)
        self.run_processes([[SOL / 'sol.py', self.root / 'frozen.json', json.dumps(cfg)]])
        result = json.loads((self.root / 'frozen.json').read_text())
        self.assertEqual(result['steps'], 7)
        self.assertEqual(result.get('clip_nonfinite_skips', 0), 0)

    def test_retired_gpt2_config_is_rejected_by_all_trainers(self):
        cfg = json.dumps(dict(self.cfg, arch="gpt2"))
        out = self.root / "retired.json"
        for script, args in (("sol.py", []), ("cx59run.py", []), ("solnet.py", ["0"])):
            with self.subTest(script=script):
                run = subprocess.run([sys.executable, "-B", SOL / script, *args, out, cfg],
                                     capture_output=True, text=True, timeout=30)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn("exp/gpt2-body", run.stderr)
                self.assertFalse(out.exists())

    def test_124m_runner_reuses_saved_amp_setting(self):
        if self.cfg['device'] != 'cuda':
            self.skipTest('requires CUDA bf16 autocast')
        weights = []
        for flag in ('amp', 'amp54', 'fp32'):
            cfg = dict(self.cfg, noouter=1, snap=[1.0], cksnap=0)
            if flag != 'fp32':
                cfg[flag] = True
            out = self.root / f'{flag}.json'
            self.run_processes([[SOL / 'cx59run.py', out, json.dumps(cfg)]])
            state = torch.load(self.root / f'{flag}_snap1.00.pt', map_location='cpu',
                               weights_only=False)
            weights.append(state['layers.0.attention.wq.weight'])
        torch.testing.assert_close(weights[0], weights[1], rtol=0, atol=0)
        self.assertFalse(torch.equal(weights[0], weights[2]))

    def test_manifest_matches_effective_rfd_precision(self):
        if self.cfg['device'] != 'cuda':
            self.skipTest('requires CUDA bf16 autocast')
        cfg = dict(self.cfg, manifest=1, manifest_hf=0, amp54=True)
        del cfg['rfdfix']
        out = self.root / 'run.json'
        self.run_processes([[SOL / 'sol.py', out, json.dumps(cfg)]])
        self.assertEqual(json.loads(out.read_text())['cfg']['rfdfix'], 1)
        manifest = json.loads(Path(str(out) + '.manifest.json').read_text())
        self.assertEqual(manifest['config']['rfdfix'], 1)

    def test_baseline(self):
        self.compare_trainers(0)

    def test_legacy_delivery(self):
        self.cfg.update(abr_corr=0, abr_emb=0)
        self.compare_trainers(1)

    def test_stage_local_placement(self):
        self.cfg.update(nl=8, K=4, cuts=[2, 5, 7], qknorm=1, guard=1,
                        e1=1, e1once=1, abr=0, actckpt=1, mb=2)
        full, local = self.root / "full", self.root / "local"
        self.assertEqual(self.network(full, free=0), self.network(local, endpoints_only=True))
        for p, count in enumerate((2, 3, 2, 1)):
            for step in range(1, 7):  # final step publishes weights instead of a restart checkpoint
                a, b = self.stage(full, p, step), self.stage(local, p, step)
                layers = {k.split(".")[1] for k in b["params"] if k.startswith("layers.")}
                self.assertEqual(len(layers), count)
                for key in ("params", "dec", "opt", "popt", "rb", "body_queue", "aq"):
                    torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)

        self.assertEqual(self.network(local, endpoints_only=True, resume_step=4),
                         json.loads((full / "net_p3.json").read_text())["lf"])
        for p in range(4):
            weights = [torch.load(folder / f"net_p{p}_7x.pt", map_location="cpu",
                                  weights_only=True)["params"] for folder in (full, local)]
            torch.testing.assert_close(*weights, rtol=0, atol=0)

    def test_multiple_cuts(self):
        self.cfg.update(nl=4, K=3, stages=[1, 2], allow_intra_gpu_decoders=True)
        self.compare_trainers(1)

    def test_microbatch_resume(self):
        self.cfg.update(nl=3, K=3, abr=1, mb=2)
        dist = self.root / "net"
        self.check_resume(dist, self.network(dist))

    def test_delayed_abr_preserves_pre_anchor_mirror(self):
        self.cfg.update(anc=5, elag=1, wire_rows="q8d", ft=dict(peer_timeout=20))
        off, on = self.root / "off", self.root / "on"
        a = self.network(off, abr=0)
        b = self.network(on, abr=1)
        self.assertEqual(a[:6], b[:6])
        for stage in (0, 1):
            ref = self.stage(off, stage, 3)["rows"]["Cm"]
            observed = self.stage(on, stage, 3)["rows"]["Cm"]
            torch.testing.assert_close(ref, observed, atol=0, rtol=0)

    def test_stage_feedback_wire(self):
        sys.path.insert(0, str(SOL))
        try:
            import solnet
            import solcore
        finally:
            sys.path.pop(0)
        x = torch.randn(2, 8, 384, generator=torch.Generator().manual_seed(7)) * 1e-6
        x[0, 0].zero_()
        packet = solnet.pack_stage_feedback(x, torch.Generator().manual_seed(5))
        self.assertEqual(packet[2].nbytes, x.numel() // 2)
        self.assertEqual(packet[1].nbytes, 4 * x.size(0) * x.size(1))
        expected = solcore.quant(x, 4, torch.Generator().manual_seed(5))
        torch.testing.assert_close(solnet.unpack(packet, 'cpu'), expected, atol=0, rtol=0)
        cfg = dict(solcore.DEF, **self.cfg)
        cfg.update(stage_predict_after=2, abr=1, adelay=0, wperp=0)
        for key, value in [('sync', 0), ('anc', 0), ('wperp', 1), ('adelay', 1),
                           ('stage_predict_after', -1), ('stage_predict_after', 1)]:
            with self.assertRaises(ValueError):
                solcore.stage_switch(dict(cfg, **{key: value}), 2, 2)
        with self.assertRaises(ValueError):
            solcore.check_body_resume(cfg, dict(cfg, stage_predict_after=0))

    def test_stage_history_prefix(self):
        self.cfg.update(adelay=0, syncrb=1, wperp=0, stage_predict_after=210,
                        bx=216, pdim=32, anc=10, qknorm=1, abr=1)
        local = self.root / 'local'
        cfg = dict(self.cfg, ck=[205, 212, 215], ckdir=str(local), steplog=1)
        out = self.root / 'run.json'
        self.run_processes([[SOL / 'sol.py', out, json.dumps(cfg)]])
        dist = self.root / 'net'
        losses = self.network(dist, ckpt=dict(dir=str(dist), every=50, keep=1))
        ref = json.loads(out.read_text())['step_losses']
        np.testing.assert_allclose(losses, [v for _, v in ref], atol=1e-6, rtol=0)
        ck = next(local.glob('*_212x.pt'))
        resume = dict(cfg, resume=str(ck), ckdir=str(self.root / 'after'))
        self.run_processes([[SOL / 'sol.py', self.root / 'resume.json', json.dumps(resume)]])
        def last(d):
            return torch.load(next(d.glob('*_215x.pt')), map_location='cpu', weights_only=False)
        full, restarted = last(local), last(self.root / 'after')
        for k in ('body', 'stage_predictor', 'body_opt'):
            torch.testing.assert_close(full[k], restarted[k], atol=0, rtol=0)

    def test_stage_predictor(self):
        self.cfg.update(adelay=0, syncrb=1, wperp=0, stage_predict_after=2,
                        nl=4, K=3, pdim=32)
        dist, losses = self.compare_trainers(1)
        for step in range(1, 7):
            state = self.stage(dist, 2, step)['stage_predictor']
            self.assertEqual(state['updates'], max(0, step-1))
            self.assertEqual(len(state['samples']), step//2)
            self.assertNotIn('stage_predictor', self.stage(dist, 0, step))
            local = torch.load(next((self.root / 'local').glob(f'*_{step}x.pt')),
                               map_location='cpu', weights_only=False)
            torch.testing.assert_close(state, local['stage_predictor'], atol=1e-6, rtol=1e-5)
        control = self.root / 'control'
        baseline = self.network(control, stage_predict_after=0)
        self.assertEqual(losses[:3], baseline[:3])
        self.assertNotEqual(losses, baseline)
        for rank in range(3):
            run, ref = [json.loads((folder / f'net_p{rank}.json').read_text())
                        for folder in (dist, control)]
            for kind in ('DTOP', 'BWISH'):
                key = f'{kind}>{rank-1}'
                self.assertEqual(run['sent_n'].get(key), ref['sent_n'].get(key))
            if rank == 2:
                self.assertEqual(run['sent_n']['DTOP>1'], 7)
                self.assertLess(run['sent_bytes']['DTOP>1'], ref['sent_bytes']['DTOP>1'])
        self.assertEqual(self.network(dist, resume_step=3), losses)

    def test_predictor_microbatch_resume(self):
        self.cfg.update(adelay=0, syncrb=1, wperp=0, stage_predict_after=2,
                        nl=4, K=3, pdim=32, mb=2, top_lookahead=1, twmb=2)
        dist = self.root / "net"
        losses = self.network(dist)
        state = self.stage(dist, 2, 6)['stage_predictor']
        self.assertEqual(self.network(dist, resume_step=3), losses)
        torch.testing.assert_close(state, self.stage(dist, 2, 6)['stage_predictor'], atol=0, rtol=0)

    def test_immediate_network(self):
        self.cfg.update(adelay=0, syncrb=1, qknorm=1, wperp=1, dlog=0)
        dist, _ = self.compare_trainers("auto")
        ck = self.stage(dist, 0, 2)
        self.assertTrue(ck["rb"][0])
        self.assertFalse(ck["body_queue"])

    def test_projected_delayed(self):
        self.cfg.update(qknorm=1, wperp=1)
        self.compare_trainers(1)

    def test_guard_veto_and_recovery(self):
        self.cfg.update(qknorm=1, guard=1, gd_warm=10, abr=1, manifest=1,
                        ft=dict(peer_timeout=20), run_id="guard-test")
        dist = self.root / "fault"
        self.network(dist, inject=True)
        self.assertFalse(list(dist.glob("*_s0000004.pt")))
        for p in range(2):
            self.assertTrue(list(dist.glob(f"*_p{p}_s0000003.pt.sha256")))
        # The supervisor resumes all peers with the same damping window.
        for directory in (self.root / "reference", dist):
            if directory != dist:
                self.network(directory)
            losses = self.network(directory, resume_step=3, lr_damp=[0.5, 203])
            if directory != dist:
                reference = losses
            else:
                self.assertEqual(reference, losses)
        for p in range(2):
            actual = self.stage(dist, p, 6)
            expected = self.stage(self.root / "reference", p, 6)
            for key in ("params", "opt", "dec", "popt", "body_queue", "guard_state"):
                torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)

    def test_unsupported_network_options(self):
        for key, value in (("wperp", 2), ("e1", 1), ("anc_lrm", 2), ("adelay", 3),
                           ("e0diag", 1), ("unknown_setting", 1)):
            with self.subTest(option=key):
                cfg = dict(self.cfg, hosts=[["127.0.0.1", 0]] * 2, **{key: value})
                result = subprocess.run([sys.executable, "-B", SOL / "solnet.py", "0",
                                         self.root / "invalid", json.dumps(cfg)],
                                        text=True, capture_output=True, timeout=30)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(key, result.stderr)

    def test_network_guard_resume(self):
        self.cfg.update(qknorm=1, abr=1)
        reference = self.network(self.root / "reference")
        self.cfg.update(guard=1, gd_warm=10)
        dist = self.root / "guard"
        losses = self.network(dist)
        self.assertEqual(reference, losses)
        self.check_resume(dist, losses)

    def test_da1_resume(self):
        self.cfg.update(e1=1, e1once=1, qknorm=1)
        dist, losses = self.compare_trainers(0)
        self.assertIsNone(self.stage(dist, 0, 2)["body_queue"][0][3])
        self.check_resume(dist, losses)

    def test_abr_owns_correction(self):
        self.cfg.update(e1=1, e1once=1, qknorm=1)
        dist, losses = self.compare_trainers(1)
        self.assertEqual(losses, self.network(self.root / "abr_only", e1=0))

    def test_raw_delayed(self):
        self.cfg.update(af_raw=1, nl=4, K=4, qknorm=1, e1=1, e1once=1)
        self.test_delayed_resume()
        for p in range(4):
            ck = self.stage(self.root / "net", p, 2)
            for key in ("dec", "dec_grad", "rb", "aq", "popt"):
                self.assertFalse(ck[key])
            if p < 3:
                self.assertEqual(ck["body_queue"][0][0], 2 + 3 - p)

    def test_raw_3b_layout(self):
        # Preserve depth, cut positions and head width. Reduce width and sequence length.
        self.cfg.update(af_raw=1, K=4, nl=52, dim=128, body_head_dim=64, cuts=[12, 26, 40],
                        bx=15, anc=10, qknorm=1, mb=2, actckpt=1, twmb=2, bwmb=2,
                        ancpu=1, wire="q8", wire_act="q8h", wire_rows="q8d", wire_embg="q8",
                        elag=1, dtop="relay", ft=dict(peer_timeout=45), guard=1, gd_warm=30)
        dist = self.root / "net"
        losses = self.network(dist, endpoints_only=True, xmarks=[15])
        self.assertEqual(len(losses), 15)
        self.assertTrue(np.isfinite(losses).all())
        for p in range(3):
            due = 13 - p
            for s in range(10, 15):
                queue = self.stage(dist, p, s)["body_queue"]
                self.assertEqual([row[0] for row in queue], [due] if s < due else [])
        self.assertEqual(losses, self.network(dist, endpoints_only=True, xmarks=[15], resume_step=10))

    def test_raw_quantized_resume(self):
        self.cfg.update(af_raw=1, K=4, nl=8, dim=128, body_head_dim=64,
                        qknorm=1, mb=2, actckpt=1, twmb=2, bwmb=2, ancpu=1,
                        wire="q8", wire_act="q8h", wire_rows="q8d", wire_embg="q8",
                        elag=1, dtop="relay", ft=dict(peer_timeout=30))
        dist = self.root / "net"
        self.check_resume(dist, self.network(dist))

    def test_raw_immediate(self):
        self.cfg.update(af_raw=1, adelay=0, qknorm=1)
        dist, losses = self.compare_trainers(1)
        self.assertFalse(self.stage(dist, 0, 2)["body_queue"])
        cfg = dict(self.cfg, af_raw=0, abr=0, proxy="none", binj=2,
                   anc=0, rep=0, rrr=0, steplog=1)
        out = self.root / "legacy.json"
        self.run_processes([[SOL / "sol.py", out, json.dumps(cfg)]])
        legacy = json.loads(out.read_text())
        np.testing.assert_allclose(losses, [v for _, v in legacy["step_losses"]], atol=1e-6, rtol=0)

    def test_delayed_resume(self):
        dist, losses = self.compare_trainers(1)
        self.check_resume(dist, losses)

        local = self.root / "local"
        resumed = self.root / "local-resumed"
        cfg = dict(self.cfg, resume=str(next(local.glob("*_2x.pt"))), ck=[6],
                   ckdir=str(resumed), steplog=1)
        self.run_processes([[SOL / "sol.py", self.root / "continued.json", json.dumps(cfg)]])
        actual = torch.load(next(resumed.glob("*_6x.pt")), map_location="cpu", weights_only=False)
        expected = torch.load(next(local.glob("*_6x.pt")), map_location="cpu", weights_only=False)
        for key in ("body", "body_opt", "decoders", "decoder_opt", "replay", "body_queue"):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    def check_resume(self, dist, losses):
        resume = self.root / "resume"
        resume.mkdir()
        for f in dist.glob("*_s0000002.pt*"):
            shutil.copy(f, resume / f.name)
        self.assertTrue(self.stage(dist, 0, 2)["body_queue"])
        self.assertEqual(self.network(resume, resume_step=2), losses)
        for step in range(3, 7):
            for p in range(self.stage_count()):
                actual, expected = self.stage(resume, p, step), self.stage(dist, p, step)
                for k in ("params", "dec", "opt", "popt", "rb", "body_queue"):
                    torch.testing.assert_close(actual[k], expected[k], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
