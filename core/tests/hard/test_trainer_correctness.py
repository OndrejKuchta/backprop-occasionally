"""Small CPU regressions for shared trainer control flow. Run directly with Python."""
import contextlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sol"))
import diloco
import solcore


class TrainerCorrectness(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        stream = np.random.RandomState(3).randint(0, 64, 4096)
        data = dict(V=64, toklen=np.ones(64, dtype=int), train=stream,
                    dev_prefix=[stream[:8]], dev_scored=[stream[8:48]])
        np.save(self.root / "train.npy", stream)
        self.cfg = dict(device=os.environ.get("NCA_STAGE_TEST_DEVICE", "cpu"), dim=32, nl=2, L=8, B=2, unit=128, bx=1,
                        train=str(self.root / "train.npy"), evalfr=[0.5])
        contexts = contextlib.ExitStack()
        self.addCleanup(contexts.close)
        contexts.enter_context(patch.object(solcore.cx16, "load_tok", return_value=data))
        contexts.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def test_abr_delivery_defaults_and_overrides(self):
        base = dict(self.cfg, K=2, bc='top', bc_only=True, proxy='tf', anc=2,
                    pdim=32, pdist=0, adelay=1)
        for train, extra in ((solcore.train, {}), (diloco.train, dict(noouter=1, cksnap=0))):
            def run(**options):
                return train(dict(base, **extra, **options))

            default = run(abr=1)
            corrected = run(abr=1, abr_corr=1, abr_emb=1)
            self.assertEqual(default['final_bpc'], corrected['final_bpc'])
            for corr, emb in ((0, 1), (1, 0), (0, 0)):
                overrides = {key: 0 for key, value in [('abr_corr', corr), ('abr_emb', emb)] if value == 0}
                arm = run(abr=1, **overrides)
                self.assertEqual((arm['cfg']['abr_corr'], arm['cfg']['abr_emb']), (corr, emb))
                self.assertNotEqual(arm['final_bpc'], corrected['final_bpc'])
            immediate = train(dict(base, **extra, abr=1, adelay=0))
            immediate_legacy = train(dict(base, **extra, abr=1, adelay=0, abr_corr=0, abr_emb=0))
            self.assertEqual(immediate['final_bpc'], immediate_legacy['final_bpc'])
            disabled = run()
            self.assertEqual(disabled['cfg']['abr'], 0)
            self.assertEqual(disabled['final_bpc'], run(abr=0, abr_corr=0, abr_emb=0)['final_bpc'])

    def test_auto_abr_uses_only_immediate_anchors(self):
        recipe = json.loads((Path(solcore.__file__).resolve().parents[1]
                             / "configs/defaults_single.json").read_text())
        self.assertEqual(recipe["abr"], "auto")
        self.assertEqual(solcore.resolve_local_config(recipe)["abr"], 0)
        self.assertEqual(solcore.resolve_local_config(dict(recipe, adelay=0))["abr"], 1)
        for override in (dict(anc=0), dict(K=1), dict(bc='none'), dict(proxy='none')):
            cfg = dict(recipe, adelay=0, **override)
            self.assertEqual(solcore.resolve_local_config(cfg)["abr"], 0)
        base = dict(self.cfg, K=2, bc='top', bc_only=True, proxy='tf', anc=2,
                    pdim=32, pdist=0, adelay=0, e1=1, e1once=1)
        for train, extra in ((solcore.train, {}), (diloco.train, dict(noouter=1, cksnap=0))):
            cfg = dict(base, **extra)
            auto = train(cfg)
            self.assertEqual(auto['cfg']['abr'], 1)
            self.assertEqual(auto['final_bpc'], train(dict(cfg, abr=1))['final_bpc'])
            self.assertNotEqual(auto['final_bpc'], train(dict(cfg, abr=0))['final_bpc'])

    def test_schedule_and_sampler_match_single_process(self):
        for overrides in ({}, dict(perm=1, wu=3, lrfloor=0.25, clipv=0.05)):
            with self.subTest(overrides=overrides):
                cfg = dict(self.cfg, **overrides)
                single = solcore.train(cfg)
                replica = diloco.train(dict(cfg, noouter=1, R=1, cksnap=0))
                self.assertEqual([x['bpc'] for x in single['curve']],
                                 [x['bpc'] for x in replica['curve']])
        with self.assertRaisesRegex(ValueError, "unique windows"):
            diloco.train(dict(self.cfg, perm=1, bx=100, R=2, off59=0))

    def test_stopped_runs_report_actual_budget(self):
        single = solcore.train(dict(self.cfg, resume_stop=4))
        replica = diloco.train(dict(self.cfg, noouter=1, stop_at=4, cksnap=0))
        for result in (single, replica):
            self.assertEqual((result['steps'], result['tokens']), (4, 64))
            self.assertEqual((result['planned_steps'], result['planned_tokens']), (8, 128))
        self.assertEqual(replica['outer_syncs'], len(replica['sync_log']))
        multi = diloco.train(dict(self.cfg, R=2, H=2, off59=0, stop_at=2, cksnap=0))
        self.assertEqual((multi['replica_steps'], multi['tokens']), ([2, 2], 64))

    def test_permutation_resume_matches_uninterrupted_run(self):
        cfg = dict(self.cfg, perm=1, wu=3, lrfloor=0.1, R=2, H=2, off59=0,
                   ckdir=str(self.root), ckx=[0.5])
        expected = diloco.train(cfg, str(self.root / "full.json"))
        resumed = diloco.train(dict(cfg, resume=str(self.root / "full_0.5x.pt")))
        self.assertEqual(expected['final_bpc'], resumed['final_bpc'])
        self.assertEqual((resumed['tokens'], resumed['outer_syncs']), (128, 2))

    def test_partial_replica_round(self):
        original = solcore.Local.step_loss
        def fail_second_replica(loc, x, y):
            total, loss, info = original(loc, x, y)
            if loc.c['seed'] != solcore.DEF['seed']:
                loss = float('nan')
            return total, loss, info

        cfg = dict(self.cfg, K=2, bc='top', R=2, H=2, off59=0, cksnap=0)
        with patch.object(solcore.Local, 'step_loss', fail_second_replica):
            result = diloco.train(cfg)
        self.assertEqual(result['replica_steps'], [2, 1])
        self.assertEqual((result['steps'], result['tokens'], result['outer_syncs']), (3, 48, 0))

    def test_steering_uses_evaluation_marks(self):
        for checkpoints in ([], [0.25]):
            with self.subTest(checkpoints=checkpoints):
                directory = self.root / str(len(checkpoints))
                cfg = dict(self.cfg, steer=dict(dir=str(directory)), ckx=checkpoints)
                result = solcore.train(cfg, str(directory / 'run.json'))
                entries = [json.loads(line) for line in (directory / 'evals.jsonl').read_text().splitlines()]
                self.assertEqual([(e['step'], e['bpc']) for e in entries],
                                 [(e['step'], e['bpc']) for e in result['curve']])

    def test_quantized_broadcast_uses_layout_boundaries(self):
        for nl, groups in ((6, 4), (12, 3)):
            cfg = solcore.resolve_local_config(dict(self.cfg, nl=nl, K=groups, stages=groups, q71=8))
            self.assertIsNone(solcore.single_layout_error(cfg))
            _, model = solcore.build(cfg)
            loc = solcore.Local(model, cfg)
            self.assertEqual(loc._gtop, loc.G[-1][0])

    def test_guard_recovers_when_optimizer_damages_a_checkpoint_step(self):
        for interval, warm, expected in ((0.25, 10, 2), (0.5, 10, 0), (0.25, 0, 2)):
            with self.subTest(interval=interval, warm=warm):
                directory = self.root / f"{interval}-{warm}"
                cfg = dict(self.cfg, K=2, bc='top', guard=1, gd_safe='bp', gd_warm=warm,
                           gd_ckx=interval, gd_keep=1, gd_chk=0.375, ck=[0.5, 1],
                           ckdir=str(directory / 'snapshots'))
                original = torch.optim.AdamW.step
                updates = 0

                def damage_after_update(opt, *args, **kwargs):
                    nonlocal updates
                    result = original(opt, *args, **kwargs)
                    updates += 1
                    if updates == 4:
                        with torch.no_grad():
                            for group in opt.param_groups:
                                for param in group['params']:
                                    param.mul_(30)
                    return result

                with patch.object(torch.optim.AdamW, 'step', damage_after_update):
                    result = solcore.train(cfg, str(directory / 'run.json'))
                event, = result['guard']['events']
                self.assertEqual(event['step'], 4)
                self.assertEqual(event['rollback']['step'], expected)
                self.assertTrue(math.isfinite(result['final_bpc']))
                reference_dir = directory / 'reference'
                reference = dict(cfg, guard=0, bpfin=(8 - expected - 0.5) / 8,
                                 ckdir=str(reference_dir))
                solcore.train(reference, str(directory / 'reference.json'))
                def snapshot(folder):
                    return torch.load(next(folder.glob('*_1x.pt')), weights_only=False,
                                      map_location='cpu')
                recovered = snapshot(directory / 'snapshots')
                clean = snapshot(reference_dir)
                self.assertEqual(recovered['step'], 8)
                for key in ('body', 'body_opt'):
                    torch.testing.assert_close(recovered[key], clean[key], atol=0, rtol=0)

    def test_checkpoint_validation_preserves_healthy_updates(self):
        for guard in (0, 1):
            directory = self.root / str(guard)
            cfg = dict(self.cfg, K=2, bc='top', qknorm=1, guard=guard, gd_warm=10,
                       gd_ckx=0.25, gd_keep=1, gd_chk=0.375, ck=[0.25, 1],
                       ckdir=str(directory))
            result = solcore.train(cfg, str(directory / 'run.json'))
            if guard:
                self.assertEqual(result['guard']['events'], [])
                first = torch.load(next(directory.glob('*_0.25x.pt')), weights_only=False)
                self.assertEqual(first['guard_role'], 'scheduled')
        def final(guard):
            path = next((self.root / str(guard)).glob('*_1x.pt'))
            return torch.load(path, weights_only=False, map_location='cpu')
        off, on = final(0), final(1)
        for key in ('body', 'body_opt'):
            torch.testing.assert_close(off[key], on[key], atol=0, rtol=0)
        self.assertTrue(torch.equal(off['rng']['torch'], on['rng']['torch']))

    def test_guard_detects_nonfinite_logit_with_finite_loss(self):
        original = solcore.Local._gd_probe
        def inject(loc, x, outs):
            original(loc, x, outs)
            if loc.t == 5 and not loc.c.get('gd_depth'):
                loc._gd_alog[-1] = float('nan')

        for warm in (0, 10):
            cfg = dict(self.cfg, K=2, bc='top', guard=1, gd_safe='bp', gd_warm=warm,
                       gd_ckx=0.25, gd_chk=0.125, gd_alog=1000, gd_rel=100, gd_rms=1000,
                       ckdir=str(self.root / f'guard{warm}'))
            with patch.object(solcore.Local, '_gd_probe', inject):
                result = solcore.train(cfg, str(self.root / f'run{warm}.json'))
            event = result['guard']['events'][0]
            self.assertEqual(event['step'], 5)
            self.assertEqual(event['rollback']['step'], 4)
            self.assertTrue(math.isfinite(result['final_bpc']))

    def test_raw_guard(self):
        original = solcore.Local._gd_probe
        def inject(loc, x, outs):
            original(loc, x, outs)
            if loc.t == 5 and not loc.c.get('gd_depth'):
                loc._gd_alog[-1] = float('nan')
        cfg = dict(self.cfg, K=2, af_raw=1, anc=2, adelay=1, guard=1, gd_warm=10,
                   gd_ckx=0.25, gd_chk=0.125, gd_alog=1000, gd_rel=100, gd_rms=1000,
                   ckdir=str(self.root / 'raw-guard'))
        with patch.object(solcore.Local, '_gd_probe', inject):
            result = solcore.train(cfg, str(self.root / 'raw.json'))
        event = result['guard']['events'][0]
        self.assertEqual((event['mode'], event['rollback']['step']), ('bp', 4))
        self.assertTrue(math.isfinite(result['final_bpc']))

    def test_recovery_on_three_physical_stages(self):
        self._check_guard_resume(nl=6, K=3, stages=3, gd_safe='auto')

    def test_nonfinite_first_step_after_resume(self):
        self._check_guard_resume(K=2, gd_safe='bp')

    def _check_guard_resume(self, **layout):
        out = str(self.root / 'guard.json')
        cfg = dict(self.cfg, bc='top', guard=1, gd_warm=10,
                   gd_ckx=0.5, gd_chk=1, ckdir=str(self.root / 'checkpoints'), **layout)
        first = solcore.train(dict(cfg, resume_stop=4), out)
        checkpoint = first['guard']['rolling'][-1]
        original = solcore.Local.step_loss
        def fail_once(loc, x, y):
            total, loss, info = original(loc, x, y)
            if loc.t == 5 and not loc.c.get('gd_depth'):
                loss = float('inf')
            return total, loss, info

        with patch.object(solcore.Local, 'step_loss', fail_once):
            result = solcore.train(dict(cfg, resume=checkpoint), out)
        self.assertEqual(result['guard']['events'][0]['rollback']['step'], 4)
        self.assertEqual(result['steps'], 8)
        self.assertTrue(math.isfinite(result['final_bpc']))


if __name__ == "__main__":
    unittest.main()
