"""Regression tests for the shared document scorer and snapshot loading."""
import math
from pathlib import Path
import sys
import unittest

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import eval_bpb as E
from solcore import evaluate

torch.set_num_threads(1)


class Evaluation(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.m = E.Transformer(E.ModelArgs(dim=32, n_layers=2, n_heads=2, n_kv_heads=1,
                                          multiple_of=4, vocab_size=20, qknorm=True))

    def test_boundaries_and_prefix(self):
        # At L=4, the fourth target must see all four preceding tokens.
        docs = [([1, 2, 3, 4, 5], 1), ([9, 8, 7, 6, 5, 4, 3, 2], 3)]
        expected = []
        self.m.eval()
        for (tokens, prefix), starts in zip(docs, [[0]*4, [0, 0, 2, 2, 4]]):
            bits = 0
            for j, start in enumerate(starts, prefix):
                logits = self.m(torch.tensor([tokens[start:j]]))[0, -1]
                bits += F.cross_entropy(logits, torch.tensor(tokens[j])).item() / math.log(2)
            expected.append(bits)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            score, ps = E.evaluate_ps(self.m, docs, 17, 4, "cpu")
        self.assertFalse(self.m.training)
        torch.testing.assert_close(torch.tensor(ps["bits"]), torch.tensor(expected))
        self.assertAlmostEqual(score, sum(expected) / 17, places=6)
        self.m.train()
        self.assertEqual(evaluate(self.m, docs, 17, 4, "cpu"), score)
        self.assertTrue(self.m.training)
        with self.assertRaises(ValueError):
            evaluate(self.m, [([1, 2], 0)], 1, 4, "cpu")
        self.assertTrue(self.m.training)

    def test_bp_snapshot_step(self):
        body = {"weight": torch.ones(1)}
        self.assertEqual(E.assemble([dict(body=body, step=25)])[1], 25)
        self.assertIsNone(E.assemble([body])[1])

    def test_snapshot(self):
        sd = self.m.state_dict()
        stage0 = dict(stage=0, step=[8, 8], params={"tok_embeddings.weight": torch.zeros_like(sd["output.weight"])})
        stage1 = dict(stage=1, step=[8, 8], params={k: v for k, v in sd.items() if k != "tok_embeddings.weight"})
        for first in (stage0, dict(stage0, params={})):
            state, step = E.assemble([stage1, first])
            self.assertEqual(step, 8)
            self.assertTrue(torch.equal(E.build(state).tok_embeddings.weight, sd["output.weight"]))
        for bad in (dict(stage0, step=[8, 7]), dict(stage0, step=[7, 7]), stage1,
                    dict(stage0, params=stage1["params"]), dict(stage0, stage=2)):
            with self.assertRaises(ValueError):
                E.assemble([stage1, bad])
        with self.assertRaises(ValueError):
            E.assemble([dict(sd, **stage0["params"])])
        with self.assertRaises(RuntimeError):
            E.build(stage1["params"])

    @unittest.skipUnless(E.FIXTURE.is_file(), "prepare the FineWeb fixture to test document counts")
    def test_data(self):
        for split, tokens, size in [("dev", 127634, 574568), ("test", 123475, 548179)]:
            docs, lengths = E.dataset(split)
            self.assertEqual(len(docs), 250)
            self.assertEqual(sum(len(a)-p for a, p in docs), tokens)
            self.assertEqual(sum(lengths), size)


if __name__ == "__main__":
    unittest.main()
