"""Offline checks for deployment. No credentials, network or GPUs required."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cluster
from recipe import ROOT, STEPS, bounds, config
sys.path.insert(0, str(ROOT / 'core/sol'))
import manifest
import solcore


class Release(unittest.TestCase):
    def test_schedules(self):
        ips = [f'10.0.0.{i+1}' for i in range(32)]
        for model, targets in [('124m', 7785676800), ('3b', 3040870400)]:
            identities = set()
            for rank in range(32):
                r, p = divmod(rank, 4)
                cfg = config(model, rank, ips, 'offline')
                manifest.check_keys(cfg, solcore.DEF, 'test')
                manifest.validate_network(cfg, solcore.DEF, solcore.DEF_NET)
                identities.add(manifest.config_id(cfg))
                self.assertEqual(cfg['hosts'][p], [ips[rank], 29500])
                self.assertEqual(cfg['diloco']['ohosts'][r], [ips[rank], 29501])
                self.assertEqual(cfg['ckpt']['every'] % cfg['diloco']['H'], 0)
                a, b = bounds(model, r)
                self.assertEqual((b-a-1)*8, targets)
                self.assertEqual(STEPS[model]*cfg['B']*cfg['L']*8, targets)
            self.assertEqual(len(identities), 1)

    def test_private_request(self):
        body = cluster.request('test', 'site', '2030-01-01T00:00:00Z')
        self.assertEqual(body['ports'], ['22/tcp'])
        self.assertTrue(body['globalNetworking'])
        self.assertNotIn('env', body)

    def test_wrong_owner(self):
        with tempfile.TemporaryDirectory() as td, patch.object(cluster, 'api') as api:
            f = Path(td)/'pod-00.json'
            f.write_text(json.dumps(dict(id='worker', name='ours')))
            api.return_value = dict(id='worker', name='someone-else')
            with self.assertRaises(ValueError):
                cluster.lookup(f)
            api.assert_called_once_with('GET', '/worker')


if __name__ == '__main__':
    unittest.main()
