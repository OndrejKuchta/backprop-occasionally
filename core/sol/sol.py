"""Train one model locally. Run sol.py OUT.json @cfg.json.
Use data54 for the evaluation NPZ and train for the training token NPY.
For byte lengths in toklen, the reported bpc is bits per byte.
"""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.environ.setdefault('CX16_DIR', HERE)
import cx16, solcore as cx38
_orig = cx16.load_tok
def patch(npz):
    def lt(name='bpe1024'):
        z = np.load(npz, allow_pickle=True)
        d = dict(train=z['train'].astype(np.int64), toklen=z['toklen'].astype(np.int64), tokstr=[], V=len(z['toklen']))
        for sp in ('dev', 'test'):
            d[sp + '_prefix'] = [np.asarray(a, dtype=np.int64) for a in z[sp + '_prefix']]
            d[sp + '_scored'] = [np.asarray(a, dtype=np.int64) for a in z[sp + '_scored']]
        d['train_chars'] = int(d['toklen'][d['train']].sum()); d['cpt'] = d['train_chars'] / len(d['train'])
        return d
    cx16.load_tok = lt
if __name__ == '__main__':
    out = sys.argv[1]; a2 = sys.argv[2] if len(sys.argv) > 2 else '{}'
    cfg = json.load(open(a2[1:])) if a2.startswith('@') else json.loads(a2)   # core: `@cfg.json` = read the cfg from a file (tools/mkcfg.py output)
    _pre = {k: cfg[k] for k in ('data54', 'tf32', 'amp', 'run_id', 'exp', 'arm', 'run_dir', 'strict_cfg', 'manifest', 'manifest_override', 'manifest_hf', 'code_commit') if k in cfg}   # core F81: keys sol.py consumes; re-added to the saved cfg below so a saved result cfg rebuilds the run
    import manifest as MFT   # core F81: strict config keys + run manifest (I/O only)
    MFT.check_keys(cfg, cx38.DEF, 'sol.py')
    resolved = cx38.resolve_local_config(cfg)
    if cx38.auto_rfdfix(resolved, 'sol.py'):
        cfg['rfdfix'] = resolved['rfdfix']
    MFT.start(cfg, resolved, 'single', 0, out)
    if cfg.get('data54'):
        patch(cfg.pop('data54')); assert cfg.get('train') and os.path.exists(cfg['train']), 'train npy missing'
    if cfg.pop('tf32', False):
        import torch; torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    amp = MFT.amp_requested(cfg); cfg.pop('amp', None); cfg.pop('amp54', None)   # CX99/F81: a cfg saved by a run carries amp54, not amp: both mean bf16 autocast   # bf16 autocast over the whole cx38 train loop (fwd+bwd+eval); off => untouched fp32 path
    if amp:
        import torch
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False): r = cx38.train(dict(cfg, amp54=True), out)   # cache off: one context spans many optimizer steps
    else: r = cx38.train(cfg, out)
    try:   # core F81/CX99: the saved cfg must be able to rebuild the run (data54 / tf32 / amp were consumed above; amp54 stays as before)
        _res = json.load(open(out)); _res.setdefault('cfg', {}).update({k: v for k, v in _pre.items() if k not in ('amp',)}); json.dump(_res, open(out, 'w'))
    except Exception as e: sys.stderr.write('F81: could not add consumed keys to the saved cfg: %s\n' % e)
    print('DONE', out, r['final_bpc'], flush=True)
