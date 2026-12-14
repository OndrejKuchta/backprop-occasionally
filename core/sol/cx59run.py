"""Single-process DiLoCo reference. Run cx59run.py OUT.json with a JSON configuration argument."""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.environ.setdefault('CX16_DIR', HERE)
import cx16, diloco as cx38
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
    out = sys.argv[1]; cfg = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    if cfg.get('data54'):
        patch(cfg.pop('data54')); assert cfg.get('train') and os.path.exists(cfg['train']), 'train npy missing'
    if cfg.pop('tf32', False):
        import torch; torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    from manifest import amp_requested
    amp = amp_requested(cfg)
    cfg.pop('amp', None)
    cfg.pop('amp54', None)   # bf16 autocast over the whole cx38 train loop (fwd+bwd+eval); off => untouched fp32 path
    if amp:
        import torch
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False): r = cx38.train(dict(cfg, amp54=True), out)   # cache off: one context spans many optimizer steps
    else: r = cx38.train(cfg, out)
    print('DONE', out, r['final_bpc'], flush=True)
