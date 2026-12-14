"""resolve an experiment config from the defaults: mkcfg.py single|net [overlay.json ...] [override.json | '{json}' ...] > cfg.json
Later items win; nested dicts (ckpt, ft, diloco, steer) are deep-merged. '_doc' keys are dropped. The trainers' own code defaults (DEF / DEF_NET)
stay the legacy OFF values so every flag stays bit-identical when off; the winning defaults live only here (core/configs/defaults_*.json)."""
import sys, os, json
C = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'configs')
def deep(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict): deep(a[k], v)
        else: a[k] = v
    return a
def load(x):
    if x.strip().startswith('{'): return json.loads(x)
    p = x if os.path.exists(x) else os.path.join(C, x if x.endswith('.json') else x + '.json')
    with open(p) as stream: return json.load(stream)
def resolve(kind, items):
    c = load('defaults_' + kind)
    for x in items: deep(c, load(x))
    return {k: v for k, v in c.items() if not k.startswith('_')}
if __name__ == '__main__':
    print(json.dumps(resolve(sys.argv[1], sys.argv[2:]), indent=1))
