"""CX60 checkpoint module (CHECKPOINT_SPEC.md, Ondrej 7 Dec 2026 22:47 CET). Opt-in via cfg "ck": [x-marks] (and "resume": path).
Each snapshot <arm>_<x>x.pt holds: body weights + body AdamW state, every per-cut decoder's weights + decoder AdamW state + decoder lr,
replay buffers, in-flight anchor queue (aq) and anchor counters, all RNG states (python, numpy global, torch CPU/CUDA, qgen, rrng),
data position (step, perm seed/flag, train file + size), full config, sha256 of code files, metrics curve up to the step,
and the probe pack for that step (fixed held-out dev batches: inputs, dtop, true wish per cut, decoder-predicted wish per cut, fp16).
The fixed probe inputs are written once per run as <ckdir>/probe_inputs.pt and referenced by every snapshot. manifest.json lists sizes + sha256.
Saving/loading uses no training RNG (fork_rng) and restores module modes."""
import os, sys, json, random, hashlib, subprocess, collections
import numpy as np, torch

G = {}

def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()

def _cpu(t):
    return None if t is None else t.detach().to('cpu').clone()

def _tree_cpu(o):
    if torch.is_tensor(o): return o.detach().to('cpu').clone()
    if isinstance(o, dict): return {k: _tree_cpu(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return type(o)(_tree_cpu(v) for v in o)
    return o

def init(c, out, loc, m, opt, d, tr, dev):
    arm = os.path.basename(out)[:-5] if out else 'run'
    ckdir = c['ckdir'] or os.path.join(os.path.dirname(os.path.abspath(out or '.')), 'snaps', arm)
    os.makedirs(ckdir, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    files = ['sol.py', 'solcore.py', 'solckpt.py', 'steerlib.py', 'cx16.py', 'model.py']
    code = {f: _sha(os.path.join(here, f)) for f in files if os.path.exists(os.path.join(here, f))}
    try: git = subprocess.check_output(['git', '-C', here, 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL, timeout=10).decode().strip()
    except Exception: git = None
    # fixed probe pack inputs: first cfg probe held-out DEV docs (never trained on), each cut to L+1 tokens
    L, B = c['L'], c['B']
    docs = [np.concatenate([p, s_]) for p, s_ in zip(d['dev_prefix'], d['dev_scored'])]
    docs = [a for a in docs if len(a) >= L + 1][:c['probe']]
    px = torch.tensor(np.stack([a[:L + 1] for a in docs]).astype(np.int64))
    pin = os.path.join(ckdir, 'probe_inputs.pt')
    if not os.path.exists(pin):
        torch.save(dict(xy=px, L=L, source='dev docs of tok npz (held out), first %d docs with >= L+1 tokens' % len(docs), doc_ids=list(range(len(docs)))), pin)
    G.update(c=c, arm=arm, ckdir=ckdir, code=code, git=git, probe_xy=px, probe_inputs=pin, train_path=c.get('train'), train_len=int(len(tr)), saved=[])

def probe(loc):
    """On the fixed probe inputs: dtop = dL/dh_top; true wish = dL/dh at the OUTPUT of every layer (per-layer cuts; for BP arms too);
    decoder-predicted wish at the arm's own cut groups (outs[g]). fp16 cpu tensors + cosines. No training RNG used (fork_rng)."""
    c = G['c']; m = loc.m; xy = G['probe_xy'].to(next(m.parameters()).device); x, y = xy[:, :-1].contiguous(), xy[:, 1:].contiguous()
    was_train = m.training; m.eval(); nl = len(m.layers)
    with torch.enable_grad(), torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []):
        h = m.tok_embeddings(x); lay = []
        for li in range(nl): h = m.layers[li](h, m.freqs_cos[:x.shape[1]], m.freqs_sin[:x.shape[1]]); lay.append(h)
        lg = m.output(m.norm(lay[-1])); Lf = torch.nn.functional.cross_entropy(lg.view(-1, lg.size(-1)), y.view(-1), ignore_index=-1)
        gs = torch.autograd.grad(Lf, lay, retain_graph=True)
        dtop = gs[-1].detach(); tw = [g_.detach() for g_ in gs[:-1]]
        pred, cuts = [], []
        if c.get('stage_predict_after') and loc.t > c['stage_predict_after']:
            T = x.size(1)
            signal = loc.predicted_broadcast(lay, dtop, m.freqs_cos[:T], m.freqs_sin[:T])
            cuts = [group[-1] for group in loc.G[:-1]]
            pred = [signal] * len(cuts)
        elif loc.prox is not None:
            ins, outs = loc.body(x)
            T = x.shape[1]; fc, fs = m.freqs_cos[:T], m.freqs_sin[:T]
            for g in range(loc.K - 1):
                zl = outs[g].detach().requires_grad_(True); yp = loc.prox[g](zl, fc, fs, None)
                pred.append(torch.autograd.grad((yp * dtop).sum(), zl)[0].detach()); cuts.append(loc.G[g][-1])
    m.train(was_train)
    o = dict(x=x.cpu(), y=y.cpu(), dtop=dtop.half().cpu(), true_wish_per_layer=[t.half().cpu() for t in tw],
             pred_wish=[p.half().cpu() for p in pred], pred_cuts_after_layer=cuts, probe_inputs=G['probe_inputs'])
    def cs(a, b):
        if a.device.type == "mps":  # Probe only. Metal has no float64.
            a, b = a.cpu(), b.cpu()
        return round(float(torch.nn.functional.cosine_similarity(a.flatten().double(), b.flatten().double(), 0)), 5)
    o['cos_dtop_true_per_layer'] = [cs(dtop, t) for t in tw]
    if pred: o['cos_pred_true'] = [cs(p, tw[l]) for p, l in zip(pred, cuts)]
    return o

def _rng_save(loc):
    r = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state())
    if torch.cuda.is_available(): r['cuda'] = torch.cuda.get_rng_state_all()
    if getattr(loc, 'qgen', None) is not None: r['qgen'] = loc.qgen.get_state()
    if getattr(loc, 'rrng', None) is not None: r['rrng'] = loc.rrng.get_state()
    if getattr(loc, 'jrng', None) is not None: r['jrng'] = loc.jrng.get_state()
    for k_ in ('dqgen', 'e2gen', 'mggen', 'qdgen', 'skgen'):   # REVIEW fix 5: the per-feature torch generators (CX88 dq, CX86 e2, CX95 mg/sk, CX71 q71)
        if isinstance(getattr(loc, k_, None), torch.Generator): r[k_] = loc.__dict__[k_].get_state()
    return r

def _rng_load(loc, r):
    random.setstate(r['python']); np.random.set_state(r['numpy']); torch.set_rng_state(r['torch'])
    if 'cuda' in r and torch.cuda.is_available(): torch.cuda.set_rng_state_all(r['cuda'])
    if 'qgen' in r: loc.qgen.set_state(r['qgen'])
    if 'rrng' in r: loc.rrng.set_state(r['rrng'])
    if 'jrng' in r: loc.jrng.set_state(r['jrng'])
    for k_ in ('dqgen', 'e2gen', 'mggen', 'qdgen', 'skgen'):   # REVIEW fix 5
        if k_ in r and isinstance(getattr(loc, k_, None), torch.Generator): getattr(loc, k_).set_state(r[k_])

LOC_FIELDS = ['t', 'n_anc_steps', 'n_anc_cuts', 'ema_cos', 'last_anc', 'anc_bits', 'anc_work', 'last_arr', 'n_stall', 'bp_t0', 'wd']

def save(s, x, loc, m, opt, curve, lr_s, frac, *, guard_role=None):
    c = G['c']; xl = ('%g' % float(x))
    ck = dict(spec='CHECKPOINT_SPEC 2026-12-07 22:47', arm=G['arm'], step=s, x=x, frac=frac,
              body={k: v.detach().to('cpu').clone() for k, v in m.state_dict().items()},
              body_opt=opt.state_dict(), body_lr=lr_s,
              decoders=(loc.prox.state_dict() if loc.prox is not None else None),
              decoder_opt=(loc.popt.state_dict() if loc.prox is not None else None),
              decoder_lr=([g['lr'] for g in loc.popt.param_groups] if loc.prox is not None else None),
              replay=(_tree_cpu([list(q) for q in loc.rb]) if getattr(loc, 'rb', None) is not None else None),
              anchor_queue=_tree_cpu(loc.aq), body_queue=_tree_cpu(getattr(loc, 'bq', [])),
              anchor_state={k: getattr(loc, k, None) for k in LOC_FIELDS},
              rng=_rng_save(loc),
              extra_state=dict(rf=_tree_cpu(dict(loc._rf)) if getattr(loc, '_rf', None) is not None else None, e1c=_tree_cpu(getattr(loc, 'e1c', None)), efq=_tree_cpu(getattr(loc, 'efq', [])), e1_n=getattr(loc, 'e1_n', 0)),   # REVIEW fix 5: wperp=2 radial EMA, the e1 carry and its pending queue
              data=dict(step=s, next_step=s + 1, perm=c['perm'], perm_seed=c['seed'] + 9091 if c['perm'] else None, train=G['train_path'], train_tokens=G['train_len'],
                        windows_consumed=s * c['B']),
              cfg=c, code_sha256=G['code'], git=git_(), curve=curve, probe_inputs=G['probe_inputs'], probe=probe(loc),
              run_id=(c.get('run_id') or G['arm']),   # F96: identifies the run that wrote this checkpoint (guard restart scan accepts only matching ones)
              steer=(G['steer_rt'].state_dict() if G.get('steer_rt') is not None else None))   # CX83: active schedule + version history
    if hasattr(loc, 'stage_predictor'):
        ck['stage_predictor'] = loc.stage_predictor.state_dict()
    if guard_role is not None:
        ck['guard_role'] = guard_role
    fn = os.path.join(G['ckdir'], ('%s_%sx.pt' % (G['arm'], xl)) if G.get('steer_rt') is None else ('%s_s%08d.pt' % (G['arm'], s))); tmp = fn + '.tmp'   # CX83: steered runs name checkpoints by step
    torch.save(ck, tmp); os.replace(tmp, fn)
    G['saved'].append(fn); manifest()
    print(json.dumps(dict(checkpoint=fn, step=s, x=x, bytes=os.path.getsize(fn), probe_cos=ck['probe'].get('cos_pred_true'))), flush=True)

def git_(): return G.get('git')

def manifest():
    man = {}
    for f in sorted(os.listdir(G['ckdir'])):
        p = os.path.join(G['ckdir'], f)
        if os.path.isfile(p) and f != 'manifest.json': man[f] = dict(bytes=os.path.getsize(p), sha256=_sha(p))
    with open(os.path.join(G['ckdir'], 'manifest.json'), 'w') as stream:
        json.dump(man, stream, indent=1)

def load(path, loc, m, opt, requested=None):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    import solcore
    solcore.check_body_resume(ck.get('cfg'), G['c'], requested)
    if hasattr(loc, 'stage_predictor'):
        loc.stage_predictor.load_state_dict(ck['stage_predictor'])
    m.load_state_dict(ck['body']); opt.load_state_dict(ck['body_opt'])
    if G['c'].get('gd_body'):   # core F90 guard rollback into a config with another K: body, body optimiser, RNG, data position and curve only (decoders / replay / queues start fresh)
        loc.t = ck['anchor_state'].get('t', 0) or 0; _rng_load(loc, {k_: v_ for k_, v_ in ck['rng'].items() if k_ in ('python', 'numpy', 'torch', 'cuda')})
        return int(ck['step']), list(ck['curve'])
    _ksw = bool(G['c'].get('kswitch'))   # CX96 kswitch: resume into a DIFFERENT group count (stage merge): body + body optimiser + RNG/data position carry over; decoders, their optimiser, replay, queues and per-cut counters start fresh
    if loc.prox is not None and ck['decoders'] is not None and not _ksw:
        import solcore as _C82
        if any('.blk2.' in k for k in ck['decoders']): _C82.add_deep(loc, G['c'])   # CX82 A10: snapshot of a pdeep run -> attach extra blocks before loading
        if any('.wide.' in k_ for k_ in ck['decoders']) and G['c'].get('pattach'): _C82.add_attach(loc, G['c'])   # CX82 A11/A12: snapshot of an attached run
        loc.prox.load_state_dict(ck['decoders']); loc.popt.load_state_dict(ck['decoder_opt'])
        for g, lr in zip(loc.popt.param_groups, ck['decoder_lr'] or []): g['lr'] = lr
        _C82.resume_plr_from_cfg(loc.popt, G['c'], 'solckpt')
    if getattr(loc, 'rb', None) is not None and not _ksw:
        import solcore as _C82
        queues = _C82.checked_replay(G['c'], ck.get('replay'), len(loc.rb), ck['anchor_state'], 'solckpt')
        dev = next(m.parameters()).device
        loc.rb = [collections.deque([tuple((t.to(dev) if torch.is_tensor(t) else t) for t in it) for it in q], maxlen=loc.rb[i].maxlen) for i, q in enumerate(queues)]
    dev = next(m.parameters()).device
    loc.aq = [] if _ksw else [tuple((t.to(dev) if torch.is_tensor(t) else t) for t in it) for it in ck['anchor_queue']]
    for k, v in ck['anchor_state'].items():
        if _ksw and k in ('n_anc_cuts', 'ema_cos', 'last_anc', 'last_arr', 'n_stall'): continue   # per-cut / per-group lists of the OLD group count
        setattr(loc, k, v)
    if G['c'].get('bqfix', 0) and not _ksw: loc.bq = [tuple((t.to(dev) if torch.is_tensor(t) else t) for t in it) for it in ck.get('body_queue', [])]   # core F84 / CX97 review `bqfix` (opt-in; core configs set it): the abody body queue was saved but never reloaded -> a resume mid-delay lost the in-flight late wishes
    ex = ck.get('extra_state')   # REVIEW fix 5 (absent in older checkpoints -> unchanged behaviour)
    if ex is not None and not _ksw:   # CX96 kswitch: e1 carry / efq / wperp2 _rf are per-cut -> fresh
        _dv = lambda o: o.to(dev) if torch.is_tensor(o) else ([_dv(v) for v in o] if isinstance(o, list) else (tuple(_dv(v) for v in o) if isinstance(o, tuple) else o))
        if ex.get('rf') is not None: loc._rf = {k_: _dv(v_) for k_, v_ in ex['rf'].items()}
        if ex.get('e1c') is not None: loc.e1c = _dv(ex['e1c'])
        loc.efq = _dv(list(ex.get('efq') or [])); loc.e1_n = ex.get('e1_n', 0)
    _rng_load(loc, ck['rng']); G['steer_state'] = ck.get('steer')
    return int(ck['step']), list(ck['curve'])
