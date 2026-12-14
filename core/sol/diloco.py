"""Sequential DiLoCo reference and 124M runner.

The local learning rule lives in solcore. Both this runner and solnet use
diloco_core for the outer optimizer and full-precision averaging.
R replicas of the whole (cut) model start from the same init. Replica r samples its batches from data shard r (contiguous 1/R slice of
the train token stream). Each replica runs H inner steps with its own inner AdamW (state kept across rounds, as in DiLoCo), its own
decoders, anchor queue, replay buffer and RNGs. At each outer sync: outer gradient Delta = theta_global - mean_r theta_r, outer SGD
(Nesterov, lr olr, momentum omom) on theta_global, theta_global copied into every replica (in place; inner optimiser states untouched).
Decoders (dsync): 'local' = never synced (each replica keeps its own decoders), 'avg' = plain parameter mean across replicas at every
outer sync (outer lr 1, no momentum, decoder AdamW states stay per replica). Anchors, replay buffers, anchor queues: always per replica.
Token budget: TOTAL tokens summed over replicas = bx*unit (same as the single-replica run). Each replica does S = steps//R inner steps
at the same per-replica batch B x L; LR warmup+cosine runs over S inner steps. Marks are evaluated on theta_global at the first outer
sync at or after the global token count of the mark.
Replicas execute sequentially within each round. For parity with TCP, match
the data shards, optimizer settings, seeds and per-replica step budgets.
The network can additionally quantize communication between peers.
"""
import sys, os, math, json, time, copy, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from diloco_core import avg_sync, mean_params, outer_optimizer, outer_sync
import solcore as C
from solcore import rfd_loss as rfd_loss_ref
cx16 = C.cx16

# outer state in fp64 (master copy); replicas keep their own dtype; copy_ rounds once.
DEF59 = dict(R=1, H=50, olr=0.7, omom=0.9, onest=1, dsync='local', off59=1, ckx=None, resume=None, ckdir=None, ocpu=0, cksnap=1, cksplit=0, noouter=0, plr_res=0.0, rfdfix=0, zdiag=0, zdiag_file='', plog=0, plog_file='', pclip=0.0, stop_incl=1)   # cksplit=1 (P2): each replica's state in its own file <arm>_<k>x_r<r>.pt (HF 50 GB/file limit), main file keeps model/outer/rng/metrics/probe + replica file names   # cksnap=0: probe pack + metrics only, no full snapshots (tuning / short-control arms)   # ocpu: outer state (fp64 global params + momentum) and averaging on the CPU (124M: saves ~3 GB of GPU)   # ckx: token marks for full checkpoints (CHECKPOINT_SPEC); None => [1,2,5,10,20,...<=bx] + final; [] => none   # off59: park idle replicas' replay buffers / anchor queues on CPU (exact copies; R>1 only)

def park(loc, dev, pack=False, full=None):
    """move a replica's replay buffer / pending anchor queue tensors to dev (bit-exact; shared tensors stay shared).
    pack=True (to CPU): 4-bit wishes stored as exact codes+absmax (pack_wq verifies exactness, else raw).
    full=(model, opt): also move the replica's body params, AdamW state, decoder params and decoder AdamW state (off59=2; exact)."""
    memo = {}
    def mv(t):
        if isinstance(t, tuple) and len(t) == 4 and t[0] == 'wq4': return unpack_wq(t, dev)
        if not torch.is_tensor(t): return t
        k = id(t)
        if k not in memo: memo[k] = t.to(dev)
        return memo[k]
    pk = (lambda w: pack_wq(w) if torch.is_tensor(w) else w) if (pack and dev == 'cpu') else mv
    if loc.rb is not None:
        for q in loc.rb:
            items = [(mv(z), mv(dt), pk(wq), mv(hi)) for (z, dt, wq, hi) in q]; q.clear(); q.extend(items)
    loc.aq = [(t_, g_, mv(z), mv(dt), pk(wq), mv(hi)) for (t_, g_, z, dt, wq, hi) in loc.aq]
    loc.efq = [tuple(mv(x) for x in item) for item in loc.efq]
    loc.bq = [tuple(mv(x) for x in it) for it in loc.bq]
    if hasattr(loc, 'stage_predictor'):
        samples = loc.stage_predictor.samples
        moved = [tuple(mv(v) for v in sample) for sample in samples]
        samples.clear()
        samples.extend(moved)
    if full is not None:
        m, opt = full
        mods = [(list(m.parameters()), opt)] + ([(list(loc.prox.parameters()), loc.popt)] if loc.prox is not None else [])
        if hasattr(loc, 'stage_predictor'):
            learner = loc.stage_predictor
            mods.append((list(learner.model.parameters()), learner.opt))
        for ps, o in mods:
            for p_ in ps:
                p_.grad = None; p_.data = p_.data.to(dev)
                stt = o.state.get(p_, {})
                for k_, v_ in list(stt.items()):
                    if torch.is_tensor(v_) and v_.dim() > 0: stt[k_] = v_.to(dev)

import hashlib, random, subprocess
CODE = ['diloco.py', 'diloco_core.py', 'solcore.py', 'model.py']
def code_hash():
    hashes = {}
    for name in CODE:
        path = os.path.join(HERE, name)
        if os.path.exists(path):
            with open(path, 'rb') as stream:
                hashes[name] = hashlib.sha256(stream.read()).hexdigest()
    return hashes

def pack_wq(w):
    """exact 4-bit packing of a quant() output: a = per-token absmax (always hit by code 0 or n), code k in 0..15 (uint8)"""
    a = w.abs().amax(-1, keepdim=True)
    k = torch.round((w + a) / (2 * a).clamp_min(1e-30) * 15).to(torch.uint8)
    t = ('wq4', k.cpu(), a.cpu(), w.dtype)
    return t if torch.equal(unpack_wq(t, w.device), w) else w.detach().cpu()   # fall back to raw if not bit-exact (e.g. all-zero token rows)
def unpack_wq(t, dev):
    _, k, a, dt = t; a = a.to(dev).to(dt).clamp_min(1e-30); n = 15
    return k.to(dev).to(dt) / n * 2 * a - a          # same op order as cx55core.quant => bit-identical (checked in the reload test)

def loc_state(loc, abits):
    """everything in a Local except the module refs; replay / anchor-queue wishes 4-bit packed (exact); generators -> states"""
    skip = {'P_', 'm', 'c', 'prox', 'popt', 'qgen', 'ploss',
            'stage_predictor', 'body_opt', 'stage_anchor'}
    st = {k: v for k, v in loc.__dict__.items() if k not in skip}
    memo = {}
    def cpu(t):
        if not torch.is_tensor(t): return t
        if id(t) not in memo: memo[id(t)] = t.detach().cpu()
        return memo[id(t)]
    pk = (lambda w: w if isinstance(w, tuple) else (pack_wq(w) if abits == 4 else cpu(w)))   # already packed while parked (off59=2) -> keep
    if loc.rb is not None: st['rb'] = [[(cpu(z), cpu(dt), pk(wq), cpu(hi)) for (z, dt, wq, hi) in q] for q in loc.rb]; st['rb_maxlen'] = loc.rb[0].maxlen if loc.rb else None
    st['aq'] = [(t_, g_, cpu(z), cpu(dt), pk(wq), cpu(hi)) for (t_, g_, z, dt, wq, hi) in loc.aq]
    st['efq'] = [tuple(cpu(x) for x in item) for item in loc.efq]
    st['bq'] = [tuple(cpu(x) for x in it) for it in loc.bq]
    for k in ('_tw', '_twd', '_two'):
        st.pop(k, None)   # per-step caches of the true wish (guarded by _twt/_orct == current step; wdiag results live in wd): recomputed on the next step, so dropped from snapshots
    if '_dn' in st: st['_dn'] = cpu(st['_dn'])
    if hasattr(loc, 'stage_predictor'):
        st['stage_predictor'] = loc.stage_predictor.state_dict()
    if hasattr(loc, 'qgen'): st['qgen_state'] = loc.qgen.get_state()
    return st
def loc_load(loc, st, dev):
    import collections
    def g(t):
        if isinstance(t, tuple) and len(t) == 4 and t[0] == 'wq4': return unpack_wq(t, dev)
        return t.to(dev) if torch.is_tensor(t) else t
    memo = {}
    def gm(t):
        if torch.is_tensor(t):
            if id(t) not in memo: memo[id(t)] = t.to(dev)
            return memo[id(t)]
        return g(t)
    for k, v in st.items():
        if k == 'stage_predictor':
            loc.stage_predictor.load_state_dict(v)
            continue
        if k in ('P_', 'efq', 'rb', 'aq', 'bq', 'qgen_state', 'rb_maxlen'): continue
        if k in ('_tw', '_twd', '_two') and v is not None: v = [gm(x) for x in v] if isinstance(v, list) else gm(v)
        if k == '_dn': v = gm(v)
        setattr(loc, k, v)
    if st.get('rb') is not None:
        loc.rb = [collections.deque([tuple(gm(x) for x in it) for it in q], maxlen=st['rb_maxlen']) for q in st['rb']]
    loc.aq = [(t_, g_, gm(z), gm(dt), g(wq), gm(hi)) for (t_, g_, z, dt, wq, hi) in st['aq']]
    loc.efq = [tuple(gm(x) for x in item) for item in st.get('efq', [])]
    loc.bq = [tuple(gm(x) for x in it) for it in st['bq']]
    if 'qgen_state' in st: loc.qgen.set_state(st['qgen_state'])
    loc.ploss = None

def cut_groups(c):
    return C.groups_of(c['nl'], c['nl'], None)        # probe cuts: one per layer boundary (11 for L12), for BP and decoder arms alike
def probe_grads(m, locs, x, y, c):
    """fp16 true BP gradient dL/dh at every layer boundary and (decoder arms) every replica's predicted wish at its cuts"""
    T = x.shape[1]; fc, fs = m.freqs_cos[:T], m.freqs_sin[:T]
    h = m.tok_embeddings(x); outs = []
    for li in range(c['nl']): h = m.layers[li](h, fc, fs); outs.append(h)
    lg = m.output(m.norm(outs[-1])); Lf = torch.nn.functional.cross_entropy(lg.view(-1, lg.size(-1)), y.view(-1))
    gs = torch.autograd.grad(Lf, outs[:-1] + [outs[-1]])
    res = dict(true_wish_fp16=[t.detach().half().cpu() for t in gs[:-1]], dtop_fp16=gs[-1].detach().half().cpu(), loss=float(Lf), cut_after_layer=[g[-1] for g in locs[0].G[:-1]])
    if locs[0].prox is not None:
        dtop = gs[-1].detach(); pred = []
        for loc in locs:
            if c.get('stage_predict_after') and loc.t > c['stage_predict_after']:
                signal = loc.predicted_broadcast(outs, dtop, fc, fs)
                pred.append([signal.half().cpu()] * (loc.K - 1))
                continue
            pr = []; pm_ = loc.prox if next(loc.prox.parameters()).device == outs[0].device else copy.deepcopy(loc.prox).to(outs[0].device)
            for gi, grp in enumerate(loc.G[:-1]):
                zl = outs[grp[-1]].detach().requires_grad_(True); yp = pm_[gi](zl, fc, fs)
                pr.append(torch.autograd.grad((yp * dtop).sum(), zl)[0].detach().half().cpu())
            pred.append(pr)
            if c['dsync'] == 'avg' and len(locs) > 1: break     # identical decoders right after an avg sync
        res['pred_wish_fp16'] = pred
    return res
def gpu_info():
    try: return subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits'], timeout=10).decode().strip()
    except Exception: return None

def zdiag99(m0, locs, d, c, dev, sy, labs):
    """CX99 readout only (opt-in zdiag=1, no RNG, no .grad touched): at an eval mark, (a) max|z| and RMS of the body output at every cut on a fixed dev batch, (b) cosine and norm ratio of the decoder-loss gradient used in training (rfd_loss with the run's rfd/rfdfix, under the run's autocast) vs the exact double-backward gradient, on one replay-buffer row per probed cut."""
    import json as _j
    try:
        B2, L = 2, c['L']; dv = np.concatenate([np.asarray(a_) for a_ in d['dev_scored']])[:B2 * (L + 1)].reshape(B2, L + 1)
        x = torch.from_numpy(dv.astype(np.int64)).to(dev)[:, :L]; loc = locs[0]; rec = dict(step=sy, x=labs[0] if labs else None)
        with torch.no_grad(): ins, outs = loc.body(x)
        rec['maxz'] = [round(float(o.float().abs().max()), 1) for o in outs]; rec['rms'] = [round(float((o.float() ** 2).mean().sqrt()), 3) for o in outs]
        fc, fs = m0.freqs_cos[:L], m0.freqs_sin[:L]; gc = {}
        if loc.prox is not None and loc.rb is not None and c['rfd']:
            for g_ in (1, 2, 5, 9):
                if g_ >= len(loc.rb) or not loc.rb[g_]: continue
                z_, dt_, wq_, hi_ = loc.rb[g_][-1]
                if isinstance(wq_, tuple): continue
                z1, dt1, wq1 = z_[:1], dt_[:1], wq_[:1]; hi1 = hi_[:1] if hi_ is not None else None; p = loc.prox[g_]; ps = [q for q in p.parameters()]
                with torch.autocast('cuda', enabled=False):
                    zz = z1.detach().float().requires_grad_(True); fl = p.blk.attention.flash; p.blk.attention.flash = False
                    y = p(zz, fc, fs, hi1.float() if hi1 is not None else None); wd = torch.autograd.grad((y * dt1.float()).sum(), zz, create_graph=True)[0]
                    ex = ((wd - wq1.float()) ** 2).sum() / (wq1.float() ** 2).sum(); ge = torch.cat([g.flatten() for g in torch.autograd.grad(ex, ps, allow_unused=True) if g is not None]); p.blk.attention.flash = fl
                sfd, lv = rfd_loss_ref(p, z1, dt1, wq1, hi1, fc, fs, c['rfde'], 1.0, c['rfd'], c.get('rfdfix', 0), tok=c.get('rfdtok', 1))
                gs = torch.cat([g.flatten() for g in torch.autograd.grad(sfd, ps, allow_unused=True) if g is not None])
                gc[str(g_)] = [round(float((gs * ge).sum() / (gs.norm() * ge.norm() + 1e-30)), 4), round(float(gs.norm() / (ge.norm() + 1e-30)), 3), round(float(ex), 4)]
        rec['gcos'] = gc
        # CX99 radial test (readout only): component of the decoder's predicted wish wd (= d(prox(z)*dt)/dz, fp32) and of the true anchor wish wq along z, per cut, on the newest replay row (1 sequence)
        rad = {}
        if loc.prox is not None and loc.rb is not None:
            for g_ in range(len(loc.rb)):
                if not loc.rb[g_]: continue
                z_, dt_, wq_, hi_ = loc.rb[g_][-1]
                if isinstance(wq_, tuple): continue
                fl = loc.prox[g_].blk.attention.flash
                try:
                    with torch.autocast('cuda', enabled=False):
                        zz = z_[:1].detach().float().requires_grad_(True); hi1 = hi_[:1].float() if hi_ is not None else None; p = loc.prox[g_]
                        p.blk.attention.flash = False
                        y = p(zz, fc, fs, hi1); wd = torch.autograd.grad((y * dt_[:1].float()).sum(), zz)[0].detach(); p.blk.attention.flash = fl
                    def rs(w, v):
                        w = w.reshape(-1, w.shape[-1]).float(); v = v.reshape(-1, v.shape[-1]).float(); dot = (w * v).sum(-1); wn = w.norm(dim=-1) + 1e-30; vn = v.norm(dim=-1) + 1e-30
                        return [round(float((dot / (wn * vn)).mean()), 4), round(float((dot ** 2 / vn ** 2).sum() / (wn ** 2).sum()), 4), round(float((dot / vn).sum() / wn.sum()), 4)]
                    zf = z_[:1].float(); wqf = wq_[:1].float()
                    rad[str(g_)] = dict(pred=rs(wd, zf), true=rs(wqf, zf), pn_over_tn=round(float(wd.norm() / (wqf.norm() + 1e-30)), 3))   # [mean cos(w,z), radial energy frac, signed radial/|w|]
                except Exception as e2_:
                    rad[str(g_)] = repr(e2_)[:80]; loc.prox[g_].blk.attention.flash = fl
        rec['radial'] = rad
        if c.get('zdiag_file'):
            with open(c['zdiag_file'], 'a') as f_: f_.write(_j.dumps(rec) + '\n')
        print('CX99 zdiag', _j.dumps(rec), flush=True)
    except Exception as e_:
        print('CX99 zdiag FAILED', repr(e_), flush=True)

def train(cfg, out=None):
    c = C.resolve_local_config(dict(DEF59, **cfg))
    if c.get('guard') not in (None, '', 0, False):
        import sys as _s; _s.stderr.write('WARNING (F96): guard=%r is ignored by diloco/cx59run (use supervised solnet for distributed rollback)\n' % (c.get('guard'),)); _s.stderr.flush()
    if c['e0diag'] or (c['e1'] and not c['abr'] and
                       (not c['e1once'] or c['e1b'] or c['e1x0'])):
        raise ValueError('Sequential DiLoCo supports one-shot DA1 only, without e0diag')
    _le = C.single_layout_error(c)   # REVIEW_1 #2: decoders only at GPU stage boundaries also in the 124M path (diloco / cx59run); override allow_intra_gpu_decoders
    if _le: raise SystemExit(_le.replace('single-process, F96', 'diloco/cx59run, REVIEW_1 #2'))
    C.auto_rfdfix(c, 'diloco/cx59run')   # REVIEW_2 #1
    for k in ('kill', 'bpfin', 'kthr', 'kmax', 'share'): assert not c[k], 'cx59: unsupported option ' + k
    assert not c['diag'], 'cx59: diag (cosdiag) unsupported'
    R, H = int(c['R']), int(c['H']); torch.set_num_threads(c['threads']); dev = c['device']
    d, m0 = C.build(c); st = cx16.streams_of(d, c['split']); nch = cx16.nchar_scored(d, c['split'])
    tr = np.load(c['train'], mmap_mode='r')
    if c['embdet']: raise ValueError('embdet unsupported in cx59')
    models = [m0]                                                      # identical init (DiLoCo: all replicas start from theta_global)
    locs, opts, Ps, rngs, shards = [], [], [], [], []
    n = len(tr)
    for r in range(R):
        if r > 0: models.append(copy.deepcopy(m0))
        m = models[r]
        cr = c if r == 0 else dict(c, seed=c['seed'] + 1000 * r)       # replica-specific seeds for qgen / replay / jitter RNGs only
        loc = C.Local(m, cr)
        if r > 0 and loc.prox is not None: loc.prox.load_state_dict(locs[0].prox.state_dict())   # same decoder init as replica 0
        loc.wdiag_steps = set(); loc.repoff_s = 0; loc.anc_sched = []; locs.append(loc); Ps.append(loc.param_groups())
        loc.P_ = Ps[-1]
        loc.e1s = 0
        opts.append(torch.optim.AdamW(m.parameters(), lr=c['lr'], betas=(0.9, 0.95), weight_decay=0.1))
        if c.get('stage_predict_after'):
            loc.body_opt = opts[-1]
        rngs.append(np.random if r == 0 else np.random.RandomState(c['seed'] + 7919 * r))
        shards.append(tr if R == 1 else tr[r * n // R:(r + 1) * n // R])
        if r > 0 and c['off59'] == 2: park(loc, 'cpu', pack=True, full=(m, opts[-1]))   # idle replicas live on the CPU (exact)
    body = [list(m.parameters()) for m in models]                      # tied embedding counted once (same order in every replica)
    gp = [torch.nn.Parameter(p.detach().to('cpu' if c['ocpu'] else p.device).double().clone()) for p in body[0]]   # outer (global) params + outer momentum kept in fp64
    oopt = outer_optimizer(gp, c['olr'], c['omom'], c['onest'])
    decp = [list(l.prox.parameters()) for l in locs] if locs[0].prox is not None else None
    npar = sum(p.numel() for p in m0.parameters()); nemb = m0.tok_embeddings.weight.numel()
    B, L, UNIT, BX = c['B'], c['L'], c['unit'], c['bx']; TOK = int(BX * UNIT); steps = TOK // (B * L); S = steps // R
    wu = int(c['wu']) if c['wu'] > 0 else max(1, S // 20)
    permutations = []
    if c['perm']:
        for r, shard in enumerate(shards):
            permutations.append(C.window_permutation(len(shard), L, S * B, c['seed'] + 7919 * r))
    gmarks = {int(k * UNIT // (B * L)): k for k in (1, 2, 5, 10, 20, 40) if k <= BX}; gmarks[steps] = BX
    for f in c['evalfr']: gmarks.setdefault(max(1, int(f * steps)), round(f * BX, 4))
    syncs = sorted(set(list(range(H, S + 1, H)) + [S]))
    if c['noouter']:   # CX54 Stage D (F29): single replica, NO outer step; 'syncs' = exactly the eval-mark / checkpoint steps (outer_sync skipped; R=1 olr 1 omom 0 outer sync is the identity, F24 test)
        assert R == 1, 'noouter needs R=1'
        syncs = sorted(set([gs_ for gs_ in gmarks] + [steps if k >= BX else int(k * UNIT // (B * L)) for k in (c['ckx'] or [])] + [S]))
    mark_at = {}                                                       # sync inner step -> list of nominal mark labels (first sync whose global step count >= mark)
    for gs_, lab in sorted(gmarks.items()):
        sy = next((q for q in syncs if q * R >= gs_), S); mark_at.setdefault(sy, []).append(lab)
    wd_steps = set(max(1, int(f * S)) for f in c['wdiag'])
    for l in locs: l.wdiag_steps = wd_steps
    for l in locs: l.nsteps = c.get('achor') or S   # CX78 controller horizon (plain attribute; unused when actl off)
    curve, sync_log = [], []; t0 = time.time(); ev_s = 0.0
    ckx = c['ckx'] if c['ckx'] is not None else ([k for k in (1, 2, 5) if k <= BX] + [k for k in range(10, int(BX) + 1, 10) if k <= BX] + [BX])
    ck_at = {}
    for k in sorted(set(ckx)):
        gs_ = steps if k >= BX else int(k * UNIT // (B * L)); sy = next((q for q in syncs if q * R >= gs_), S); ck_at.setdefault(sy, []).append(k)   # same rule as the eval marks
    ckdir = c['ckdir'] or (os.path.dirname(os.path.abspath(out)) if out else None)
    arm = os.path.basename(out)[:-5] if out else 'run'
    probe = None
    if not c['cksnap']: ck_at = {}; probe_only = bool(ckdir)
    if (ck_at or (ckdir and not c['cksnap'])) and ckdir:     # fixed probe pack (CHECKPOINT_SPEC 8): first B sequences of L+1 tokens of the concatenated dev scored streams
        dv = np.concatenate([np.asarray(a_) for a_ in d['dev_scored']])[:B * (L + 1)].reshape(B, L + 1)
        probe = torch.from_numpy(dv.astype(np.int64)).to(dev)
        pp = os.path.join(ckdir, arm + '_probe.pt')
        if not os.path.exists(pp): torch.save(dict(tokens=dv.astype(np.int32), source='dev_scored concat, first B*(L+1) tokens', B=B, L=L), pp)
    def save_ck(sy, labs, done_s):
        for k in labs:
            fn = os.path.join(ckdir, '%s_%gx.pt' % (arm, k)); te = time.time()
            ck = dict(format='cx59-full-v1', arm=arm, mark_x=k, inner_step=sy, global_tokens=sy * R * B * L, cfg=c, code_sha256=code_hash(), git_commit=None,
                      model=m0.state_dict(), outer=dict(gp=[g_.detach().cpu() for g_ in gp], oopt=oopt.state_dict(), R=R, H=H, olr=c['olr'], omom=c['omom']),
                      replicas=[dict(opt=opts[r].state_dict(), lr_step=sy, rng=(rngs[r].get_state() if r > 0 else None), shard=[r * n // R, (r + 1) * n // R] if R > 1 else [0, n],
                                     dec=(locs[r].prox.state_dict() if locs[r].prox is not None else None), popt=(locs[r].popt.state_dict() if locs[r].prox is not None else None),
                                     plr_sched=c['plrs'], loc=loc_state(locs[r], c['abits'])) for r in range(R)],
                      rng=dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(), cuda=(torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)),
                      metrics=dict(curve=list(curve), sync_log=list(sync_log), train_s=round(time.time() - t0 - ev_s, 1), gpu=gpu_info(),
                                   peak_mem_bytes=(int(torch.cuda.max_memory_allocated()) if dev == 'cuda' and torch.cuda.is_available() else 0)),
                      probe=(dict(file=arm + '_probe.pt', **probe_grads(m0, locs, probe[:, :-1].contiguous(), probe[:, 1:].contiguous(), c)) if probe is not None else None),
                      note='replicas share theta_global right after the outer sync (model = replica 0 = every replica); replay/anchor 4-bit wishes stored packed (exact)')
            if c['cksplit']:   # P2: per-replica files first, main file last (main present => all replica files complete)
                for r in range(R):
                    fr_ = fn[:-3] + '_r%d.pt' % r; torch.save(dict(format='cx59-replica-v1', arm=arm, mark_x=k, inner_step=sy, r=r, state=ck['replicas'][r]), fr_ + '.tmp'); os.replace(fr_ + '.tmp', fr_)
                    ck['replicas'][r] = dict(file=os.path.basename(fr_))
            torch.save(ck, fn + '.tmp'); os.replace(fn + '.tmp', fn)
            print(json.dumps(dict(ckpt=fn, bytes=os.path.getsize(fn), save_s=round(time.time() - te, 1))), flush=True)
    s0 = 0
    if c['resume']:
        ck = torch.load(c['resume'], map_location='cpu', weights_only=False)
        C.check_body_resume(ck.get('cfg'), c, cfg)
        for m in models: m.load_state_dict(ck['model'])
        with torch.no_grad():
            for g_, v in zip(gp, ck['outer']['gp']): g_.copy_(v.to(g_.device))
        oopt.load_state_dict(ck['outer']['oopt'])
        for r, rs in enumerate(ck['replicas']):
            if 'file' in rs: rs = torch.load(os.path.join(os.path.dirname(os.path.abspath(c['resume'])), rs['file']), map_location='cpu', weights_only=False)['state']   # cksplit
            opts[r].load_state_dict(rs['opt'])
            if r > 0: rngs[r].set_state(rs['rng'])
            if rs['dec'] is not None: locs[r].prox.load_state_dict(rs['dec']); locs[r].popt.load_state_dict(rs['popt']); C.resume_plr_from_cfg(locs[r].popt, c, 'diloco r%d' % r)
            if locs[r].rb is not None:
                state = rs['loc']
                state['rb'] = C.checked_replay(c, state.get('rb'), len(locs[r].rb), state, 'diloco r%d' % r)
                state.setdefault('rb_maxlen', c['rep'])
            loc_load(locs[r], rs['loc'], dev)
            if R > 1 and c['off59']: park(locs[r], 'cpu', pack=c['off59'] == 2, full=(models[r], opts[r]) if c['off59'] == 2 else None)
        random.setstate(ck['rng']['python']); np.random.set_state(ck['rng']['numpy']); torch.set_rng_state(ck['rng']['torch'])
        if ck['rng']['cuda'] is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all(ck['rng']['cuda'])
        curve, sync_log = ck['metrics']['curve'], ck['metrics']['sync_log']; s0 = ck['inner_step']
        print('RESUMED', c['resume'], 'at inner step', s0, flush=True)
        if c['plr_res'] and c['plr_res'] > 0:   # CX99 (opt-in): override the decoder lr loaded from the checkpoint (plrs const keeps it for the rest of the run)
            for l_ in locs:
                if l_.prox is not None: [g_.__setitem__('lr', c['plr_res']) for g_ in l_.popt.param_groups]
            print('CX99 plr_res: decoder lr set to', c['plr_res'], flush=True)
    if dev == 'cuda' and torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
    diverged = False; info = {}; loss = torch.tensor(0.0)
    replica_steps = [s0] * R
    for sy in syncs:
        if sy <= s0: continue
        if c.get('stop_at') and not c.get('stop_incl') and sy > c['stop_at']: break
        # CX99 stop_incl (opt-in): the check above is BEFORE the sync runs, so a stop_at one step below a mark (CX99 mk_cfg99: stop_at 38024, 8x mark 38025) skips that mark.
        # With stop_incl=1 the run stops AFTER the first sync at or beyond stop_at has been trained and evaluated (and checkpointed).
        for r in range(R):
            m, loc, opt, P, rng, tr_r = models[r], locs[r], opts[r], Ps[r], rngs[r], shards[r]
            if R > 1 and c['off59']: park(loc, dev, full=(m, opt) if c['off59'] == 2 else None)
            for s in range(s0 + 1, sy + 1):
                lr_s = C.body_lr(c['lr'], s, S, wu, c['lrfloor'])
                for group in opt.param_groups:
                    group['lr'] = lr_s
                if c['plrs'] != 'const' and loc.prox is not None:
                    fr = lr_s / c['lr']; pm = fr if c['plrs'] == 'cos' else (min(1.0, s / wu) if c['plrs'] == 'warm' else max(0.1, fr))
                    [g.__setitem__('lr', c['plr'] * pm) for g in loc.popt.param_groups]
                if permutations:
                    ix = permutations[r][(s - 1) * B:s * B] * L
                else:
                    ix = rng.randint(0, len(tr_r) - L - 1, B)
                xy = torch.from_numpy(np.stack([tr_r[i:i + L + 1] for i in ix]).astype(np.int64)).to(dev)
                x, y = xy[:, :-1].contiguous(), xy[:, 1:].contiguous()
                if loc.K == 1 and c['bc'] == 'none':
                    m(x, y); loss = m.last_loss; opt.zero_grad(set_to_none=True); loss.backward(); info = {}
                else:
                    loc.t = s; tot, loss, info = loc.step_loss(x, y); opt.zero_grad(set_to_none=True); tot.backward()
                    loc.apply_body_correction(s)
                # REVIEW_2 #7 (non-finite clip check, same rule as solcore.train): a group whose gradient norm is NaN / inf is not stepped (grads dropped, AdamW skips it); counted in res['clip_nonfinite_skips']
                clip_units = [list(m.parameters())] if c['clip'] == 'global' else P
                _, skipped = C.clip_body_groups(clip_units, c['clipv'], dev)
                if skipped:
                    loc.n_nf_skip = getattr(loc, 'n_nf_skip', 0) + len(skipped)
                    if loc.n_nf_skip <= 5:
                        print('CLIP_NONFINITE', s, skipped, flush=True)
                opt.step()
                if c['mem54'] and loc.prox is not None:
                    pd_ = getattr(loc, 'pl_done', None)
                    if loc.ploss is not None: C.decoder_backward(loc.ploss); pd_ = (pd_ or 0.0) + float(loc.ploss); loc.ploss = None
                    if pd_ is not None:
                        if c['pclip'] > 0: [torch.nn.utils.clip_grad_norm_(q_.parameters(), c['pclip']) for q_ in loc.prox]   # CX99 (opt-in): per-decoder grad-norm clip
                        if c['plog']:   # CX99 readout only: per-step decoder diagnostics (grad norm per decoder BEFORE the step, loss values, sample norms)
                            gn_ = [float('%.5g' % math.sqrt(float(sum((p_.grad.float() ** 2).sum() for p_ in q_.parameters() if p_.grad is not None)))) for q_ in loc.prox]
                            pm_ = [round(float(max(p_.detach().abs().max() for p_ in q_.parameters())), 3) for q_ in loc.prox] if s % 50 == 0 else None
                            rec_ = dict(step=s, loss=float(loss), pd=pd_, gn=gn_, pmax=pm_, plr=loc.popt.param_groups[0]['lr'], ev=[(k_, g__, float('%.6g' % lv_), float('%.6g' % w2_), float('%.6g' % dm_), float('%.6g' % zm_)) for (k_, g__, lv_, w2_, dm_, zm_) in loc.plog_rec])
                            loc.plog_rec = []
                            if c['plog_file']:
                                if not hasattr(loc, '_plf'): loc._plf = open(c['plog_file'], 'a')
                                loc._plf.write(json.dumps(rec_) + '\n')
                                if s % 20 == 0: loc._plf.flush()
                        loc.popt.step(); loc.popt.zero_grad(set_to_none=True); info['ploss'] = pd_; loc.pl_done = None
                elif loc.prox is not None and loc.ploss is not None:
                    loc.popt.zero_grad(set_to_none=True); C.decoder_backward(loc.ploss); loc.popt.step(); info['ploss'] = float(loc.ploss); loc.ploss = None
                replica_steps[r] = s
                if not math.isfinite(float(loss)): diverged = True; break
            if R > 1 and c['off59']: park(loc, 'cpu', pack=c['off59'] == 2, full=(m, opt) if c['off59'] == 2 else None)
            if diverged: break
        if diverged: curve.append(dict(step=s, bpc=float('nan'), diverged=True)); break
        sd = outer_sync(gp, oopt, body) if not c['noouter'] else {}
        if decp is not None and c['dsync'] == 'avg': sd['dec_drift_rel'] = avg_sync(decp, 'cpu' if c['ocpu'] else dev)
        elif decp is not None and R > 1: sd['dec_spread_rel'] = float(sum(sum(float(((pl[i].detach().to(mu.device) - mu) ** 2).sum()) for pl in decp) for i, mu in enumerate(mean_params(decp, 'cpu' if c['ocpu'] else dev))) / R) ** 0.5 / max(1e-30, float(sum(float((mu ** 2).sum()) for mu in mean_params(decp, 'cpu' if c['ocpu'] else dev))) ** 0.5)
        if R > 1 and c['off59'] == 2: park(locs[0], dev, full=(models[0], opts[0]))   # replica 0 (= theta_global) back on the GPU for eval / snapshot / its next round
        sd['step'] = sy; sync_log.append(sd); s0 = sy
        if sy in mark_at:
            te = time.time(); b = C.evaluate(m0, st, nch, L, dev); ev_s += time.time() - te
            if c.get('zdiag'): zdiag99(m0, locs, d, c, dev, sy, mark_at[sy])
            for lab in mark_at[sy]:
                curve.append(dict(x=lab, xa=round(sy * R * B * L / UNIT, 4), step=sy, tokens=sy * R * B * L, bpc=b, train_loss_nats=float(loss), s=round(time.time() - t0 - ev_s, 1), **{k: v for k, v in info.items() if k == 'ploss'}))
                if locs[0].wd: curve[-1]['wish_cos'] = [l.wd[-1] for l in locs if l.wd]
                if c['dlog'] and any(l.dcs for l in locs):
                    kk = sorted(set().union(*[set(l.dcs) for l in locs]))
                    curve[-1]['dcos'] = [round(float(np.mean([v for l in locs for v in l.dcs.get(k, [])] or [float('nan')])), 4) for k in kk]
                    curve[-1]['dloss'] = [round(float(np.mean([v for l in locs for v in l.dl.get(k, [])] or [float('nan')])), 5) for k in kk]
                    curve[-1]['dcos_top'] = [round(float(np.mean([v for l in locs for v in l.dct.get(k, [])] or [float('nan')])), 4) for k in kk]
                curve[-1]['sync'] = {k: round(v, 6) if isinstance(v, float) else v for k, v in sd.items()}; curve[-1]['gpu'] = gpu_info()
                if dev == 'cuda' and torch.cuda.is_available(): curve[-1]['peak_mem_bytes'] = int(torch.cuda.max_memory_allocated())
                print(json.dumps(curve[-1]), flush=True)
            for l in locs: l.dl, l.dcs, l.dct = {}, {}, {}
        if sy in ck_at and ckdir: save_ck(sy, ck_at[sy], sy)
        if c.get('stop_at') and c.get('stop_incl') and sy >= c['stop_at']: break   # CX99 stop_incl: stop after this sync's eval/checkpoint
    if not c['cksnap'] and ckdir and probe is not None and not diverged:   # probe-only arms: final probe gradients (true BP wishes at all cuts + decoder predictions) go into the probe pack
        pp = os.path.join(ckdir, arm + '_probe.pt'); pk = torch.load(pp, map_location='cpu', weights_only=False) if os.path.exists(pp) else {}
        pk['final'] = dict(inner_step=s0, **probe_grads(m0, locs, probe[:, :-1].contiguous(), probe[:, 1:].contiguous(), c))
        torch.save(pk, pp + '.tmp'); os.replace(pp + '.tmp', pp)
    if out and 1.0 in [float(f) for f in c['snap']]:
        torch.save({k: v.detach().cpu() for k, v in m0.state_dict().items()}, out[:-5] + '_snap1.00.pt')
    _ac = [dict(trace=l.ac['trace'], sig=l.ac['sig'], n_anc_steps=l.n_anc_steps, n_rep_steps=l.ac['nrep'], r0=l.ac['r0']) for l in locs] if c.get('actl') else None   # CX78
    completed = sum(replica_steps)
    uniform_steps = replica_steps[0] if len(set(replica_steps)) == 1 else None
    res = dict(cfg=c, groups=locs[0].G, params=npar, params_no_emb=npar - nemb, R=R, H=H, inner_steps_per_replica=uniform_steps, outer_syncs=len(sync_log),
               tokens=completed * B * L, tokens_per_replica=uniform_steps * B * L if uniform_steps is not None else None, steps=completed, curve=curve, final_bpc=curve[-1]['bpc'] if curve else float('nan'), sync_log=sync_log,
               wish_cos=[l.wd for l in locs], anc_frac_steps=float(np.mean([l.n_anc_steps / max(1, count) for l, count in zip(locs, replica_steps)])),
               decoder_params=(sum(p.numel() for p in locs[0].prox.parameters()) if locs[0].prox is not None else 0),
               train_s=round(time.time() - t0 - ev_s, 1), wall_s=round(time.time() - t0, 1),
               peak_mem_bytes=(int(torch.cuda.max_memory_allocated()) if dev == 'cuda' and torch.cuda.is_available() else 0))
    if completed != S * R:
        res.update(planned_steps=S * R, planned_tokens=S * R * B * L, replica_steps=replica_steps)
    if _ac: res['actl'] = _ac
    _nfs = sum(getattr(l_, 'n_nf_skip', 0) for l_ in locs)
    if _nfs: res['clip_nonfinite_skips'] = _nfs   # REVIEW_2 #7 (key only present when it happened)
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out + '.tmp', 'w') as stream:
            json.dump(res, stream, indent=1, default=str)
        os.replace(out + '.tmp', out)
    return res
