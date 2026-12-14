"""Anticipated Feedback training and local updates.
DEF and DEF_NET are the single-process and network defaults respectively.
See core/README.md for the training entry points and configuration overlays.
"""
import sys, os, math, json, time, numpy as np, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cx16
from torch.utils.checkpoint import checkpoint
import steerlib as SL
from model import Transformer, ModelArgs
from model import apply_rotary_emb, repeat_kv

DEF = dict(lr=0.01, dim=64, nl=5, bx=5.0, unit=336384, B=16, L=128, seed=100, device='cpu', threads=1,
           K=1, cuts=None, teacher='none', lw=1.0, fd=0.0, bc='none', bw=1.0, bc_only=False, clip='global',
           diag=[], evals='marks', split='dev', guard='', share=False, kill=None, evalfr=[], snap=[], proxy='none', ptaps=4, pdim=32, plr=1e-3, pdist=1.0, anc=0, astale=0, bpfin=0.0, pcond=0, pcz=0, sk=0, skf=0.0, skmode='tok', skbits=4, sdiag=0, sdrad=0, wperp=None, cs='none', csb=0.9, mg=0, mgdim=0, mgw=0.3, mgfit=0, mgwarm=0, skevery=1, csfloor=0.0, mgsync=1000, mgbits=4, clipv=1.0, e2b=0, qdt=0, qdtm='rtn', qdtrot=0, qdto=0, qdtr=0, qdtrb=8, qdtrm='rand', qdtre=100, qdtr0=20, ancg=None, pdimg=None, athr=0.0, amin=5, amax=40, abits=4, aw=1.0, adelay=1, pnorm='raw', worc=False, wdiag=[], bc_r=0, sbd_ema=0.0, oja_lr=0.01, sbd_ent=0.0, pt_w=0.0, pt_lags=[1], pt_groups='mid', ls=0.0, pt_head='ro', binj=0, mem54=0, rep=0, repk=1, repw=1.0, plrs='const', dlog=1, rlog=0, embdet=0, orcg=[], repg=None, repe=1, abody=0.0, ajit=None, ajitg=None, adj=0, ajln=None, kmax=0, kthr=0, perm=0, wu=0, lrfloor=0.0, ck=[], ckdir=None, resume=None, steplog=0, probe=4, ancs=None, repoff=0, plr2=None, e1=0, e1b=0.0, e1g=1.0, e0diag=0, e2=0, e2bits=4, e3=0, e3n=3, e3w=1.0, e4=0, e4lo=0.5, e1x0=0.0, pdeep=None, steer=None, reseed=0, rfd=0, rfdfix=0, syncrb=0, bqfix=0, dlog0=0, abr=0, anc_lrm=1.0, pred_lrm=1.0, rfde=1e-3, rrows=0, rrr=0, rlen=0, pwin=0, pnoattn=0, rrsel='rr', rslot='rand', e1once=0, e4x0=0.0, q71=0, q71m='rtn', q71rot=0, q71st=None, actl='', aklev=[10, 14, 20, 28, 40], arlev=[2, 4], acdw=500, acwarm=0.1, aclo=0.05, achi=0.15, achor=0, acsig='ratio', pattach=None, gd_ckx=0.5, gd_keep=3, gd_chk=0.05, gd_win=1.0, gd_warm=1.0, gd_beta=0.99, gd_rel=0.03, gd_rms=10.0, gd_safe='auto', gd_max=2, gd_depth=0, init_from=None, lr_hold=0, gd_events=None, gd_warm_rel=0.25, gd_warm_jump=10.0, gd_alog=10.0, gd_base='median', gd_noise=6.0, gd_confirm=2, gd_hold=0.1, gd_soft_esc=0.7, gd_body=0, kswitch=0, kwarm=0, attprobe=0, abr_corr=0, abr_emb=0, zdiag=0, cutnorm=0, cutnormK=0, cutnormt=1.0, qknorm=0)

NET_KEYS = ['B', 'K', 'L', 'abits', 'abody', 'adelay', 'adj', 'ajit', 'ajitg', 'ajln', 'amax', 'amin', 'anc', 'ancg', 'astale', 'athr', 'aw', 'bc', 'bc_only', 'bc_r', 'binj', 'bpfin', 'bw', 'bx', 'clip', 'cuts', 'device', 'diag', 'dim', 'dlog', 'embdet', 'evalfr', 'evals', 'fd', 'guard', 'kill', 'kmax', 'kthr', 'lr', 'ls', 'lw', 'mem54', 'nl', 'oja_lr', 'orcg', 'pcond', 'pdim', 'pdimg', 'pdist', 'plr', 'plrs', 'pnoattn', 'pnorm', 'proxy', 'pt_groups', 'pt_head', 'pt_lags', 'pt_w', 'ptaps', 'pwin', 'rep', 'repe', 'repg', 'repk', 'repw', 'rfd', 'rfde', 'rlen', 'rlog', 'rrows', 'rrr', 'rrsel', 'rslot', 'sbd_ema', 'sbd_ent', 'seed', 'share', 'snap', 'split', 'teacher', 'threads', 'unit', 'wdiag', 'worc']   # = CX68 cx55core (6ffd7e8c) DEF keys
DEF_NET = {k_: DEF[k_] for k_ in NET_KEYS}   # network trainer defaults (solnet): adding single-process keys here would trip its F55 guards / change wu
DEF['stage_predict_after'] = 0

def resolve_wperp(c):
    """Project learned AF predictions by default. Raw feedback and BP stay unchanged."""
    if c.get('wperp') is None:
        c['wperp'] = int(c.get('bc') == 'top' and c.get('proxy', 'none') != 'none'
                         and not c.get('af_raw'))
    if c['wperp'] not in (0, 1, 2):
        raise ValueError('wperp must be 0, 1 or 2')


def resolve_local_config(cfg):
    """Expand shared trainer defaults, including delivery options implied by ABR."""
    reject_archived_settings(cfg)
    resolved = dict(DEF, **cfg)
    resolve_raw(cfg, resolved)
    resolve_wperp(resolved)
    resolve_abr(cfg, resolved)
    if resolved['abr'] and resolved['adelay'] > 0:
        resolved['bqfix'] = 1 if resolved.get('af_raw') else cfg.get('bqfix', 1)
    return resolved


def require_llama(cfg):
    arch = cfg.get('arch', 'llama')
    if arch == 'gpt2':
        raise ValueError("The GPT-2 body is archived on exp/gpt2-body. Use that branch for GPT-2 configs and checkpoints.")
    if arch != 'llama':
        raise ValueError(f"Unknown transformer body {arch!r}. The supported architecture is 'llama'.")


def reject_archived_settings(cfg):
    require_llama(cfg)
    if cfg.get('pcond') or cfg.get('pcz') or (cfg.get('pattach') or {}).get('pcond'):
        raise ValueError('Self-View has been archived on exp/selfview')
    archived = {
        'sk-residual': ('sk', 'skf', 'skevery', 'skmode', 'skbits'),
        'cs-confidence': ('cs', 'csb', 'csfloor'),
        'mg-proxy': tuple(key for key in DEF if key.startswith('mg')),
        'e2b': ('e2b',),
    }
    for branch, keys in archived.items():
        for key in keys:
            if key in cfg and cfg[key] != DEF[key]:
                raise ValueError(f'{key} has been archived on exp/{branch}')



def resolve_raw(cfg, c):
    """AF-Raw has real anchors but no learned decoder, replay or second correction."""
    if cfg.get('af_raw', 0) not in (0, 1):
        raise ValueError('af_raw must be 0 or 1')
    if not cfg.get('af_raw'):
        return False
    interval = cfg.get('anc', 10)
    if type(interval) is not int or interval < 1 or c['adelay'] not in (0, 1):
        raise ValueError('AF-Raw requires positive integer anc and adelay=0 or 1')
    if not c.get('cuts') and (c.get('K') or 1) < 2:
        raise ValueError('AF-Raw requires at least two layer groups')
    for key in ('binj', 'abody', 'ancg', 'adj', 'astale', 'wperp', 'pffn', 'actl',
                'dcos', 'orcg', 'ajit', 'ajitg', 'athr', 'e0diag', 'pdeep', 'pattach'):
        if c.get(key):
            raise ValueError(f'AF-Raw does not support {key}')
    if c.get('ckpt'):
        c['ckpt'] = dict(c['ckpt'], split_rb=0)
    c.update(proxy='none', bc='top', bc_only=True, anc=interval, rep=0, repk=0,
             rrr=0, pdist=0, e1=0, e1once=0, abr=1, abr_corr=1, abr_emb=1,
             syncrb=0, rfd=0, mem54=0)
    return True


def resolve_abr(cfg, resolved):
    if resolved.get('af_raw'):
        return resolved
    resolved['abr'] = cfg.get('abr', 'auto')
    if resolved['abr'] == 'auto':
        has_cuts = bool(resolved['cuts']) or resolved['K'] > 1
        immediate_anchor = (resolved['adelay'] == 0 and resolved['anc'] > 0
                            and resolved['bc'] == 'top' and resolved['proxy'] != 'none')
        resolved['abr'] = int(has_cuts and immediate_anchor)
    if resolved['abr']:
        resolved['abr_corr'] = cfg.get('abr_corr', 1)
        resolved['abr_emb'] = cfg.get('abr_emb', 1)
    return resolved


def decoder_feedback(predicted_top, top_gradient, cut, create_graph=False):
    return torch.autograd.grad((predicted_top * top_gradient).sum(), cut,
                               retain_graph=True, create_graph=create_graph)[0]


def anchor_fit_loss(predicted, target):
    return ((predicted - target) ** 2).sum() / (target ** 2).sum()


def body_feedback_loss(output, feedback, weight):
    return weight * (output * feedback).sum()


def anchor_prediction(prediction, correct_on_delivery):
    return prediction if correct_on_delivery else torch.zeros_like(prediction)


def delayed_feedback(target, applied_prediction):
    return target if applied_prediction is None else (target - applied_prediction).detach()


def delayed_body_loss(model, group, saved_input, tokens, feedback, fc, fs, weight, *, actckpt=False):
    # A correction revisits the entire anchor batch. Checkpoint each layer so
    # its intermediates can be released without changing the batch reduction.
    hidden = model.tok_embeddings(tokens) if tokens is not None else saved_input
    for layer in group:
        block = model.layers[layer]
        hidden = checkpoint(block, hidden, fc, fs, use_reentrant=False) if actckpt else block(hidden, fc, fs)
    return body_feedback_loss(hidden, feedback, weight)


def groups_of(nl, K, cuts):
    if cuts: c = [0] + list(cuts) + [nl]
    else: c = [round(i * nl / K) for i in range(K + 1)]
    return [list(range(c[i], c[i + 1])) for i in range(len(c) - 1)]

def stage_boundaries(c):
    stages = c.get('stages') or 4
    count = len(stages) if isinstance(stages, (list, tuple)) else int(stages)
    return sorted({round(i * c['nl'] / count) for i in range(1, count)} - {0, c['nl']})


def single_layout_error(c):
    if c.get('allow_intra_gpu_decoders'):
        return None
    cuts = c.get('cuts') or [round(i * c['nl'] / c['K']) for i in range(1, c['K'])]
    boundaries = stage_boundaries(c)
    if list(cuts) != sorted(set(cuts)) or any(cut not in boundaries for cut in cuts):
        return (f"LAYOUT REFUSED (single-process, F96): requested cuts {cuts} must be "
                f"distinct, ordered GPU boundaries from {boundaries}. "
                "Set allow_intra_gpu_decoders to reproduce an intra-GPU experiment.")
    return None


def clip_body_groups(units, max_norm, device):
    # PyTorch returns a CPU scalar for groups that have no gradients.
    norms = torch.stack([torch.nn.utils.clip_grad_norm_(group, max_norm).to(device)
                         for group in units])
    skipped = [i for i, finite in enumerate(norms.isfinite().tolist()) if not finite]
    for i in skipped:
        for param in units[i]:
            param.grad = None
    return norms, skipped


def auto_rfdfix(c, who='solcore'):
    """REVIEW_2 #1 (MED, 9 Dec 2026): rfdfix is off in the code defaults, so a config with bf16 autocast (amp / amp54) + rfd without rfdfix silently trained the decoder on a broken gradient
    (rfd_loss vs the exact grad: cos .46 mode 1, .05 mode 2, 19x norm). Now amp + rfd without an explicit rfdfix enables rfdfix with a warning. fp32 (no autocast) is untouched = bit-identical.
    An explicit rfdfix: 0 together with amp is also overridden (the unfixed path is only for reproducing CX64..CX98 numbers: set `allow_rfd_nofix: true`). Uses cfg.get only (DEF_NET must not get new keys)."""
    if not c.get('rfd') or c.get('rfdfix'): return False
    on = bool(c.get('amp') or c.get('amp54'))
    try: on = on or bool(torch.is_autocast_enabled('cuda'))
    except TypeError:
        try: on = on or bool(torch.is_autocast_enabled())
        except Exception: pass
    except Exception: pass
    if not on or c.get('allow_rfd_nofix'): return False
    import sys as _s; _s.stderr.write('WARNING (REVIEW_2 #1, %s): rfd=%r with bf16 autocast and rfdfix=0 gives a broken decoder gradient (cos .05-.46): enabling rfdfix=1 (set allow_rfd_nofix: true to keep the old behaviour)\n' % (who, c.get('rfd'))); _s.stderr.flush()
    c['rfdfix'] = 1
    return True

def net_default_K(user_cfg, P):
    """core F76: number of groups of the NETWORK trainer when the config does not give K / cuts: one group per pipeline stage (decoders only at GPU / machine
    boundaries; backprop inside a stage is exact). A config that lists `stages` (groups per stage) without K gets K = sum(stages) (and is then caught by net_layout_error
    unless allow_intra_gpu_decoders). Returns None when K or cuts are explicit (nothing to default)."""
    if user_cfg.get('K') is not None or user_cfg.get('cuts'): return None
    return int(sum(user_cfg['stages'])) if user_cfg.get('stages') else int(P)
def net_layout_error(c, P):
    """core F76 guard: more groups than pipeline stages = decoders between layers that sit on the SAME GPU. Refused unless allow_intra_gpu_decoders is true
    (only to reproduce old experiments: v1 K=nl, CX87 [12,12], ...). Returns an error text or None."""
    K = len(groups_of(c['nl'], c['K'], c['cuts']))
    if K > P and not c.get('allow_intra_gpu_decoders'):
        return ('LAYOUT REFUSED: %d groups on %d pipeline stages = %d decoders between layers on the same GPU. Decoders belong only at GPU / machine boundaries: '
                'leave K out (K = number of stages) or set allow_intra_gpu_decoders: true to reproduce an old experiment.' % (K, P, K - P))
    return None

def ro_logits(m, h):          # read-only copy of final norm + readout (no grad to norm.weight / output.weight)
    n = m.norm; hn = n._norm(h.float()).type_as(h) * n.weight.detach()
    return F.linear(hn, m.output.weight.detach())

class Proxy(torch.nn.Module):
    """residual proxy p(z) = z + q(z), q zero-initialised (identity at init)"""
    def __init__(s, kind, d, taps, dp, L, cond=0, pwin=0, pnoattn=0, pcz=0):
        super().__init__(); s.kind = kind
        if cond or pcz:
            raise ValueError('Self-View has been archived on exp/selfview')
        if kind == 'lin': s.A = torch.nn.Parameter(torch.zeros(d, d))
        elif kind == 'conv': s.A = torch.nn.Parameter(torch.zeros(taps, d, d))
        elif kind == 'tf':
            from model import TransformerBlock
            s.win = torch.nn.Linear(d, dp, bias=False); s.blk = TransformerBlock(0, ModelArgs(dim=dp, n_layers=1, n_heads=max(1, dp // 16), n_kv_heads=max(1, dp // 32), multiple_of=4, max_seq_len=L, dropout=0.0))
            # A wider body has different rotary frequencies. Keep proxy geometry
            # independent and leave the original, equal-width path untouched.
            from model import precompute_freqs_cis
            pc, ps = precompute_freqs_cis(s.blk.attention.head_dim, L)
            s.register_buffer('proxy_cos', pc, persistent=False)
            s.register_buffer('proxy_sin', ps, persistent=False)
            s.wout = torch.nn.Linear(dp, d, bias=False); torch.nn.init.zeros_(s.wout.weight)
            s.blk.attention.register_buffer('mask', torch.triu(torch.full((1, 1, L, L), float('-inf')), diagonal=1))
            s.blk.attention.flash = False   # math attention: the anchor loss needs a double backward through the proxy (fused SDPA kernels have none)
            if pwin: import types; s.blk.attention.pwin = pwin; s.blk.attention.forward = types.MethodType(win_attn, s.blk.attention)   # CX64
            if pnoattn: s.blk.attention.forward = lambda x, fc, fs: torch.zeros_like(x)   # CX64: MLP-only decoder
        else: raise ValueError(kind)
    def forward(s, z, fc, fs, hin=None):
        if s.kind == 'lin': return z + z @ s.A
        if s.kind == 'conv':
            q = z @ s.A[0]
            for k in range(1, s.A.shape[0]): q = q + F.pad(z[:, :-k], (0, 0, k, 0)) @ s.A[k]
            return z + q
        if fc.shape[-1] != s.proxy_cos.shape[-1]:
            fc, fs = s.proxy_cos[:z.size(1)], s.proxy_sin[:z.size(1)]
        u = s.win(z)
        h_ = s.blk(u, fc, fs)
        for b2 in getattr(s, 'blk2', ()): h_ = b2(h_, fc, fs)   # CX82 A10 opt-in extra decoder blocks (absent = unchanged)
        out_ = z + s.wout(h_)
        if hasattr(s, 'wide'): out_ = out_ + s.wide['wout'](s.wide['blk'](s.wide['win'](z), fc, fs))   # CX82 A12 parallel wide decoder branch (wout zero at attach)
        return out_

def add_deep(loc, c):   # CX82 A10: pdeep = {"cuts": [0,1,2], "extra": 1}; attach extra proxy blocks (identity at init: zero attention.wo and ff.w2) to the listed cuts, AFTER the resume load
    pd = c.get('pdeep')
    if not pd or loc.prox is None: return
    if any(hasattr(loc.prox[g], 'blk2') for g in pd['cuts']): return   # already attached (resumed from a pdeep snapshot)
    from model import TransformerBlock as _TB
    new = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(c['seed'] + 8282)
        for g in pd['cuts']:
            P_ = loc.prox[g]; dp = P_.win.weight.shape[0]; dt = P_.win.weight.dtype; dev = P_.win.weight.device
            b2s = torch.nn.ModuleList([_TB(0, ModelArgs(dim=dp, n_layers=1, n_heads=max(1, dp // 16), n_kv_heads=max(1, dp // 32), multiple_of=4, max_seq_len=c['L'], dropout=0.0)) for _ in range(int(pd.get('extra', 1)))])
            for b2 in b2s:
                torch.nn.init.zeros_(b2.attention.wo.weight); torch.nn.init.zeros_(b2.feed_forward.w2.weight)
                b2.attention.register_buffer('mask', torch.triu(torch.full((1, 1, c['L'], c['L']), float('-inf')), diagonal=1)); b2.attention.flash = False
            P_.blk2 = b2s.to(dev, dt); new += list(P_.blk2.parameters())
    loc.popt.add_param_group({'params': new})

def add_attach(loc, c):   # CX82 A12: pattach = {"wide": 320}. Attached AFTER the resume load; new weights zero-init so the decoder output is unchanged at attach.
    pa = c.get('pattach')
    if not pa or loc.prox is None: return
    new = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(c['seed'] + 8383)
        for P_ in loc.prox:
            d = P_.win.weight.shape[1]; dt = P_.win.weight.dtype; dev = P_.win.weight.device
            if pa.get('wide') and not hasattr(P_, 'wide'):
                from model import TransformerBlock as _TB
                W = int(pa['wide'])
                P_.wide = torch.nn.ModuleDict({
                    'win': torch.nn.Linear(d, W, bias=False),
                    'blk': _TB(0, ModelArgs(dim=W, n_layers=1, n_heads=max(1, W // 16), n_kv_heads=max(1, W // 32), multiple_of=4, max_seq_len=c['L'], dropout=0.0)),
                    'wout': torch.nn.Linear(W, d, bias=False)})
                P_.wide['blk'].attention.register_buffer('mask', torch.triu(torch.full((1, 1, c['L'], c['L']), float('-inf')), diagonal=1)); P_.wide['blk'].attention.flash = False
                P_.wide = P_.wide.to(dev, dt)
                torch.nn.init.zeros_(P_.wide['wout'].weight)
                new += list(P_.wide.parameters())
    if new: loc.popt.add_param_group({'params': new})

def win_attn(self, x, fc, fs):
    """CX64 pwin: causal sliding-window attention (each token sees the last pwin tokens incl. itself), chunked so memory/compute is T x 2w
    instead of T x T; plain ops only -> double-backward capable. T <= w falls back to the module's normal path (exact full attention)."""
    from model import apply_rotary_emb, repeat_kv
    B, T, _ = x.shape; w = self.pwin; H, hd = self.n_local_heads, self.head_dim
    q, k, v = self.wq(x).view(B, T, H, hd), self.wk(x).view(B, T, self.n_local_kv_heads, hd), self.wv(x).view(B, T, self.n_local_kv_heads, hd)
    q, k = apply_rotary_emb(q, k, fc, fs); k, v = repeat_kv(k, self.n_rep), repeat_kv(v, self.n_rep)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    P = (-T) % w; n = (T + P) // w
    if P: q, k, v = [F.pad(t, (0, 0, 0, P)) for t in (q, k, v)]
    q, k, v = q.view(B, H, n, w, hd), k.view(B, H, n, w, hd), v.view(B, H, n, w, hd)
    kk = torch.cat([F.pad(k, (0, 0, 0, 0, 1, 0))[:, :, :n], k], 3); vv = torch.cat([F.pad(v, (0, 0, 0, 0, 1, 0))[:, :, :n], v], 3)
    i = torch.arange(w, device=x.device).view(w, 1); j = torch.arange(2 * w, device=x.device).view(1, 2 * w) - w
    ok = ((j <= i) & (j > i - w)).unsqueeze(0).repeat(n, 1, 1); ok[0, :, :w] = False
    sc = torch.matmul(q, kk.transpose(-1, -2)) / math.sqrt(hd); sc = sc.masked_fill(~ok, float('-inf'))
    o = torch.matmul(F.softmax(sc.float(), -1).type_as(q), vv).view(B, H, n * w, hd)[:, :, :T]
    return self.wo(o.transpose(1, 2).contiguous().view(B, T, -1))

def _hf32(hi):   # REVIEW fix 4: hi may be None or a tensor
    if hi is None: return None
    return hi.float() if torch.is_tensor(hi) else hi
def _hcat(hi):
    if hi is None: return None
    return torch.cat([hi, hi], 0) if torch.is_tensor(hi) else hi
def replay_free_resume(c, why):   # spike probe 10 Dec 2026: an empty replay buffer after resume refits the decoders on 1-2 anchor items for ~rep*anc steps
    """Refuse a resume that would start the decoders with an EMPTY replay buffer, unless cfg allow_replay_free_resume; then warn loudly."""
    if not c.get('allow_replay_free_resume'):
        raise RuntimeError('refusing replay-free resume: %s (set allow_replay_free_resume: 1 to resume anyway)' % why)
    sys.stderr.write('WARNING: RESUMING WITHOUT THE REPLAY BUFFER (%s)\n' % why); sys.stderr.flush()
    print(json.dumps(dict(REPLAY_FREE_RESUME_WARNING=why)), flush=True)

def checked_replay(c, queues, count, state, who):
    """An issued delayed anchor may still be in flight. Only delivered items count."""
    arrivals = state.get('last_arr') or [0] * count
    if not c.get('adelay') and c.get('syncrb'):
        arrivals = state.get('last_anc') or [0] * count
    if queues is None or len(queues) != count:
        replay_free_resume(c, f'{who}: missing replay queues')
        return [[] for _ in range(count)]
    empty = [g for g, q in enumerate(queues) if not q and arrivals[g]]
    if empty:
        replay_free_resume(c, f'{who}: empty replay after delivery at cuts {empty}')
    return queues


def resume_plr_from_cfg(popt, c, who):   # spike probe 10 Dec 2026: popt.load_state_dict restores the checkpoint's decoder lr; the cfg plr must win
    """Constant decoder-lr schedules only (scheduled plrs / plr2 / plr_res set the lr themselves)."""
    if popt is None or c.get('plrs', 'const') != 'const' or c.get('plr2') or c.get('plr_res'): return
    for g_ in popt.param_groups:
        if g_['lr'] != c['plr']: print(json.dumps(dict(who=who, PLR_FROM_CFG=c['plr'], plr_in_ckpt=g_['lr'])), flush=True)
        g_['lr'] = c['plr']

def _exact_decoder_fit(prox, z, dt, target, hi, fc, fs, weight):
    """Rare FD fallback. Bound double-backward memory to a single sequence."""
    params = [p for p in prox.parameters() if p.requires_grad]
    total = [torch.zeros_like(p) for p in params]
    denom = target.square().sum().clamp_min(1e-30)
    value = z.new_zeros(())
    attn = prox.blk.attention
    attentions = [attn] + [block.attention for block in getattr(prox, 'blk2', ())]
    flags = [a.flash for a in attentions]
    for a in attentions:
        a.flash = False
    try:
        with torch.enable_grad(), torch.autocast(z.device.type, enabled=False):
            for i in range(len(z)):
                sl = slice(i, i + 1)
                x = z[sl].detach().requires_grad_(True)
                h = hi[sl] if torch.is_tensor(hi) else hi
                pred = decoder_feedback(prox(x, fc, fs, h), dt[sl], x, create_graph=True)
                loss = weight * (pred - target[sl]).square().sum() / denom
                value += loss.detach()
                for acc, grad in zip(total, torch.autograd.grad(loss, params, allow_unused=True)):
                    if grad is not None:
                        acc.add_(grad)
            # Preserve the caller's loss weighting and accumulated replay gradients.
            surrogate = sum((p * g).sum() for p, g in zip(params, total))
            return surrogate - surrogate.detach() + value, float(value)
    finally:
        for a, flag in zip(attentions, flags):
            a.flash = flag


def decoder_backward(loss):
    """Accumulate decoder parameter gradients outside the trainer's BF16 context.

    The two finite-difference branches almost cancel. Even with FP32 forwards,
    autocasting the backward matmuls can round away their difference.
    """
    with torch.autocast(loss.device.type, enabled=False):
        loss.backward()


def rfd_loss(prox, z, dt, wq, hi, fc, fs, eps, wgt, mode=1, fix=0, tok=0):
    """CX64 rfd: surrogate whose parameter gradient equals grad_theta of wgt*||J^T dt - wq||^2/||wq||^2 (J = dprox/dz at z) WITHOUT a double backward.
    Identity: grad = 2 wgt/||wq||^2 * d/dtheta <dt, J r>, r = J^T dt - wq frozen; <dt, J r> ~ <dt, q(z+e r) - q(z-e r)>/(2e) (central, mode 1) or
    <dt, q(z+e r) - q(z)>/e (one-sided, mode 2; reuses the forward at z). q = decoder minus identity. FD pass in fp32 (autocast off), fused SDPA allowed.
    Returns (surrogate with value == loss, loss float)."""
    fl = prox.blk.attention.flash; prox.blk.attention.flash = True
    zz = z.detach().requires_grad_(True)
    if fix and mode == 2:   # core F82 / CX99 `rfdfix` (opt-in; core configs set it): mode 2 reused a forward at z taken under the OUTER bf16 autocast (qz carries bf16 rounding noise, 4e-3 relative) and subtracted it from an fp32 forward at z+e*r -> FD gradient cos .1-.4 vs double backward. Fix: the forward at z (qz, and the wd built from it) in fp32, autocast off.
        with torch.autocast(z.device.type, enabled=False):
            zz = z.detach().float().requires_grad_(True); hif = _hf32(hi); dtf = dt.float()
            qz = prox(zz, fc, fs, hif) - zz
            wd = dtf + torch.autograd.grad((qz * dtf).sum(), zz, retain_graph=True)[0]
    else:
        qz = prox(zz, fc, fs, hi) - zz if mode == 2 else None
    if mode == 2 and not fix: wd = dt + torch.autograd.grad((qz * dt).sum(), zz, retain_graph=True)[0]
    elif mode == 2: pass
    elif fix:   # REVIEW fix 4: rfdfix for mode 1 too: the exact wish J^T dt at z in fp32 with autocast off (was under the outer bf16 autocast)
        with torch.enable_grad(), torch.autocast(z.device.type, enabled=False):
            zz32 = z.detach().float().requires_grad_(True); wd = torch.autograd.grad((prox(zz32, fc, fs, _hf32(hi)) * dt.float()).sum(), zz32)[0]
    else:
        with torch.enable_grad(): wd = torch.autograd.grad((prox(zz, fc, fs, hi) * dt).sum(), zz)[0]
    up = lambda t: t.float() if t.dtype in (torch.float16, torch.bfloat16) else t   # bf16/fp16 -> fp32 for the FD pass; fp32/fp64 unchanged
    wd = up(wd.detach()); wqf = up(wq); r = wd - wqf; den = (wqf ** 2).sum().clamp_min(1e-30); la = float(wgt * (r ** 2).sum() / den)
    z32, dt32 = up(z.detach()), up(dt); e = eps * float(z32.norm()) / max(float(r.norm()), 1e-30)
    if tok:   # rfdtok (10 Dec 2026, AF-124M spike probe): the global step above lets ONE token whose residual dominates ||r|| move by up to eps*||z|| (all tokens' norm),
        # i.e. far beyond eps*||z_t|| -> the finite difference leaves the linear regime exactly on the high-error rows that dominate the decoder gradient (real items: cos .09-.39 vs exact).
        # Cap the step so every token moves by at most eps * its own norm.
        zt = z32.norm(dim=-1); rt = r.norm(dim=-1)
        # A zero row would divide by zero. Near-zero rows can shrink the
        # shared step below fp32 resolution even for unrelated tokens.
        global_e = e
        ratios = torch.where(zt < 1e-6 * math.sqrt(z32.shape[-1]), 0., zt / rt.clamp_min(1e-30))
        e = min(e, eps * float(ratios.min()))
        if e <= 0 or e < global_e * 1e-5:
            prox.blk.attention.flash = fl
            del qz, zz
            return _exact_decoder_fit(prox, z32, dt32, wqf, _hf32(hi), fc, fs, wgt)
    with torch.autocast(z.device.type if fix else 'cuda', enabled=False):
        hfd = _hf32(hi) if fix else hi   # REVIEW fix 4: the FD forwards see the fp32 hi under rfdfix
        if mode == 2:
            zp = z32 + e * r; S = ((prox(zp, fc, fs, hfd) - zp) * dt32).sum() - (up(qz) * dt32).sum(); S = S / e
        else:
            zc = torch.cat([z32 + e * r, z32 - e * r], 0); hh = (_hcat(hfd) if fix else (torch.cat([hi, hi], 0) if hi is not None else None))
            qc = prox(zc, fc, fs, hh) - zc; B = z.shape[0]; S = ((qc[:B] - qc[B:]) * dt32).sum() / (2 * e)
        S = 2 * wgt * S / den
    prox.blk.attention.flash = fl
    return S - S.detach() + la, la

def mq(x, bits, mode='rtn', gen=None, R=None):
    """CX71 message quantiser (quantise -> dequantise, same dtype). per-token (last dim) absmax scale; bits 16 = bf16 cast; 'f8' = fp8 e4m3 per-token scale;
    1 = sign x mean|x| per token; b>=2 = 2^b uniform levels on [-a, a] (as quant). R: orthogonal rotation applied before / undone after."""
    if not bits: return x
    dt = x.dtype; v = x.float()
    if R is not None: v = v @ R
    if bits == 16: q = v.to(torch.bfloat16).float()
    elif bits == 'f8':
        a = v.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 448.0; q = (v / a).to(torch.float8_e4m3fn).float() * a
    elif bits == 1:
        q = torch.sign(v) * v.abs().mean(-1, keepdim=True)
    else:
        a = v.abs().amax(-1, keepdim=True).clamp_min(1e-30); n = 2 ** int(bits) - 1; u = (v + a) / (2 * a) * n; lo = u.floor()
        if mode == 'sr': up = (torch.rand(u.shape, generator=gen, device=u.device) < (u - lo)).float()
        else: up = ((u - lo) >= 0.5).float()
        q = (lo + up) / n * 2 * a - a
    if R is not None: q = q @ R.T
    return q.to(dt)
def quant(w, bits, gen):
    """per-token absmax uniform 2^bits levels on [-a, a], stochastic rounding (unbiased); returns tensor"""
    a = w.abs().amax(-1, keepdim=True).clamp_min(1e-30); n = 2 ** bits - 1; u = (w + a) / (2 * a) * n
    lo = u.floor(); r = torch.rand(u.shape, generator=gen, device=u.device, dtype=u.dtype)
    return (lo + (r < (u - lo)).to(u.dtype)) / n * 2 * a - a

def _topfrac(e, k):   # share of the energy e (last dim) captured by the k largest entries
    return float(e.topk(k, -1).values.sum() / e.sum().clamp_min(1e-30)) if e.dim() == 1 else float((e.topk(k, -1).values.sum(-1) / e.sum(-1).clamp_min(1e-30)).mean())

def wperp_project(d, h, eps=1e-12):
    """CX93c fix of CX96/CX99 `wperp`: per-token removal of the component of the wish d along the group output h, computed in fp32 with a safe eps
    (and tokens whose ||h||^2 <= eps are left unchanged), so tiny / zero h (init, padding) cannot blow up the coefficient; cast back to d's dtype."""
    dt = d.dtype
    with torch.autocast(d.device.type, enabled=False):
        df = d.float(); hf = h.detach().float()
        den = (hf * hf).sum(-1, keepdim=True)
        coef = (df * hf).sum(-1, keepdim=True) / den.clamp_min(eps)
        p = df - coef * hf
        p = torch.where(den > eps, p, df)
    return p.to(dt)


def _rad(w, h):
    """CX96 sdrad (readout only, no RNG): (cos(w, h), radial magnitude <w,h>/||h||, per-token mean cos) of a wish w against the group output h (flattened over tokens)"""
    w = w.detach().float(); h = h.detach().float(); dot = float((w * h).sum()); hn = float(h.norm()); wn = float(w.norm())
    tc = float(((w * h).sum(-1) / (w.norm(dim=-1) * h.norm(dim=-1)).clamp_min(1e-30)).mean())
    return (dot / max(wn * hn, 1e-30), dot / max(hn, 1e-30), tc)

def sdiag_cut(loc, g, hp, d, tw):
    """CX95 1a diagnostic (pure readout, no RNG): concentration of the surprise residual r = hop - decoder wish at cut g"""
    r = (hp - d).double(); e = r ** 2; dd = r.size(-1); st = loc.sdg.setdefault(g, {}); ap = lambda k, v: st.setdefault(k, []).append(v)
    et = e.reshape(-1, dd)
    for fr in (0.01, 0.05, 0.10):
        ap('tok%g' % fr, _topfrac(et, max(1, math.ceil(fr * dd)))); ap('ten%g' % fr, _topfrac(et.flatten(), max(1, int(fr * et.numel()))))
    tn = et.sum(-1); ap('tokshare10', _topfrac(tn, max(1, int(0.1 * tn.numel()))))   # energy share of the 10 % tokens with the biggest surprise
    ch = et.sum(0); top = set(ch.topk(max(1, dd // 10)).indices.tolist())
    if g in loc.sdprev: ap('chjac10', len(top & loc.sdprev[g]) / len(top | loc.sdprev[g]))   # stability of the top-10 % channels step to step
    loc.sdprev[g] = top
    ap('rrel', float(e.sum() / (d.double() ** 2).sum().clamp_min(1e-30)))   # ||hop - d||^2 / ||d||^2
    if tw is not None:   # anchor step: truth available -> rel. error of the candidates vs the exact true wish
        t = tw.double(); tn2 = float((t ** 2).sum()); rel = lambda x_: float(((t - x_) ** 2).sum()) / tn2
        ap('err_dec', rel(d.double())); ap('err_hop', rel(hp.double()))
        for k in (4, 9, 20):
            idx = r.abs().topk(k, -1).indices; ap('err_sk%d' % k, rel(d.double() + r * torch.zeros_like(r).scatter_(-1, idx, 1.0)))
        n = int(0.0125 * r.numel()); th = r.abs().flatten().topk(n).values[-1]; ap('err_skt1', rel(d.double() + r * (r.abs() >= th)))
        ap('err_hop_vs_res_cos', float(F.cosine_similarity((t - d.double()).flatten(), r.flatten(), 0)))   # does the surprise point where the decoder is wrong?


def attention_probe_logits(layer, hidden, freqs_cos, freqs_sin):
    attn = layer.attention
    x = layer.attention_norm(hidden)
    batch, tokens = x.shape[:2]
    q = attn.wq(x).view(batch, tokens, attn.n_local_heads, attn.head_dim)
    k = attn.wk(x).view(batch, tokens, attn.n_local_kv_heads, attn.head_dim)
    if attn.qknorm:
        q, k = attn.q_norm(q), attn.k_norm(k)
    q, k = apply_rotary_emb(q, k, freqs_cos, freqs_sin)
    k = repeat_kv(k, attn.n_rep)
    return torch.einsum('bthd,bshd->bhts', q.float(), k.float()) / math.sqrt(q.size(-1))


class CutLayer(torch.nn.Module):
    """CX104 opt-in `cutnorm` (0 off: this class is never built, bit-identical). Wraps the LAST block of every non-final group so the group output h, the thing that
    is sent across the cut, is RMS-normalised: out = h / rms(h) * cutnormt (cutnorm=1, parameter-free) or out = h / rms(h) * cutnormt * gain (cutnorm=2, learned per-channel gain, init 1).
    Because it lives inside m.layers[li], EVERY path (training body, true_wish, anchors, replay buffers, decoder input z, eval, zdiag) sees the same post-norm cut variable:
    wishes (true and predicted) are taken w.r.t. the POST-norm h (= what the next group and the decoder actually receive); the applied wish backprops THROUGH the norm
    into the group (for cutnorm=1 its radial part, along the pre-norm h, is removed by the Jacobian). Records pre-norm RMS and max|h| of the last forward (no sync)."""
    def __init__(s, layer, dim, mode, t, eps=1e-5):
        super().__init__(); s.layer = layer; s.mode = mode; s.t = float(t); s.eps = eps
        if mode == 2: s.gain = torch.nn.Parameter(torch.ones(dim))
        s.pre_rms = None; s.pre_max = None
    def __getattr__(s, n):   # keep layer.attention etc. reachable (attprobe, reinit_layers)
        try: return super().__getattr__(n)
        except AttributeError:
            if n == 'layer': raise
            return getattr(s.layer, n)
    def forward(s, x, fc=None, fs=None):
        h = s.layer(x, fc, fs); hf = h.float()
        with torch.no_grad(): s.pre_rms = hf.pow(2).mean().sqrt(); s.pre_max = hf.abs().max()
        o = hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + s.eps) * s.t
        if s.mode == 2: o = o * s.gain.float()
        return o.type_as(h)

def cut_wrap(m, c):
    if not c.get('cutnorm', 0): return []
    Kc = c.get('cutnormK', 0) or c['K']; G = groups_of(c['nl'], Kc, None if c.get('cutnormK', 0) else c['cuts']); assert len(G) > 1, 'cutnorm needs at least one cut (K>1 or cutnormK>1)'
    assert not c['share'], 'cutnorm: no shared body'
    W = []
    for g in G[:-1]:
        li = g[-1]; m.layers[li] = CutLayer(m.layers[li], m.params.dim, c.get('cutnorm', 0), c.get('cutnormt', 1.0)); W.append(m.layers[li])
    return W

def stage_switch(c, groups, stages=None):
    """Last prefix update. Only fixed-period, synchronous ABR has been tested."""
    step = c.get('stage_predict_after', 0)
    if type(step) is not int or step < 0:
        raise ValueError('stage_predict_after must be a nonnegative integer')
    if not step:
        return 0
    if c.get('dsync', 'local') != 'local':
        raise ValueError('stage_predict_after requires replica-local predictors')
    if (groups < 2 or (stages is not None and stages != groups) or
            not c.get('sync', 1) or not c['abr'] or c['adelay'] or
            c['anc'] <= 0 or step < c['anc'] or c['proxy'] != 'tf' or
            c['bc'] != 'top' or not c['bc_only'] or c['wperp'] or
            c['abits'] != 4 or c['bw'] != 1 or c.get('pevery', 1) > 1):
        raise ValueError('stage_predict_after needs synchronous learned AF, one group per '
                         'stage, immediate four-bit ABR, wperp=0, bw=1 and at least one warmup anchor')
    for key in ('ancs', 'ancg', 'ajit', 'ajitg', 'ajln', 'adj', 'athr', 'actl',
                'kswitch', 'gd_body', 'bpfin', 'steer', 'e2', 'e3', 'e4', 'kmax', 'kthr',
                'af_raw', 'pdist', 'fd', 'cutnorm', 'binj', 'e0diag', 'pt_w',
                'qdt', 'orcg', 'pattach', 'pdeep', 'embdet', 'zdiag'):
        if c.get(key):
            raise ValueError(f'stage_predict_after is incompatible with {key}')
    return step


def capture_history(layer, features, key):
    """Capture the final FFN input to w2 only during the original body forward."""
    def save(module, inputs):
        features[key] = inputs[0].detach()
    return layer.feed_forward.w2.register_forward_pre_hook(save)


@torch.no_grad()
def history_feedback(layer, optimizer, features, prediction):
    weight = layer.feed_forward.w2.weight
    moments = optimizer.state[weight]
    with torch.autocast(prediction.device.type, enabled=False):
        direction = moments['exp_avg'] / (moments['exp_avg_sq'].sqrt() + 1e-8)
        delta = F.normalize(features.float() @ direction.T, dim=-1)
        return (prediction.float() - .1 * delta * prediction.float().norm(dim=-1, keepdim=True)).to(prediction.dtype)


class StagePredictor:
    """Top-stage-only learner. All inputs are local, including the anchor target."""
    def __init__(self, c, device):
        import collections, copy, random
        self.device = torch.device(device)
        self.eps = c['rfde']
        d = c['dim']
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(6001)
            p = Proxy('tf', d, 1, d, c['L'])
            p.blk2 = torch.nn.ModuleList([copy.deepcopy(p.blk)])
            torch.nn.init.zeros_(p.blk2[0].attention.wo.weight)
            torch.nn.init.zeros_(p.blk2[0].feed_forward.w2.weight)
            p.blk2[0].attention.flash = p.blk.attention.flash = True
        self.model = p.to(device)
        self.opt = torch.optim.AdamW(p.parameters(), lr=3e-4, betas=(.9, .95), weight_decay=.01)
        self.wire = torch.Generator(device=device).manual_seed(76543)
        self.samples = collections.deque(maxlen=16)
        self.select = random.Random(44)
        self.updates = 0

    def predict(self, h, dt, fc, fs):
        z = h.detach().requires_grad_()
        y = self.model(z, fc, fs, None)
        return torch.autograd.grad(y, z, dt.detach())[0].detach().float()

    def update(self, fc, fs, anchor=None):
        if anchor is not None:
            self.samples.append(tuple(v.detach().clone() for v in anchor))
            sample = self.samples[-1]
        elif self.samples:
            sample = self.select.choice(self.samples)
        else:
            return
        h, dt, target = sample
        with torch.autocast(self.device.type, enabled=False):
            self.opt.zero_grad(set_to_none=True)
            loss, _ = rfd_loss(self.model, h, dt, target.float(), None, fc, fs,
                               self.eps, 1., 2, fix=1, tok=1)
            decoder_backward(loss)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
            self.opt.step()
        self.updates += 1

    def state_dict(self):
        return dict(model=self.model.state_dict(), opt=self.opt.state_dict(),
                    wire=self.wire.get_state(), select=self.select.getstate(),
                    samples=list(self.samples), updates=self.updates)

    def load_state_dict(self, state):
        self.model.load_state_dict(state['model'])
        self.opt.load_state_dict(state['opt'])
        self.wire.set_state(state['wire'].cpu())
        self.select.setstate(state['select'])
        self.samples.clear()
        self.samples.extend(tuple(v.to(self.device) for v in row) for row in state['samples'])
        self.updates = state['updates']


class Local:
    def __init__(s, m, cfg):
        resolve_wperp(cfg)
        s.m, s.c = m, cfg; s.G = groups_of(cfg['nl'], cfg['K'], cfg['cuts']); s.K = len(s.G)
        if stage_switch(cfg, s.K):
            s.stage_predictor = StagePredictor(cfg, cfg['device'])
        if cfg['bc'] in ('sbd', 'dldfa') and cfg['bc_r'] > 0:   # fixed random rank-r projection of the score (SBD 'rank-r' variant) / dLDFA fixed Q
            g = torch.Generator().manual_seed(cfg['seed'] + 9277); V, d = m.vocab_size, m.params.dim; r = cfg['bc_r']
            s.R = (torch.randn(V, r, generator=g) / math.sqrt(r)).to(cfg['device'], m.output.weight.dtype)
            if cfg['bc'] == 'dldfa':
                s.Q = [(torch.randn(d, r, generator=g) / math.sqrt(r)).to(cfg['device'], m.output.weight.dtype) for _ in range(len(groups_of(cfg['nl'], cfg['K'], cfg['cuts'])) - 1)]
                s.P = torch.linalg.qr(torch.randn(V, r, generator=g))[0].T.contiguous().to(cfg['device'], m.output.weight.dtype)   # r x V, Oja-learned principal subspace of the score
        s.Cema = {}
        s.sk = {}; s.plog_rec = []; s.t = 0; s.bp_t0 = 10 ** 12; s.wdiag_steps = set(); s.wd = []; s.ploss = None; s.prox = None; s.anc_bits = 0.0; s.aq = []
        s.n_anc_steps = 0; s.n_anc_cuts = None; s.ema_cos = None; s.last_anc = None; s.anc_work = 0.0
        s.dl, s.dcs, s.dct, s.rb = {}, {}, {}, None   # CX55 logging buffers / replay buffer
        s.efq = []; s.e1c = None; s.e0 = {}; s.e0prev = {}; s.e0m = {}; s.e0n = {}; s.e2c = {}; s.e2_bits = 0.0; s.e3q = []; s.e3_bits = 0.0; s.e3_tw = 0; s.e1_n = 0; s.P_ = None; s._dl = None; s.e2hop = False
        if cfg['e2'] and cfg['e2bits']: s.e2gen = torch.Generator(device=cfg['device']); s.e2gen.manual_seed(cfg['seed'] + 8787)
        s.dqon = bool(cfg['qdt'] or cfg['qdtr']); s.dq_stat = None
        if s.dqon: s._dq_init()
        s.sdg = {}; s.sdprev = {}; s._sdl = None
        if cfg['actl']: s.ac = dict(lvl=0, ak=cfg['aklev'][0], rep=cfg['repe'], r0=None, w0=[], fr=[], fi=[], nrep=0, trace=[], sig=[])   # CX78 controller state (only when on)
        s.bq = []; s.nxt = None; s.last_arr = [0] * max(1, s.K - 1); s.n_stall = [0] * max(1, s.K - 1)
        if cfg['ajit'] or cfg['ajitg'] or cfg['adj'] > 0 or cfg['ajln']: s.jrng = np.random.RandomState(cfg['seed'] + 6161)   # CX55 jitter RNG (global RNG untouched)
        if s.K > 1 and cfg['proxy'] != 'none':
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(cfg['seed'] + 5151)
                s.prox = torch.nn.ModuleList([Proxy(cfg['proxy'], m.params.dim, cfg['ptaps'], (cfg['pdimg'][_] if cfg['pdimg'] else cfg['pdim']), cfg['L'], pwin=cfg['pwin'], pnoattn=cfg['pnoattn']) for _ in range(s.K - 1)]).to(cfg['device'], m.output.weight.dtype)
            s.popt = torch.optim.AdamW(s.prox.parameters(), lr=cfg['plr'], betas=(0.9, 0.95), weight_decay=0.0)
            if cfg['rep'] > 0:   # CX55: replay buffer of the last rep DELIVERED (z, broadcast, quantised true wish) triples per decoder; own RNG (global RNG untouched)
                import collections; s.rb = [collections.deque(maxlen=cfg['rep']) for _ in range(s.K - 1)]; s.rrng = np.random.RandomState(cfg['seed'] + 5577)
        if cfg['anc'] > 0 or cfg['wdiag'] or cfg['binj'] > 0:
            s.qgen = torch.Generator(device=cfg['device']); s.qgen.manual_seed(cfg['seed'] + 4242)
        s._qon = bool(cfg['q71'])
        if s._qon:   # CX71 (ported CX103): own generator / rotation (global RNG, qgen, rrng untouched)
            import collections as _co
            layout = cfg['q71st']
            if layout == 'groups':
                s._gtop = s.G[-1][0]
            elif layout:
                if any(n <= 0 for n in layout) or sum(layout) != cfg['nl']:
                    raise ValueError('q71st must contain positive stage sizes summing to nl')
                s._gtop = sum(layout[:-1])
            else:
                s._gtop = max(stage_boundaries(cfg), default=0)
            d_ = m.params.dim; dv = cfg['device']
            s.qdgen = torch.Generator(device=dv).manual_seed(cfg['seed'] + 7101)
            s._Rdt = torch.linalg.qr(torch.randn(d_, d_, generator=torch.Generator().manual_seed(cfg['seed'] + 7111), dtype=torch.float64))[0].float().to(dv) if cfg['q71rot'] else None
            s._qd = _co.defaultdict(list)
        if cfg['bc'] == 'rand':
            g = torch.Generator().manual_seed(cfg['seed'] + 9177); V, d = m.vocab_size, m.params.dim
            s.Bm = [torch.randn(V, d, generator=g).to(cfg['device']) / math.sqrt(V) for _ in range(s.K - 1)]
    def body(s, x):
        m = s.m; T = x.shape[1]; fc, fs = m.freqs_cos[:T], m.freqs_sin[:T]
        h = m.dropout(m.tok_embeddings(x)); ins, outs = [], []
        for gi, grp in enumerate(s.G):
            if gi > 0 and s.K > 1:
                h = h.detach()
                if s.c['fd'] > 0 or s.c['bc'] == 'top1' or s.c['e2'] or s.c['sdiag']: h.requires_grad_(True)   # CX86 e2: leaf inputs for the 1-hop VJP
            ins.append(h)
            for li in grp: h = m.layers[li](h, fc, fs)
            outs.append(h)
        return ins, outs
    def true_wish(s, x, y, need=None):
        """dL/dh_g via a separate full (non-detached) BP forward; diagnostic / sparse anchor only.
        need: iterable of group indices to request (default: all non-final). Backward only to those cuts
        (a late-only request skips the early blocks in the backward, which is the honest compute saving
        of a per-depth / adaptive schedule). Returns a list of length K-1 with None in unrequested slots."""
        m = s.m; T = x.shape[1]; fc, fs = m.freqs_cos[:T], m.freqs_sin[:T]; h = m.tok_embeddings(x); outs = []
        for grp in s.G:
            for li in grp: h = m.layers[li](h, fc, fs)
            outs.append(h)
        lg = m.output(m.norm(outs[-1])); Lf = F.cross_entropy(lg.view(-1, lg.size(-1)), y.view(-1), ignore_index=-1)
        idx = list(need) if need is not None else list(range(s.K - 1))
        if not idx: return [None] * (s.K - 1)
        gs = torch.autograd.grad(Lf, [outs[i] for i in idx])
        out = [None] * (s.K - 1)
        for i, g in zip(idx, gs): out[i] = g.detach()
        return out
    def apply_body_correction(self, step):
        """Post-backward predictor update and optional DA1 correction before clipping."""
        c = self.c
        if hasattr(self, 'stage_predictor'):
            self.stage_predictor.update(self.m.freqs_cos[:c['L']], self.m.freqs_sin[:c['L']],
                                        getattr(self, 'stage_anchor', None))
            self.stage_anchor = None
        if not c['e1'] or c['abr'] or self.e1c is None or step < self.e1s:
            return
        for group, correction in enumerate(self.e1c):
            if correction is None:
                continue
            for param, value in zip(self.P_[group], correction):
                if param.grad is None:
                    param.grad = value * c['e1g']
                else:
                    param.grad.add_(value, alpha=c['e1g'])
            if c['e1once']:
                self.e1c[group] = None

    def ef_step(s):
        """CX86 E1 + diagnostics: process delivered anchor errors (current weights, stored group input)"""
        c, m = s.c, s.m; keep = []
        for it in s.efq:
            if it[0] > s.t: keep.append(it); continue
            _, g, hin, err, wq = it; T = hin.shape[1]; fc, fs = m.freqs_cos[:T], m.freqs_sin[:T]; h = hin
            for li in s.G[g]: h = m.layers[li](h, fc, fs)
            Pg = s.P_[g]
            eg = torch.autograd.grad((h * err).sum(), Pg, retain_graph=bool(c['e0diag']), allow_unused=True)
            eg = [torch.zeros_like(p) if v is None else v.detach() for p, v in zip(Pg, eg)]
            if c['e1'] and not c['abr']:   # REVIEW fix 1: abr already delivers the true wish; e1 would apply the same correction twice
                if s.e1c is None: s.e1c = [None] * (s.K - 1)
                b = c['e1b']; s.e1_n += 1
                s.e1c[g] = eg if (s.e1c[g] is None or b == 0) else [b * a_ + (1 - b) * v for a_, v in zip(s.e1c[g], eg)]
            if c['e0diag']:
                gt = torch.autograd.grad((h * wq).sum(), Pg, allow_unused=True)
                gv = torch.cat([(torch.zeros_like(p) if v is None else v).flatten() for p, v in zip(Pg, gt)]).double()
                ev = torch.cat([v.flatten() for v in eg]).double(); dv = gv - ev; en2 = float(ev @ ev) + 1e-30
                cs = lambda a_, b_: float(F.cosine_similarity(a_, b_, 0, 1e-30))
                st = s.e0.setdefault(g, {})
                ap = lambda k, v: st.setdefault(k, []).append(v)
                ap('enorm', en2 ** 0.5); ap('rel', (en2, float(gv @ gv) + 1e-30)); ap('ucos', cs(dv, gv))
                if g in s.e0prev:
                    p_ = s.e0prev[g]; ap('cprev', cs(ev, p_)); ap('rcarry', (float((ev - p_) @ (ev - p_)), en2))
                for bta in (0.5, 0.9, 0.97):
                    k = (g, bta)
                    if k in s.e0m: mm = s.e0m[k]; ap('rema%d' % round(bta * 100), (float((ev - mm) @ (ev - mm)), en2))
                    s.e0m[k] = ev.clone() if k not in s.e0m else bta * s.e0m[k] + (1 - bta) * ev
                s.e0n[g] = en2 if g not in s.e0n else 0.9 * s.e0n[g] + 0.1 * en2
                if (g, 0.9) in s.e0m: mm = s.e0m[(g, 0.9)]; ap('bfrac', float(mm @ mm) / s.e0n[g])
                em = err.double().mean((0, 1)); ap('tokmean', (float(em @ em) * err.shape[0] * err.shape[1], float((err.double() ** 2).sum()) + 1e-30))
                s.e0prev[g] = ev
        s.efq = keep
    def _dq_init(s):
        """CX88: DTOP message codec state"""
        c, m = s.c, s.m; d = m.params.dim; dev = c['device']
        s.dqgen = torch.Generator(device=dev); s.dqgen.manual_seed(c['seed'] + 8801)
        s.dqR = None; s.dqP = None; s.dqC = None
        if c['qdtrot']: s.dqR = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(c['seed'] + 8802)))[0].to(dev)
        if c['qdtr']:
            s.dqP = torch.linalg.qr(torch.randn(d, c['qdtr'], generator=torch.Generator().manual_seed(c['seed'] + 8803)))[0].to(dev)
            if c['qdtrm'] == 'pca': s.dqC = torch.zeros(d, d, device=dev)
        s.dq_n = 0; s.dq_err = torch.zeros((), device=dev); s.dq_cos = torch.zeros((), device=dev); s.dq_kept = torch.zeros((), device=dev); s.dq_refresh = 0; s.dq_time = 0.0; s.dq_bits = None
    def _qcodes(s, v, bits):
        """per-token (last dim) absmax uniform 2^bits levels on [-a, a]; returns integer codes (float tensor 0..2^bits-1) and a. rtn/sr per cfg"""
        a = v.abs().amax(-1, keepdim=True).clamp_min(1e-30); n = 2 ** int(bits) - 1; u = (v + a) / (2 * a) * n; lo = u.floor()
        if s.c['qdtm'] == 'sr': q = lo + (torch.rand(u.shape, generator=s.dqgen, device=u.device, dtype=u.dtype) < (u - lo)).to(u.dtype)
        else: q = u.round()
        return q.clamp_(0, n), a, n
    def _qdeq(s, q, a, n): return q / n * 2 * a - a
    def dq_msg(s, x):
        """CX88: encode DTOP x (B,T,d) -> wire -> decode; returns the tensor every receiver sees (same dtype as x)"""
        c = s.c; t0 = time.time() if c['device'] == 'cpu' else None; v = x.float(); sh = v.shape; d = sh[-1]; v2 = v.reshape(-1, d); N = v2.shape[0]
        if c['qdtr']:
            r = c['qdtr']
            if c['qdtrm'] == 'pca' and (s.t == c['qdtr0'] or (s.t > 0 and s.t % c['qdtre'] == 0)) and s.dqC.abs().sum() > 0:   # refresh from statistics through the previous step
                ev, U = torch.linalg.eigh(s.dqC.double()); s.dqP = U[:, -r:].flip(-1).float().contiguous(); s.dq_refresh += 1
            z = v2 @ s.dqP; q, a, n = s._qcodes(z, c['qdtrb']); out = s._qdeq(q, a, n) @ s.dqP.T
            if c['qdtrm'] == 'rand': out = out * (d / r)
            if c['qdtrm'] == 'pca':
                s.dqC.mul_(0.99).add_(0.01 * (v2.T @ v2) / (v2.pow(2).sum() + 1e-30))   # trace-normalised EMA covariance of the exact DTOP (sender side, after encoding this step)
            bits = r * c['qdtrb'] + 32; s.dq_kept += (z.pow(2).sum() / (v2.pow(2).sum() + 1e-30)).detach()
            if c['qdtrm'] == 'pca': bits += 32.0 * r * d / (c['qdtre'] * N)   # basis broadcast, amortised per token
        else:
            w = v2 @ s.dqR if s.dqR is not None else v2; bits = int(c['qdt']) * d + 32
            k = c['qdto']
            if k:
                oc = torch.topk(w.pow(2).mean(0), k).indices; keep = torch.ones(d, dtype=torch.bool, device=w.device); keep[oc] = False
                wk = w[:, keep]; q, a, n = s._qcodes(wk, c['qdt']); o = torch.zeros_like(w); o[:, keep] = s._qdeq(q, a, n); o[:, oc] = w[:, oc].to(torch.bfloat16).float()
                bits = int(c['qdt']) * (d - k) + 16 * k + 32 + 32.0 * k / N
            else:
                q, a, n = s._qcodes(w, c['qdt']); o = s._qdeq(q, a, n)
            out = o @ s.dqR.T if s.dqR is not None else o
        s.dq_bits = bits; s.dq_n += 1
        s.dq_err += ((out - v2).norm() / v2.norm().clamp_min(1e-30)).detach(); s.dq_cos += F.cosine_similarity(out.flatten().double(), v2.flatten().double(), 0).float().detach()
        if t0 is not None: s.dq_time += time.time() - t0
        return out.reshape(sh).to(x.dtype)
    def _broadcast_for_group(s, g, fallback):
        if s._qon and s.c['bc'] == 'top':
            return s._dtq if s.G[g][0] < s._gtop else s._dte
        return fallback

    def _gd_probe(s, x, outs):
        """guard readings (read-only: no RNG, no .grad, check steps only). _gd_rms = RMS at each non-final cut (with cutnorm: the PRE-norm RMS of every CutLayer, because the post-norm cut RMS is ~constant
        by construction and could never fire: REVIEW_2 #2) followed by the top-of-stream RMS (last group output, before the final norm); for K==1 just the top RMS (as before).
        _gd_alog = per-layer max |attention logit| on the first sequence of the batch (same computation as attprobe, incl. qknorm). CutLayer pre_rms/pre_max records are saved and restored."""
        m = s.m; rf = lambda o_: float(o_.detach().float().pow(2).mean().sqrt())
        cl = [l_ for l_ in m.layers if isinstance(l_, CutLayer)]
        # A BP control may wrap cuts at cutnormK locations despite having K=1.
        cut = [float(layer.pre_rms) for layer in cl if layer.pre_rms is not None]
        cut.extend(rf(output) for group, output in zip(s.G[:-1], outs[:-1])
                   if not isinstance(m.layers[group[-1]], CutLayer))
        s._gd_rms = cut + [rf(outs[-1])]
        s._gd_alog = None
        if not s.c.get('gd_alog', 10.0) or getattr(m.params, 'dropout', 0.0):
            return
        sv = [(layer, layer.pre_rms, layer.pre_max) for layer in cl]
        try:
            with torch.no_grad():
                al = []; hh = m.tok_embeddings(x[:1]); T_ = hh.shape[1]; fc_, fs_ = m.freqs_cos[:T_], m.freqs_sin[:T_]
                msk = torch.triu(torch.ones(T_, T_, dtype=torch.bool, device=hh.device), 1)
                for ly_ in m.layers:
                    lg_ = attention_probe_logits(ly_, hh, fc_, fs_)
                    al.append(float(lg_.masked_fill(msk, 0.0).abs().max()))
                    hh = ly_(hh, fc_, fs_)
            s._gd_alog = al
        except Exception as e_:   # a probe failure must never stop training
            s._gd_alog = None; print('GUARD_PROBE_ERR ' + repr(e_)[:200], flush=True)
        finally:
            for l_, pr_, pm_ in sv: l_.pre_rms = pr_; l_.pre_max = pm_
    def predicted_broadcast(s, layers, dt, fc, fs):
        """Raw predictor diagnostic on a layer trace, without consuming wire RNG."""
        h = layers[s.G[-1][0] - 1]
        return s.stage_predictor.predict(h, dt, fc, fs)

    def stage_feedback(s, x, y, ins, outs, loss):
        """Post-switch anchors still replace the prediction at every cut."""
        learner = s.stage_predictor
        dt = torch.autograd.grad(loss, outs[-1], retain_graph=True)[0].detach()
        h = ins[-1].detach()
        if s.t % s.c['anc'] == 0:
            targets = s.true_wish(x, y)
            s.stage_anchor = (h, dt, targets[-1])
            wishes = [quant(v, 4, s.qgen) for v in targets]
            s.n_anc_steps += 1
            s.anc_work += 1
            s.abr_n = getattr(s, 'abr_n', 0) + 1
            for g in range(s.K - 1):
                s.n_anc_cuts[g] += 1
                s.last_anc[g] = s.t
                s.anc_bits += (4 * h.size(-1) + 16) * x.numel()
        else:
            pred = learner.predict(h, dt, s.m.freqs_cos[:x.size(1)], s.m.freqs_sin[:x.size(1)])
            wishes = [quant(pred, 4, learner.wire)] * (s.K - 1)
        return loss + sum(body_feedback_loss(o, w, 1.) for o, w in zip(outs, wishes)), loss, {}

    def step_loss(s, x, y):
        """returns (total surrogate loss to .backward(), final CE (float), info)"""
        m, c = s.m, s.c
        if (c['e1'] or c['e0diag']) and s.efq: s.ef_step()
        switch = c.get('stage_predict_after', 0)
        history = switch and 200 < s.t <= switch and s.t % c['anc'] != 0
        if history:
            features = {}
            hooks = [capture_history(m.layers[group[-1]], features, g)
                     for g, group in enumerate(s.G[:-1])]
            try:
                ins, outs = s.body(x)
            finally:
                for hook in hooks:
                    hook.remove()
        else:
            ins, outs = s.body(x)
        if getattr(s, '_gd_due', False): s._gd_probe(x, outs)   # core F90 guard (+ REVIEW_2 #2): read-only hidden RMS at each cut (pre-norm with cutnorm), top-of-stream RMS, per-layer max attention logit (check steps only)
        hn_top = m.norm(outs[-1]); logits = m.output(hn_top); Lf = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-1)
        if switch and s.t > switch:
            return s.stage_feedback(x, y, ins, outs, Lf)
        if s.K == 1: return Lf, Lf, {}
        tot = Lf; info = {}; CE = [None] * s.K
        if c['teacher'] == 'ro' and not c['bc_only']:
            for g in range(s.K - 1):
                z = ro_logits(m, outs[g]); CE[g] = F.cross_entropy(z.view(-1, z.size(-1)), y.view(-1)); tot = tot + c['lw'] * CE[g]
            info['ce_local'] = [float(v) for v in CE[:-1]]
        CE[-1] = Lf
        if c['fd'] > 0:
            for g in range(1, s.K):
                if CE[g] is None: continue
                w = torch.autograd.grad(CE[g], ins[g], retain_graph=True)[0]       # next group's own CE gradient at its input: ONE hop
                tot = tot + c['fd'] * (outs[g - 1] * w.detach()).sum()
        if c['bc'] != 'none':
            e = None if (c['mem54'] and c['bc'] in ('top', 'top1')) else (torch.softmax(logits.detach().float(), -1) - F.one_hot(y, logits.size(-1)).float()) / y.numel()   # = dLf/dlogits (mean CE); CX54 mem54: not needed for bc=top
            if c['bc'] in ('sbd', 'dldfa'):
                dtop_n = torch.autograd.grad(Lf, outs[-1], retain_graph=True)[0].norm().detach()   # ONE broadcast scalar: sets the step size only
                E = (e.view(-1, e.size(-1)) * y.numel()).to(outs[0].dtype)                          # per-token score p - y
                if c['bc'] == 'sbd' and c['bc_r'] > 0: E = E @ s.R
                if c['bc'] == 'dldfa':
                    with torch.no_grad():                                                           # Oja subspace rule on the broadcast score (local, no weight transport)
                        Y = E @ s.P.T; s.P += c['oja_lr'] * (Y.T @ E - (Y.T @ Y) @ s.P) / E.shape[0]
            if c['bc'] in ('top', 'rand', 'top1'):
                dtop = torch.autograd.grad(Lf, outs[-1], retain_graph=True)[0].detach()   # through final norm + readout only (outs[-1] is the top of the stream)
                if s._qon:   # CX71 (ported CX103): lower stages receive the quantised broadcast; the top stage keeps the exact one
                    s._dte = dtop; s._dtq = mq(dtop, c['q71'], c['q71m'], s.qdgen, s._Rdt)
                    s._qd['dtop'].append(float((s._dtq - dtop).float().norm() / dtop.float().norm().clamp_min(1e-30)))
                    s._qd['dtop_cos'].append(float(F.cosine_similarity(diagnostic_vector(s._dtq), diagnostic_vector(dtop), 0)))
                if s.dqon: dtop = s.dq_msg(dtop)   # CX88: receivers see the decoded wire message
                broadcast = dtop
            if s.prox is not None and s.aq:
                T = x.shape[1]; fc, fs = m.freqs_cos[:T], m.freqs_sin[:T]; keep = []
                for it in s.aq:
                    if it[0] > s.t: keep.append(it); continue
                    _, g_, z_, dt_, wq_, hi_ = it
                    if c['rfd']:   # CX64 finite-difference R-op (no double backward)
                        assert c['pnorm'] == 'raw'; la, lv = rfd_loss(s.prox[g_], z_, dt_, wq_, hi_, fc, fs, c['rfde'], 1.0, c['rfd'], c.get('rfdfix', 0), tok=c.get('rfdtok', 1)); wd_ = y_ = None
                        if c.get('plog'): s.plog_rec.append(('arr', g_, lv, float((wq_.float() ** 2).sum()), float(dt_.float().abs().max()), float(z_.float().abs().max())))   # CX99 readout only
                        if c['dlog']: s.dl.setdefault(g_, []).append(lv)
                        s.last_arr[g_] = s.t
                        if s.rb is not None: s.rb[g_].append((z_.detach(), dt_, wq_, hi_))
                        if c['mem54']: decoder_backward(c['aw'] * la); s.pl_done = (getattr(s, 'pl_done', None) or 0.0) + float(c['aw'] * la); del la
                        else: s.ploss = c['aw'] * la if s.ploss is None else s.ploss + c['aw'] * la
                        continue
                    z_ = z_.requires_grad_(True); y_ = s.prox[g_](z_, fc, fs, hi_)
                    if c['pnorm'] == 'head': y_ = ro_norm(m, y_)
                    wd_ = torch.autograd.grad((y_ * dt_).sum(), z_, create_graph=True)[0]; la = ((wd_ - wq_) ** 2).sum() / (wq_ ** 2).sum()
                    if c['dlog']: s.dl.setdefault(g_, []).append(float(la.detach()))
                    s.last_arr[g_] = s.t   # CX55 staleness clock: step of the last true-wish ARRIVAL at group g_
                    if s.rb is not None: s.rb[g_].append((z_.detach(), dt_, wq_, hi_))
                    if c['mem54']: (c['aw'] * la).backward(); s.pl_done = (getattr(s, 'pl_done', None) or 0.0) + float(c['aw'] * la); del wd_, la, y_
                    else: s.ploss = c['aw'] * la if s.ploss is None else s.ploss + c['aw'] * la
                s.aq = keep
            if s.prox is not None and s.e3q:   # CX86 E3: delivered 1-bit sign hints -> extra decoder regression samples
                T = x.shape[1]; fc, fs = m.freqs_cos[:T], m.freqs_sin[:T]; keep = []
                for it in s.e3q:
                    if it[0] > s.t: keep.append(it); continue
                    _, g_, z_, dt_, wq_ = it; z_ = z_.requires_grad_(True); y_ = s.prox[g_](z_, fc, fs, None)
                    wd_ = torch.autograd.grad((y_ * dt_).sum(), z_, create_graph=True)[0]; la = c['e3w'] * ((wd_ - wq_) ** 2).sum() / (wq_ ** 2).sum()
                    s.ploss = la if s.ploss is None else s.ploss + la
                s.e3q = keep
            if c.get('af_raw') and s.t >= s.bp_t0:
                s.bq.clear()  # Guard fallback now uses full BP on every step.
            if s.bq:   # CX55 abody: delivered late true wishes -> extra surrogate gradient on the group's CURRENT weights (recomputed forward of the stored input); never blocks
                T = x.shape[1]; fc, fs = m.freqs_cos[:T], m.freqs_sin[:T]; kb = []
                for it in s.bq:
                    if it[0] > s.t: kb.append(it); continue
                    _, g_, hin_, wq_, *xe_ = it
                    weight = (c['abody'] if c['abody'] > 0 else 1.0) * c['bw']
                    tot = tot + delayed_body_loss(m, s.G[g_], hin_, xe_[0] if xe_ else None, wq_, fc, fs, weight)
                s.bq = kb
            repe_ = (s.ac['rep'] if c['actl'] else c['repe'])   # CX78: controller-owned replay interval when actl on
            if s.prox is not None and s.rb is not None and s.t % repe_ == 0 and not (s.repoff_s and s.t >= s.repoff_s) and s.sk.get('rep_on', 1):   # CX83 steer rep_on   # CX82 repoff: no replay steps from that step on   # CX55 replay (repe: every repe steps; repg: only these decoders): repk extra regression samples per decoder per step from its buffer of past true wishes (no new BP, no new traffic)
                T = x.shape[1]; fc, fs = m.freqs_cos[:T], m.freqs_sin[:T]
                if c['actl']: s.ac['nrep'] += 1
                rr_set = None if not c['rrr'] else {(s.t // repe_ * c['rrr'] + i) % (s.K - 1) for i in range(c['rrr'])}   # CX64 round-robin: rrr decoders per replay step, rotating
                if c['rrr'] and c['rrsel'] != 'rr':   # CX64 slot selection (opt-in): which rrr decoders replay this step
                    nd_ = s.K - 1; la_ = getattr(s, 'last_arr', None) or [0] * nd_
                    if c['rrsel'] == 'rand': rr_set = set(int(v) for v in s.rrng.choice(nd_, c['rrr'], replace=False))
                    elif c['rrsel'] == 'new': rr_set = set(sorted(range(nd_), key=lambda g: (-la_[g], g))[:c['rrr']])
                    elif c['rrsel'] == 'mix':
                        nw_ = max(range(nd_), key=lambda g: (la_[g], -g)); rest_ = [g for g in range(nd_) if g != nw_]
                        rr_set = {nw_} | set(int(v) for v in s.rrng.choice(rest_, min(c['rrr'] - 1, len(rest_)), replace=False))
                for g_ in range(s.K - 1):
                    if not s.rb[g_] or (c['repg'] is not None and g_ not in c['repg']): continue
                    if rr_set is not None and g_ not in rr_set: continue
                    for _ in range(s.sk.get('repk', c['repk'])):
                        z_, dt_, wq_, hi_ = s.rb[g_][s.rrng.randint(len(s.rb[g_]))]
                        if c['rslot'] != 'rand':   # CX64 buffer-slot selection (opt-in): newest end of the deque is rb[-1]
                            nb_ = len(s.rb[g_])
                            if c['rslot'] == 'new3': z_, dt_, wq_, hi_ = s.rb[g_][nb_ - 1 - s.rrng.randint(min(3, nb_))]
                            elif c['rslot'] == 'mix12':
                                if s.rrng.rand() < 1.0 / 3 or nb_ == 1: z_, dt_, wq_, hi_ = s.rb[g_][nb_ - 1]
                                else: z_, dt_, wq_, hi_ = s.rb[g_][s.rrng.randint(nb_ - 1)]
                        fc_, fs_ = fc, fs
                        if c['rrows'] and c['rrows'] < z_.shape[0]:   # CX64: replay on a random sub-batch of rows
                            ix = torch.as_tensor(np.sort(s.rrng.choice(z_.shape[0], c['rrows'], replace=False)), device=z_.device)
                            z_, dt_, wq_ = z_[ix], dt_[ix], wq_[ix]; hi_ = hi_[ix] if hi_ is not None else None
                        if c['rlen'] and c['rlen'] < z_.shape[1]:     # CX64: replay on a random crop of rlen tokens (RoPE is relative -> freqs[:rlen])
                            a0 = s.rrng.randint(0, z_.shape[1] - c['rlen'] + 1); sl_ = slice(a0, a0 + c['rlen'])
                            z_, dt_, wq_ = z_[:, sl_], dt_[:, sl_], wq_[:, sl_]; hi_ = hi_[:, sl_] if hi_ is not None else None; fc_, fs_ = fc[:c['rlen']], fs[:c['rlen']]
                        if c['rfd']:
                            la, lv = rfd_loss(s.prox[g_], z_, dt_, wq_, hi_, fc_, fs_, c['rfde'], c['aw'] * s.sk.get('repw', c['repw']), c['rfd'], c.get('rfdfix', 0), tok=c.get('rfdtok', 1))
                            if c.get('plog'): s.plog_rec.append(('rep', g_, lv, float((wq_.float() ** 2).sum()), float(dt_.float().abs().max()), float(z_.float().abs().max())))   # CX99 readout only
                            if c['mem54']: decoder_backward(la); s.pl_done = (getattr(s, 'pl_done', None) or 0.0) + float(la); del la
                            else: s.ploss = la if s.ploss is None else s.ploss + la
                            continue
                        z_ = z_.detach().requires_grad_(True); y_ = s.prox[g_](z_, fc_, fs_, hi_)
                        if c['pnorm'] == 'head': y_ = ro_norm(m, y_)
                        wd_ = torch.autograd.grad((y_ * dt_).sum(), z_, create_graph=True)[0]; la = c['aw'] * s.sk.get('repw', c['repw']) * ((wd_ - wq_) ** 2).sum() / (wq_ ** 2).sum()
                        if c['mem54']: la.backward(); s.pl_done = (getattr(s, 'pl_done', None) or 0.0) + float(la); del wd_, la, y_
                        else: s.ploss = la if s.ploss is None else s.ploss + la
            if c['bc'] == 'top1':     # ONE-HOP refinement (not pure broadcast): group g gets d<h_{g+1}, dtop>/dh_g = (I+J_{g+1})^T dtop through the NEXT group only (last cut: dLf/dh)
                for t in ins[1:]: assert t.requires_grad, 'top1 needs fd>0-style leaf inputs'
                hop = [torch.autograd.grad((outs[g + 1] * dtop).sum() if g + 1 < s.K - 1 else Lf, ins[g + 1], retain_graph=True)[0].detach() for g in range(s.K - 1)]
            if c['e2']: s.e2hop = c['bc'] == 'top' and s.prox is not None and s.t % c['e2'] == 0; s._dl = [None] * (s.K - 1)
            if c['sdiag']: s._sdl = [None] * (s.K - 1)
            for g in range(s.K - 1):
                s._wt = False   # REVIEW fix 2: True when this group's wish is a TRUE wish (binj / bp phase / abr adelay 0): wperp must not project it
                if c['bc'] == 'top': dtop = s._broadcast_for_group(g, broadcast)
                if c['bc'] == 'top':
                    d = dtop
                    if c.get('af_raw') and s.t < s.bp_t0 and s.t % c['anc'] == 0:
                        if g == 0:
                            s._tw = s.true_wish(x, y)
                            s.n_anc_steps += 1
                            s.anc_work += 1
                            if s.n_anc_cuts is None:
                                s.n_anc_cuts = [0] * (s.K - 1)
                            if not c['adelay']:
                                s.abr_n = getattr(s, 'abr_n', 0) + 1
                        s.n_anc_cuts[g] += 1
                        s.anc_bits += (c['abits'] * outs[g].size(-1) + 16) * x.numel()
                        target = quant(s._tw[g], c['abits'], s.qgen) if c['abits'] < 32 else s._tw[g]
                        if c['adelay'] == 0:
                            d, s._wt = target, True
                        else:
                            # Apply raw now and only the residual when this cut is due.
                            due = s.t + s.K - 1 - g
                            s.bq.append((due, g, ins[g].detach() if g else None, delayed_feedback(target, d),
                                         x if g == 0 else None))
                    if s.prox is None and c['binj'] > 0 and s.t % c['binj'] == 0:   # CONTROL (t611u/t609u): bctop + the same every-N-step full BP pass, NO decoder: on that step each block gets the exact (abits-quantised) true wish
                        if g == 0: s._tw = s.true_wish(x, y)
                        d = quant(s._tw[g], c['abits'], s.qgen) if c['abits'] < 32 else s._tw[g]; s._wt = True
                    bpph = s.t >= s.bp_t0 or bool(s.sk.get('bp_on', 0))   # CX83 steer bp_on
                    if bpph:    # FINAL BP PHASE (t620u): exact full-BP wish to every block for the last bpfin fraction of steps
                        if g == 0: s._tw = s.true_wish(x, y)
                        d = s._tw[g]; s._wt = True
                    if s.prox is not None and not bpph:
                        T = x.shape[1]; fc, fs = m.freqs_cos[:T], m.freqs_sin[:T]; zl = outs[g].detach().requires_grad_(True)
                        fl54 = (bool(c['mem54']) or bool(c['rfd'])) and c['adelay'] > 0
                        if fl54: s.prox[g].blk.attention.flash = True
                        yp = s.prox[g](zl, fc, fs, None)
                        if g == 0:
                            if s.n_anc_cuts is None: s.n_anc_cuts = [0] * (s.K - 1); s.ema_cos = [0.0] * (s.K - 1); s.last_anc = [0] * (s.K - 1)
                            s._need = []
                            if c['actl'] and s.t % c['acdw'] == 0: s.ac_update()
                            if c['anc'] > 0:
                                for gg in range(s.K - 1):
                                    Ng = c['ancg'][gg] if c['ancg'] else c['anc']
                                    age = s.t - s.last_anc[gg]
                                    if c['ajit'] or c['ajitg'] or c['ajln']:   # CX55 JITTERED anchors: each group draws its next interval from U[lo,hi] (ints) or a lognormal (median, sigma), desynchronised
                                        if c['ajln']: drw = lambda: max(1, int(round(c['ajln'][0] * math.exp(c['ajln'][1] * s.jrng.randn()))))
                                        else:
                                            lo, hi = (c['ajitg'][gg] if c['ajitg'] else c['ajit']); drw = lambda: s.jrng.randint(lo, hi + 1)
                                        if s.nxt is None: s.nxt = [None] * (s.K - 1)
                                        if s.nxt[gg] is None: s.nxt[gg] = drw()
                                        if s.t >= s.nxt[gg]: s._need.append(gg); s.nxt[gg] = s.t + drw()
                                    elif c['athr'] > 0:
                                        if age >= c['amax'] or (age >= c['amin'] and s.ema_cos[gg] < c['athr']): s._need.append(gg)
                                    else:
                                        if getattr(s, '_kw_end', -1) >= s.t: Ng = 1   # CX96 kswitch warm-up window: anchors every step
                                        if s.anc_sched:   # CX82 opt-in anchor-period schedule: [[x_from, N], ...] (last entry with step >= from wins)
                                            for st_, n_ in s.anc_sched:
                                                if s.t >= st_: Ng = n_
                                        if 'anc' in s.sk: Ng = s.sk['anc']   # CX83 steer anc (0 = no anchors)
                                        if c['actl']:
                                            if age >= s.ac['ak']: s._need.append(gg)   # CX78: age-based with the controller's K (K=10 from t=0 == t%10)
                                        elif Ng > 0 and s.t % Ng == 0: s._need.append(gg)
                        anc_now = g in s._need
                        if c['pnorm'] == 'head':   # v3: proxy judged in the read-only final-norm space; broadcast = dL/d(normed top) (one d-vector per token, same for all blocks)
                            if g == 0: s._dn = torch.autograd.grad(Lf, hn_top, retain_graph=True)[0].detach()
                            ypn = ro_norm(m, yp); wdec = torch.autograd.grad((ypn * s._dn).sum(), zl, retain_graph=True, create_graph=anc_now and c['adelay'] == 0)[0]
                        else: wdec = decoder_feedback(yp, dtop, zl, create_graph=anc_now and c['adelay'] == 0)
                        d = wdec.detach()
                        if history:
                            d = history_feedback(m.layers[s.G[g][-1]], s.body_opt, features[g], d)
                        if fl54: s.prox[g].blk.attention.flash = False
                        if c['pdist'] > 0:
                            if c['pnorm'] == 'raw': ld = ((yp - outs[-1].detach()) ** 2).sum(-1).mean()
                            elif c['pnorm'] == 'rel': ld = ((yp - outs[-1].detach()) ** 2).sum() / ((outs[-1] - outs[g]).detach() ** 2).sum()   # v2: scale-free relative error of the residual increment
                            else: ld = ((ypn - ro_norm(m, outs[-1].detach())) ** 2).sum(-1).mean()
                            s.ploss = c['pdist'] * ld if s.ploss is None else s.ploss + c['pdist'] * ld
                        if fl54: del yp
                        if anc_now:
                            if getattr(s, '_twt', -1) != s.t:
                                s._tw = s.true_wish(x, y, s._need); s._twt = s.t
                                s.n_anc_steps += 1; s.anc_work += (s.K - min(s._need)) / s.K
                            s.n_anc_cuts[g] += 1; s.last_anc[g] = s.t
                            s.anc_bits += (c['abits'] * outs[g].size(-1) + 16) * x.numel()
                            wq = quant(s._tw[g], c['abits'], s.qgen) if c['abits'] < 32 else s._tw[g]
                            if c['wperp'] == 2:   # CX96 wperp=2: EMA(.9) of the true wish's per-token mean cos with h at anchor steps
                                if not hasattr(s, '_rf'): s._rf = {}
                                _tc = _rad(s._tw[g], outs[g])[2]; s._rf[g] = _tc if g not in s._rf else 0.9 * s._rf[g] + 0.1 * _tc
                            if c['sdiag']: s.sdt = getattr(s, 'sdt', []) + [(g, float(s._tw[g].float().norm()), float(wq.float().norm()), float(wdec.detach().float().norm())) + (_rad(s._tw[g], outs[g]) + _rad(wdec.detach(), outs[g]) + _rad(wq, outs[g]) if c['sdrad'] else ())]   # CX96 sdiag: norm of the true wish, quantised wish and live decoder prediction at anchor steps
                            # measured cosine / relative error of the live decoder vs the (unquantised) true wish, used as the adaptive trigger proxy
                            csg = float(F.cosine_similarity(diagnostic_vector(wdec.detach()), diagnostic_vector(s._tw[g]), 0))
                            s.ema_cos[g] = csg if s.ema_cos[g] == 0.0 else (0.7 * s.ema_cos[g] + 0.3 * csg)
                            if c['actl'] and s.rb is not None and s.rb[g]: s.ac_signal(g, wdec, wq, fc, fs)
                            if c['dlog']:
                                s.dcs.setdefault(g, []).append(csg); s.dct.setdefault(g, []).append(float(F.cosine_similarity(diagnostic_vector(dtop), diagnostic_vector(s._tw[g]), 0)))
                            if c['abr']:   # Immediate anchors replace the prediction. Delayed anchors correct it on delivery by default.
                                da_ = s.wp_apply(g, d, outs) if c['wperp'] else d   # REVIEW fix 2: the predicted wish as actually applied (after wperp)
                                d = wq if c['adelay'] == 0 else anchor_prediction(d, c['abr_corr']); s._wt = c['adelay'] == 0   # CX97 abr_corr: adelay>0 keeps the predicted step and queues only the correction (true - predicted)
                                if getattr(s, '_abr_t', -1) != s.t: s._abr_t = s.t; s.abr_n = getattr(s, 'abr_n', 0) + 1   # core F84: steps where abr replaced the guess (logged per mark)
                            if c['adelay'] == 0:     # synchronous anchor (backward-locked chain on anchor steps; reference only)
                                la = anchor_fit_loss(wdec, wq); s.ploss = c['aw'] * la if s.ploss is None else s.ploss + c['aw'] * la
                                if c['dlog'] and c['dlog0']: s.dl.setdefault(g, []).append(float(la.detach()))   # core F84 `dlog0` (logging only): the no-delay path logs its decoder loss too (dcos is logged for every anchor already; the mark block below needed dl)
                                if (c['e1'] and not c['abr']) or c['e0diag']: s.efq.append((s.t, g, ins[g].detach(), (wq - (s.wp_apply(g, d, outs) if c['wperp'] else d)).detach(), wq))   # REVIEW fix 3: DA1/e1 at adelay 0 (was a no-op): the error of this step's applied wish is applied at the next step
                                if c['syncrb'] and s.rb is not None: s.rb[g].append((zl.detach(), s._dn if c['pnorm'] == 'head' else dtop, wq, None))   # core F83 / CX97 `syncrb` (opt-in; core configs set it for adelay 0): the synchronous adelay-0 anchor also stores its (z, broadcast, true wish) sample in the replay buffer, as the pipelined delivery does (before: replay never got a sample at adelay 0)
                            else:                    # PIPELINED anchor (t573u): the 4-bit wish travels one hop per step, so group g receives it adelay*(K-1-g) steps later
                                jd = s.jrng.randint(0, c['adj'] + 1) if c['adj'] > 0 else 0   # CX55 random extra delivery delay 0..adj steps
                                due = s.t + c['adelay'] * (s.K - 1 - g) + c['astale'] + jd
                                s.aq.append((due, g, zl.detach(), s._dn if c['pnorm'] == 'head' else dtop, wq, None))   # stored sample; no group ever waits
                                if c['abody'] > 0 or c['abr']: s.bq.append((due, g, ins[g].detach(), delayed_feedback(wq, da_ if c['abr'] and c['abr_corr'] else None)) + ((x,) if (g == 0 and c['abr_emb']) else ()))   # CX55 delayed-BODY variant: the late true wish is also applied to the body (current weights, stored input)
                                if (c['e1'] and not c['abr']) or c['e0diag']: s.efq.append((s.t + c['adelay'] * (s.K - 1 - g) + c['astale'] + jd, g, ins[g].detach(), (wq - (s.wp_apply(g, d, outs) if c['wperp'] else d)).detach(), wq))   # REVIEW fixes 1/2: no e1 queue under abr; error vs the applied wish   # CX86 E1/diag: error of the wish actually used
                    if s.t in s.wdiag_steps:
                        if g == 0: s._twd = s.true_wish(x, y); s.wd.append(dict(step=s.t, cos=[], cos_top=[], nrm=[]))
                        tw = s._twd[g]; s.wd[-1]['cos'].append(round(float(F.cosine_similarity(d.flatten().double(), tw.flatten().double(), 0)), 4))
                        s.wd[-1]['cos_top'].append(round(float(F.cosine_similarity(dtop.flatten().double(), tw.flatten().double(), 0)), 4)); s.wd[-1]['nrm'].append(round(float(d.norm() / tw.norm()), 4))
                        if c['rlog']:   # CX55 error-detail diagnostics (pure readout): effective rank (exp entropy of sv^2) and #components for 90 % energy of the true wish, of the broadcast, of the decoder output; and of the RESIDUAL true - decoder
                            def _er(M):
                                sv = torch.linalg.svdvals(M.reshape(-1, M.size(-1)).double()); p_ = sv ** 2 / (sv ** 2).sum(); ce = torch.cumsum(p_, 0)
                                return [round(float(torch.exp(-(p_ * torch.log(p_.clamp_min(1e-30))).sum())), 2), int((ce < 0.9).sum()) + 1]
                            if g == 0:
                                s.wd[-1]['er_top'] = _er(dtop); s.wd[-1]['er_true'] = []; s.wd[-1]['er_dec'] = []; s.wd[-1]['er_res'] = []
                            s.wd[-1]['er_true'].append(_er(tw)); s.wd[-1]['er_dec'].append(_er(d)); s.wd[-1]['er_res'].append(_er(tw - d * (tw * d).sum() / (d * d).sum().clamp_min(1e-30)))
                        if c['worc']:   # ORACLE (diagnostic): best decoder of the broadcast fitted by ridge least squares on half the batch rows, cosine on the other half (held out)
                            Bh = x.shape[0] // 2; o = {}
                            for nm, taps in (('lin', 1), ('conv4', 4), ('conv16', 16)):
                                Fz = torch.cat([F.pad(dtop[:, k:], (0, 0, 0, k)) for k in range(taps)], -1).double()    # features delta(t..t+taps-1)
                                Xa, Ya = Fz[:Bh].reshape(-1, Fz.size(-1)), tw[:Bh].reshape(-1, tw.size(-1)).double()
                                A = torch.linalg.solve(Xa.T @ Xa + 1e-6 * torch.trace(Xa.T @ Xa) / Xa.size(1) * torch.eye(Xa.size(1), device=Xa.device, dtype=Xa.dtype), Xa.T @ Ya)
                                pr = Fz[Bh:].reshape(-1, Fz.size(-1)) @ A; o[nm] = round(float(F.cosine_similarity(pr.flatten(), tw[Bh:].flatten().double(), 0)), 4)
                            o['top_heldout'] = round(float(F.cosine_similarity(dtop[Bh:].flatten().double(), tw[Bh:].flatten().double(), 0)), 4)
                            s.wd[-1].setdefault('oracle', []).append(o)
                    if g in c['orcg'] or getattr(s, '_kw_end', -1) >= s.t:   # (CX96 kswitch: warm-up window gives the exact true wish to every group) CX55 LOCALISATION diagnostic: these groups get the EXACT true wish every step (full BP pass; not a method), the rest keep the decoder
                        if getattr(s, '_orct', -1) != s.t: s._two = s.true_wish(x, y); s._orct = s.t
                        d = s._two[g]
                elif c['bc'] == 'top1': d = hop[g]
                elif c['bc'] == 'rand':
                    d = e @ s.Bm[g]; d = d * (dtop.norm() / (d.norm() + 1e-12))
                if c['bc'] == 'sbd':      # Score Broadcast & Decorrelation (Uzun et al. 2026): drive ||E[h_g score^T]||_F^2 -> 0; grad on h_t = C score_t (C: batch or EMA)
                    H = outs[g].reshape(-1, outs[g].size(-1)); Hc = (H - H.mean(0)).detach(); C = Hc.T @ E / E.shape[0]
                    if c['sbd_ema'] > 0:
                        C = s.Cema[g] * c['sbd_ema'] + (1 - c['sbd_ema']) * C if g in s.Cema else C; s.Cema[g] = C
                    d = ((E - E.mean(0)) @ C.T).view_as(outs[g]); d = d * (dtop_n / (d.norm() + 1e-12))   # exact grad of ||C||^2 wrt h (centring included)
                    if c['sbd_ent'] > 0:   # EBD/CorInfoMax-style anti-collapse: - log det Cov(h_g) (block-local, keeps the stream spread)
                        Hg = H - H.mean(0); Cv = Hg.T @ Hg / Hg.shape[0]
                        tot = tot - c['sbd_ent'] * torch.logdet(Cv + 1e-3 * torch.eye(Cv.shape[0], device=Cv.device, dtype=Cv.dtype))
                elif c['bc'] == 'dldfa':  # dLDFA (Hanut & Kadmon 2502.20580v4 s5.3): delta_g = Q_g P score, P learned by Oja; labelled baseline
                    d = ((E @ s.P.T) @ s.Q[g].T).view_as(outs[g]); d = d * (dtop_n / (d.norm() + 1e-12))
                if c['bc'] == 'ero': tot = tot + c['bw'] * (ro_logits(m, outs[g]) * e).sum()
                _d0 = d
                if c['wperp'] and c['bc'] == 'top' and g not in c['orcg'] and not (isinstance(d, float)) and not s._wt and getattr(s, '_kw_end', -1) < s.t:   # CX96 `wperp`: drop the component of the PREDICTED wish along the group output h (per token), keep the perpendicular part
                    _h = outs[g].detach(); _dp = wperp_project(d, _h)   # CX93c: fp32 + safe eps (was native-dtype, eps 1e-30); _h restored (wperp=2 below uses it)
                    if c['wperp'] == 2:   # CX96 wperp=2: put back a radial part of the TRUE mean radial fraction (running mean of per-token cos(true wish, h) from anchor steps) times the predicted wish's own norm
                        _f = getattr(s, '_rf', {}).get(g, 0.0); d = _dp + _f * d.norm(dim=-1, keepdim=True) * _h / _h.norm(dim=-1, keepdim=True).clamp_min(1e-30)
                    else: d = _dp
                if c['sdiag'] and s._sdl is not None: s._sdl[g] = d   # CX95 1a (readout only)
                if c['bc'] == 'ero': pass
                elif c['e2'] and s.e2hop: s._dl[g] = d   # CX86 E2: surrogate added after the loop (needs the wish of the group above)
                else:
                    tot = tot + body_feedback_loss(outs[g], d, c['bw'])
                    if c['sdiag']: s.sdn = getattr(s, 'sdn', []) + [(g, float(d.detach().float().norm()), float(dtop.norm()) if c['bc'] == 'top' else 0.0, float(outs[g].detach().float().pow(2).mean().sqrt()), float(outs[-1].detach().float().pow(2).mean().sqrt())) + (_rad(_d0, outs[g]) if c['sdrad'] else ())]   # CX96 sdiag: norm of the wish actually applied to group g (decoder output) and of the broadcast dtop
            if c['e2'] and s.e2hop:   # CX86 E2 neighbour 1-hop: exact Jacobian of group g+1 applied to group g+1's decoder wish (dtop for the top group)
                for g in range(s.K - 1):
                    st_ = s._broadcast_for_group(g + 1, broadcast) if g + 1 == s.K - 1 else s._dl[g + 1]
                    hp = torch.autograd.grad((outs[g + 1] * st_).sum(), ins[g + 1], retain_graph=True)[0].detach()
                    if c['e2bits']: hp = quant(hp, c['e2bits'], s.e2gen)
                    s.e2_bits += ((c['e2bits'] * outs[g].size(-1) + 16) if c['e2bits'] else 16 * outs[g].size(-1)) * x.numel()
                    if getattr(s, '_twt', -1) == s.t and s._tw[g] is not None:
                        s.e2c.setdefault(g, []).append(float(F.cosine_similarity(hp.flatten().double(), s._tw[g].flatten().double(), 0)))
                    tot = tot + c['bw'] * (outs[g] * hp).sum()
            if c['sdiag'] and s.prox is not None and c['bc'] == 'top':   # CX95 1a: exact one-hop wish vs the receiver's decoder wish (diagnostic only)
                for g in range(s.K - 1):
                    st_ = s._broadcast_for_group(g + 1, broadcast) if g + 1 == s.K - 1 else s._sdl[g + 1]
                    hp = torch.autograd.grad((outs[g + 1] * st_).sum(), ins[g + 1], retain_graph=True)[0].detach()
                    sdiag_cut(s, g, hp, s._sdl[g], s._tw[g] if (getattr(s, '_twt', -1) == s.t and s._tw[g] is not None) else None)
            if c['e3'] and s.prox is not None and c['bc'] == 'top' and s.t % c['e3'] == 0:   # CX86 E3: 1-bit scaled-sign true wish of the bottom e3n cuts
                nb = list(range(min(c['e3n'], s.K - 1)))
                if getattr(s, '_twt', -1) == s.t and all(s._tw[i] is not None for i in nb): tw3 = s._tw
                else: tw3 = s.true_wish(x, y, nb); s.e3_tw += 1
                for g in nb:
                    w_ = tw3[g]; sg = torch.sign(w_) * w_.abs().mean(-1, keepdim=True)
                    s.e3_bits += (outs[g].size(-1) + 16) * x.numel()
                    s.e3q.append((s.t + c['adelay'] * (s.K - 1 - g), g, outs[g].detach(), s._broadcast_for_group(g, broadcast), sg))
        if c['pt_w'] > 0:    # block-local PAST-token auxiliary: block output at t must decode x_{t-k} through the read-only readout (zero trainable params)
            gs = range(1, s.K - 1) if c['pt_groups'] == 'mid' else range(0, s.K - 1); pl = []
            for g in gs:
                T = x.shape[1]
                z = ro_logits(m, outs[g]) if c['pt_head'] == 'ro' else m.pt_head(m.norm._norm(outs[g].float()).type_as(outs[g]))
                for k in c['pt_lags']:
                    l_ = F.cross_entropy(z[:, k:].reshape(-1, z.size(-1)), x[:, :T - k].reshape(-1)); tot = tot + c['pt_w'] * l_ / len(c['pt_lags']); pl.append(float(l_))
            info['pt_loss'] = pl
        if switch and s.t % c['anc'] == 0:
            s.stage_anchor = (ins[-1].detach(), broadcast.detach(), s._tw[-1])
        return tot, Lf, info
    def wp_apply(s, g, d, outs):   # REVIEW fix 2: the wperp projection exactly as the wperp branch applies it (same fp32 helper, same _rf); used for the abr_corr / e1 corrections
        c = s.c
        if not c['wperp'] or c['bc'] != 'top' or g in c['orcg'] or isinstance(d, float): return d
        _h = outs[g].detach(); _dp = wperp_project(d, _h)
        if c['wperp'] == 2:
            _f = getattr(s, '_rf', {}).get(g, 0.0); return _dp + _f * d.norm(dim=-1, keepdim=True) * _h / _h.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        return _dp
    def ac_signal(s, g, wdec, wq, fc, fs):   # CX78 (ported CX103): fresh vs fit cosine for cut g (no RNG, no param grads)
        z_, dt_, wq_, hi_ = s.rb[g][-1]; zz = z_.detach().requires_grad_(True); at_ = s.prox[g].blk.attention if hasattr(s.prox[g], 'blk') else None
        fl_ = getattr(at_, 'flash', None)
        if fl_ is not None: at_.flash = True   # memory-safe attention for this diagnostic forward (124M T=1024); restored below
        yy = s.prox[g](zz, fc[:zz.shape[1]], fs[:zz.shape[1]], hi_)
        wf = torch.autograd.grad((yy * dt_).sum(), zz)[0]; del yy
        if fl_ is not None: at_.flash = fl_
        s.ac['fr'].append(float(F.cosine_similarity(wdec.detach().flatten().double(), wq.flatten().double(), 0)))
        s.ac['fi'].append(float(F.cosine_similarity(wf.detach().flatten().double(), wq_.flatten().double(), 0)))
    def ac_update(s):   # CX78: one decision every acdw steps
        c, a = s.c, s.ac; t = s.t; N = s.nsteps; KL = c['aklev']; old = (a['ak'], a['rep'])
        R = fr = fi = None
        if a['fr']:
            fr, fi = float(np.mean(a['fr'])), float(np.mean(a['fi'])); R = (1 - fr) / max(1e-6, 1 - fi) if c['acsig'] == 'ratio' else (1 - fr)
        a['fr'], a['fi'] = [], []
        if c['actl'] == 'ramp':
            a['ak'] = int(round(KL[0] + (KL[-1] - KL[0]) * min(1.0, t / N)))
        elif c['actl'] in ('k', 'kr') and R is not None:
            wend = int(c['acwarm'] * N)
            if t <= wend:
                if t > wend // 2: a['w0'].append(R)
            else:
                if a['r0'] is None: a['r0'] = float(np.mean(a['w0'])) if a['w0'] else R
                elif a['lvl'] == 0: a['r0'] = 0.8 * a['r0'] + 0.2 * R
                nl = len(KL) + (len(c['arlev']) if c['actl'] == 'kr' else 0)
                if R <= a['r0'] * (1 + c['aclo']) and a['lvl'] < nl - 1: a['lvl'] += 1
                elif R > a['r0'] * (1 + c['achi']) and a['lvl'] > 0: a['lvl'] -= 1
                L_ = a['lvl']; a['ak'] = KL[min(L_, len(KL) - 1)]; a['rep'] = c['repe'] if L_ < len(KL) else c['arlev'][L_ - len(KL)]
        a['sig'].append(dict(t=t, R=None if R is None else round(R, 5), fresh=None if fr is None else round(fr, 5), fit=None if fi is None else round(fi, 5), r0=None if a['r0'] is None else round(a['r0'], 5), lvl=a['lvl'], K=a['ak'], repe=a['rep']))
        if (a['ak'], a['rep']) != old:
            a['trace'].append(dict(t=t, K=a['ak'], repe=a['rep'], R=a['sig'][-1]['R'], r0=a['sig'][-1]['r0'])); print('ACTL', json.dumps(a['trace'][-1]), flush=True)
    def param_groups(s):
        m = s.m
        if s.c['share']: return [list(m.layers[0].parameters()), [m.output.weight, m.norm.weight]]   # one shared unit: local signals of all groups pool in it
        P = [[p for li in grp for p in m.layers[li].parameters()] for grp in s.G]
        return P + [[m.output.weight, m.norm.weight] + (list(m.pt_head.parameters()) if hasattr(m, 'pt_head') else [])]          # last unit = readout (= tied embedding) + final norm

def body_heads(cfg):
    """Default geometry is checkpoint-compatible, including tiny historical models."""
    d = cfg['dim']
    if 'body_head_dim' not in cfg:
        return max(1, d // 16), max(1, d // 32)
    width = cfg['body_head_dim']
    if type(width) is not int or width <= 0 or width % 2 or d % (2 * width):
        raise ValueError('body_head_dim must be positive and even, with dim divisible by twice body_head_dim for 2:1 GQA')
    return d // width, d // (2 * width)


def check_body_resume(saved, current, requested=None):
    # A guard fallback intentionally drops prediction and restores the body only
    # or finishes with BP. Ordinary resumes must preserve the trained learner.
    rollback = (current.get('gd_depth', 0) and not current.get('stage_predict_after')
                and (current.get('gd_body') or current.get('bpfin')))
    if not rollback and (saved or {}).get('stage_predict_after', 0) != current.get('stage_predict_after', 0):
        raise ValueError('stage_predict_after changed across resume')
    if current.get('stage_predict_after') and any(saved.get(k) != current.get(k)
                                                   for k in ('anc', 'K', 'cuts', 'nl', 'dim')):
        raise ValueError('Stage predictor layout or anchor period changed across resume')
    if saved and bool(saved.get('af_raw')) != bool(current.get('af_raw')):
        raise ValueError('cannot switch AF-Raw on or off across resume')
    if saved and current.get('af_raw') and any(saved.get(k) != current.get(k)
                                              for k in ('adelay', 'anc', 'K', 'cuts')):
        raise ValueError('AF-Raw anchor timing or layout changed across resume')
    # Old network checkpoints omitted wperp when projection was off.
    if (saved and requested is not None and requested.get('wperp') is None
            and (saved.get('wperp') or 0) != current.get('wperp', 0)):
        raise ValueError("Checkpoint projection differs from the default. Set wperp explicitly "
                         f"to resume (saved wperp={saved.get('wperp') or 0}).")
    if saved and body_heads(saved) != body_heads(current):
        raise ValueError('body_head_dim changed across resume, start a new model')


def diagnostic_vector(tensor):
    flat = tensor.detach().flatten()
    return (flat.cpu() if flat.device.type == 'mps' else flat).double()


def build(cfg, *, keep_layers=None):
    require_llama(cfg)
    torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed'])
    d = cx16.load_tok('bpe4096'); V = d['V']
    heads, kv = body_heads(cfg)
    m = Transformer(ModelArgs(dim=cfg['dim'], n_layers=cfg['nl'], n_heads=heads, n_kv_heads=kv, vocab_size=V, multiple_of=4, max_seq_len=cfg['L'], dropout=0.0, qknorm=bool(cfg.get('qknorm', 0))), keep_layers=keep_layers)
    if cfg['pt_w'] > 0 and cfg['pt_head'] == 'learned':      # learned linear past-token head (shared by all blocks, discarded after training; 'aux head' as in Moon 2026)
        m.pt_head = torch.nn.Linear(cfg['dim'], V, bias=False); torch.nn.init.normal_(m.pt_head.weight, std=0.02)
    if cfg['ls'] > 0:                        # learned per-block branch gain (LayerScale-style, inside the block; init cfg['ls']); ls=0 -> untouched
        import types
        d_ = cfg['dim']
        for l in {id(l): l for l in m.layers}.values():
            l.ls_a = torch.nn.Parameter(torch.full((d_,), float(cfg['ls']))); l.ls_f = torch.nn.Parameter(torch.full((d_,), float(cfg['ls'])))
            def _fw(self, x, fc, fs):
                h = x + self.ls_a * self.attention.forward(self.attention_norm(x), fc, fs)
                return h + self.ls_f * self.feed_forward.forward(self.ffn_norm(h))
            l.forward = types.MethodType(_fw, l)
    if cfg['share']:                         # SHARED-WEIGHT body (t541u): one block applied nl times (Universal-Transformer/NCA style)
        for i in range(1, cfg['nl']): m.layers[i] = m.layers[0]
    cut_wrap(m, cfg)   # CX104 opt-in cutnorm (off: returns [] and touches nothing)
    return d, m.to(cfg['device'])


# ---------------- CX58 checkpoint spec (CHECKPOINT_SPEC.md, Ondrej 7 Dec 22:47 CET). All opt-in (ckx / resume / losslog); pure I/O + no-RNG autograd reads.
LOCAL_STATE = ('bq', 'ac', 't', 'n_anc_steps', 'n_anc_cuts', 'ema_cos', 'last_anc', 'anc_work', 'anc_bits', 'last_arr', 'n_stall', 'nxt', 'wd', 'n_bp_final', 'bp_t0')
def code_hash():
    import hashlib; h = {}
    for f in ('solcore.py', 'sol.py', 'cx16.py', 'model.py'):
        fp = os.path.join(HERE, f)
        if os.path.exists(fp):
            with open(fp, 'rb') as stream:
                h[f] = hashlib.sha256(stream.read()).hexdigest()
    return h
def probe_batch(d, B, L):
    """fixed held-out probe pack: dev docs (prefix+scored) concatenated, first B windows of L+1 tokens (IDs = start offsets)"""
    dv = np.concatenate([np.concatenate([np.asarray(a), np.asarray(b)]) for a, b in zip(d['dev_prefix'], d['dev_scored'])]).astype(np.int64)
    offs = [i * (L + 1) for i in range(B)]; xy = np.stack([dv[o:o + L + 1] for o in offs]); return xy, offs
def zdiag_sp(m, loc, d, dev, s_, xmark):
    """CX93c opt-in `zdiag` (single-process; readout only, no RNG: CPU+CUDA RNG state saved/restored, dropout off): at an eval mark, on a fixed dev probe batch (2 windows):
    per cut (bottom -> top): hidden RMS and max|z| of the group output h; radial readout cos(wish, h) and radial energy fraction <w,h>^2/(|w|^2|h|^2) for the decoder's predicted wish and the true wish."""
    import json as _j
    rs_cpu = torch.get_rng_state(); rs_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    was_training = m.training; rec = dict(step=s_, x=xmark)
    try:
        m.eval()
        xy, _ = probe_batch(d, 2, loc.c['L']); xy = torch.from_numpy(xy).to(dev); x, y = xy[:, :-1].contiguous(), xy[:, 1:].contiguous(); T = x.shape[1]; fc, fs = m.freqs_cos[:T], m.freqs_sin[:T]
        h = m.tok_embeddings(x); hs = []
        for li in range(len(m.layers)): h = m.layers[li](h, fc, fs); hs.append(h)
        lg = m.output(m.norm(hs[-1])); Lf = F.cross_entropy(lg.view(-1, lg.size(-1)), y.view(-1), ignore_index=-1)
        cuts = [hs[grp[-1]] for grp in loc.G]
        rec['rms'] = [round(float((o.detach().float() ** 2).mean().sqrt()), 4) for o in cuts]
        rec['maxz'] = [round(float(o.detach().float().abs().max()), 2) for o in cuts]
        _cw = [l_ for l_ in m.layers if isinstance(l_, CutLayer)]
        if _cw: rec['pre_rms'] = [round(float(l_.pre_rms), 4) for l_ in _cw]; rec['pre_maxz'] = [round(float(l_.pre_max), 2) for l_ in _cw]   # CX104 cutnorm: RMS / max|h| BEFORE the cut norm (rms/maxz above are post-norm)
        gs = torch.autograd.grad(Lf, hs); dtop = gs[-1].detach()
        if loc.prox is not None:
            rp, rt, ef_p, ef_t = [], [], [], []
            for g in range(loc.K - 1):
                hc = cuts[g].detach()
                zl = hc.clone().requires_grad_(True); yp = loc.prox[g](zl, fc, fs, None)
                wp = torch.autograd.grad((yp * dtop).sum(), zl)[0].detach()
                tw = gs[loc.G[g][-1]].detach()
                if loc.c.get('wperp') == 1:   # CX93c: the wish actually applied under wperp=1 (radial part removed per token; same fp32 safe projection as training)
                    wp = wperp_project(wp, hc)
                for w_, r_, e_ in ((wp, rp, ef_p), (tw, rt, ef_t)):
                    cs_, _, _ = _rad(w_, hc); r_.append(round(cs_, 5))
                    e_.append(round(float((w_.float() * hc.float()).sum() ** 2 / ((w_.float() ** 2).sum() * (hc.float() ** 2).sum()).clamp_min(1e-30)), 6))
            rec['rad_cos_pred'] = rp; rec['rad_efrac_pred'] = ef_p; rec['rad_cos_true'] = rt; rec['rad_efrac_true'] = ef_t
        m.zero_grad(set_to_none=True)
    except Exception as e_:
        rec['error'] = repr(e_)[:300]
    finally:
        if was_training: m.train()
        torch.set_rng_state(rs_cpu)
        if rs_cuda is not None: torch.cuda.set_rng_state_all(rs_cuda)
    print('CX93C zdiag', _j.dumps(rec), flush=True)
    return rec

def probe_grads(m, loc, xy, dev):
    """true BP gradient dL/dh at every layer boundary (layers 0..nl-2) and the decoder's predicted wish at each cut, fp16 on cpu"""
    xy = torch.from_numpy(xy).to(dev); x, y = xy[:, :-1].contiguous(), xy[:, 1:].contiguous(); T = x.shape[1]; fc, fs = m.freqs_cos[:T], m.freqs_sin[:T]
    h = m.tok_embeddings(x); hs = []
    for li in range(len(m.layers)): h = m.layers[li](h, fc, fs); hs.append(h)
    lg = m.output(m.norm(hs[-1])); Lf = F.cross_entropy(lg.view(-1, lg.size(-1)), y.view(-1), ignore_index=-1)
    gs = torch.autograd.grad(Lf, hs)
    out = dict(loss=float(Lf), true=[g.detach().half().cpu() for g in gs[:-1]], dtop=gs[-1].detach().half().cpu(), cut_layers=[grp[-1] for grp in loc.G[:-1]], pred=[])
    if loc.c.get('stage_predict_after') and loc.t > loc.c['stage_predict_after']:
        pred = loc.predicted_broadcast(hs, gs[-1], fc, fs)
        out['pred'] = [pred.half().cpu()] * (loc.K - 1)
    elif loc.prox is not None:
        dtop = gs[-1].detach()
        for g in range(loc.K - 1):
            zl = hs[loc.G[g][-1]].detach().requires_grad_(True); yp = loc.prox[g](zl, fc, fs, None)
            if loc.c['pnorm'] == 'head': raise NotImplementedError('probe for pnorm head')
            out['pred'].append(torch.autograd.grad((yp * dtop).sum(), zl)[0].detach().half().cpu())
    m.zero_grad(set_to_none=True); return out
def gpu_util():
    try:
        import subprocess; return subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits']).decode().strip()
    except Exception: return None

def reinit_layers(m, opt, layers):
    """REPAIR probe (t542u): re-initialise the given layers exactly like model.py's init and drop their AdamW state"""
    nl = m.params.n_layers
    with torch.no_grad():
        for li in layers:
            for pn, p in m.layers[li].named_parameters():
                if pn.endswith('norm.weight'): p.fill_(1.0)
                elif pn.endswith('w3.weight') or pn.endswith('wo.weight'): torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * nl))
                else: torch.nn.init.normal_(p, mean=0.0, std=0.02)
                opt.state.pop(p, None)

def evaluate(m, st, nch, L, dev):
    return evaluate_ps(m, st, nch, L, dev)[0]


@torch.no_grad()
def evaluate_ps(m, st, nch, L, dev):
    """Score every post-prefix token once. FineWeb's historical nch counts bytes."""
    if nch <= 0 or L < 1:
        raise ValueError("evaluation requires positive length and denominator")
    if any(p.dtype != torch.float32 for p in m.parameters()):
        raise ValueError("evaluation requires FP32 model weights")
    training = m.training
    device = torch.device(dev)
    precision = torch.get_float32_matmul_precision()
    bits = []
    try:
        m.eval()
        if device.type == 'cuda':
            torch.set_float32_matmul_precision('highest')
        with torch.autocast(device.type, enabled=False):
            for a, prefix in st:
                if not 1 <= prefix < len(a):
                    raise ValueError("need a prefix and at least one target")
                x = torch.as_tensor(a, device=device, dtype=torch.long)
                done, start, losses = prefix, 0, []
                while done < len(a):
                    # L inputs predict L targets, including the final token at L.
                    end = min(start + L + 1, len(a))
                    if end > done:
                        h = m.hidden(x[None, start:end-1])[0, done-start-1:]
                        for chunk in h.split(128):
                            target = x[done:done+len(chunk)]
                            losses.append(F.cross_entropy(m.output(chunk), target, reduction='none'))
                            done += len(chunk)
                    start += max(1, L // 2)
                nats = torch.cat(losses).cpu().double().sum().item()
                if not math.isfinite(nats):
                    raise ValueError("non-finite evaluation loss")
                bits.append(nats / math.log(2))
        if not bits:
            raise ValueError("empty evaluation split")
        return math.fsum(bits) / nch, dict(bits=bits)
    finally:
        if device.type == 'cuda':
            torch.set_float32_matmul_precision(precision)
        m.train(training)


def cosdiag(loc, x, y, P):
    """cosine of the local update (current .grad) to the true BP gradient of the final CE, per unit; restores .grad"""
    m = loc.m; saved = [[p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in u] for u in P]
    m.zero_grad(set_to_none=True); m(x, y); m.last_loss.backward()
    out = []
    for u, sv in zip(P, saved):
        a = torch.cat([g.flatten() for g in sv]); b = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in u])
        out.append(round(float(F.cosine_similarity(a, b, 0, 1e-20)), 4))
    for u, sv in zip(P, saved):
        for p, g in zip(u, sv): p.grad = g
    return out

def window_permutation(token_count, length, required_windows, seed):
    windows = (token_count - 1) // length
    if required_windows > windows:
        raise ValueError(f"not enough unique windows: need {required_windows}, have {windows} (tokens {token_count}, window length {length}); "
                         f"perm=1 needs a shard with at least steps*B non-overlapping windows")
    return np.random.RandomState(seed + 9091).permutation(windows)


def window_sampler(n_tokens, length, B, steps, seed, R=1, rid=0, perm=1):
    """Data order of ONE replica (10 Dec 2026 fix: the AF network trainer sampled windows WITH replacement; the backprop control uses perm=1).
    Returns ix(s) = start offsets (token positions) of the B windows of step s (1-based). Every pipeline stage of a replica calls this with the same
    arguments, so all stages see identical windows. perm=1: non-repeating, non-overlapping windows, permutation of the replica's own shard seeded with
    seed + 7919 * rid (exactly diloco.py: window_permutation(len(shard_r), L, steps*B, seed + 7919*r)); indexed by the absolute step, so a resume at step s0
    continues the same order; raises ValueError when the shard has fewer than steps*B windows. perm=0: the old with-replacement draws (R==1: global np.random,
    R>1: RandomState(seed + 7919*rid)), bit-identical to the previous solnet code."""
    if perm:
        pm = window_permutation(n_tokens, length, steps * B, seed + (7919 * rid if R > 1 else 0))
        assert (pm[:steps * B].max() * length + length + 1) <= n_tokens, 'window past the end of the shard'
        return lambda s: pm[(s - 1) * B:s * B] * length
    rng = np.random if R == 1 else np.random.RandomState(seed + 7919 * rid)
    IX = [rng.randint(0, n_tokens - length - 1, B) for _ in range(steps)]
    return lambda s: IX[s - 1]


def body_lr(peak, step, steps, warmup, floor):
    if step <= warmup:
        return peak * (step / warmup)
    phase = math.pi * (step - warmup) / max(1, steps - warmup)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(phase)))


def train(cfg, out=None):
    c = resolve_local_config(cfg); torch.set_num_threads(c['threads']); dev = c['device']
    _le = single_layout_error(c)   # F96 / REVIEW_1 #2: shared with diloco / cx59run
    if _le: raise SystemExit(_le)
    auto_rfdfix(c, 'solcore')
    d, m = build(c); st = cx16.streams_of(d, c['split']); nch = cx16.nchar_scored(d, c['split'])
    if c.get('init_from'):   # AF124M 100x->110x backprop-control continuation: start from a weights-only state_dict (fresh AdamW; pair with lr_hold + wu)
        _sd0 = torch.load(c['init_from'], map_location='cpu', weights_only=True); _mk = m.load_state_dict(_sd0, strict=True); print(json.dumps(dict(INIT_FROM=c['init_from'], tensors=len(_sd0))), flush=True); del _sd0
    tr = np.load(c['train'], mmap_mode='r')
    if c['embdet']:   # CX55 diagnostic/fix: input-side embedding gets NO gradient (output of tok_embeddings detached); the tied matrix still learns through the exact readout gradient
        m.tok_embeddings.register_forward_hook(lambda mod, inp, out: out.detach())
    loc = Local(m, c); P = loc.param_groups(); loc.P_ = P; loc.e1s = int(c['e1x0'] * c['unit'] // (c['B'] * c['L']))
    loc.wdiag_steps = set()
    npar = sum(p.numel() for p in m.parameters()); nemb = m.tok_embeddings.weight.numel()
    if c['kthr'] > 0 or c['e4']: opt = torch.optim.AdamW([dict(params=u) for u in P], lr=c['lr'], betas=(0.9, 0.95), weight_decay=0.1)   # CX55 soft cap: per-unit lr groups (same AdamW math)
    else: opt = torch.optim.AdamW(m.parameters(), lr=c['lr'], betas=(0.9, 0.95), weight_decay=0.1)
    if c.get('stage_predict_after'):
        loc.body_opt = opt
    B, L, UNIT, BX = c['B'], c['L'], c['unit'], c['bx']; TOK = int(BX * UNIT); steps = TOK // (B * L); wu = max(1, steps // 20) if c['wu'] <= 0 else int(c['wu'])
    marks = {int(k * UNIT // (B * L)): k for k in (1, 2, 5, 10, 20, 40) if k <= BX}; marks[steps] = BX
    for f in c['evalfr']: marks.setdefault(max(1, int(f * steps)), round(f * BX, 4))
    kill_s = int(c['kill']['at'] * steps) if c['kill'] else -1; kills = []
    if c['kill']:
        for f in (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3): marks.setdefault(min(steps, kill_s + max(1, int(f * steps))), 'post%g' % f)
    diag = set(int(f * steps) for f in c['diag']); loc.wdiag_steps = set(max(1, int(f * steps)) for f in c['wdiag']); curve = []; cos = []; t0 = time.time(); ev_s = 0.0
    if c['actl']: loc.nsteps = c['achor'] or steps   # CX78/CX103 controller horizon (single-process; diloco sets it per replica)
    loc.bp_t0 = int((1 - c['bpfin']) * steps) + 1 if c['bpfin'] > 0 else 10 ** 12; loc.n_bp_final = 0
    # CX82 opt-in schedules (x marks -> steps with the same rounding as the marks); all OFF by default
    loc.anc_sched = sorted((int(x_ * UNIT // (B * L)), int(n_)) for x_, n_ in c['ancs']) if c['ancs'] else []
    loc.repoff_s = int(c['repoff'] * UNIT // (B * L)) if c['repoff'] else 0
    p2 = c['plr2']; p2s = int(p2['x0'] * UNIT // (B * L)) if p2 else 0
    RT = None; plr_on = True; ev_chars = None; tlw = []
    if c['steer']:   # CX83 live schedule steering (single process = its own reader)
        RT = SL.SteerRT(c['steer'], SL.Geo(UNIT, B, L, 1, steps), 'core'); RT.resolved_log()
        ev_chars = [int(d['toklen'][a[pl:]].sum()) for a, pl in st]
        if RT.eval_every:
            for k_ in range(RT.eval_every, steps + 1, RT.eval_every): marks.setdefault(k_, round(k_ * B * L / UNIT, 4))
    if c['device'] == 'cuda' and torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
    if c['perm']:
        _pm = window_permutation(len(tr), L, steps * B, c['seed'])
    s0 = 0; step_losses = []; _sd = []; _att = []; _cnl = []
    CK = None; GD = None
    import bguard as _BG
    if c['ck'] or c['resume'] or _BG.on(c):
        import solckpt as CK
        CK.init(c, out, loc, m, opt, d, tr, dev); CK.G['steer_rt'] = RT
    if c['resume']:
        s0, curve = CK.load(c['resume'], loc, m, opt, requested=cfg)
        add_deep(loc, c)   # CX82 A10 (after resume so the snapshot's decoder/optimizer load unchanged)
        if c['kswitch']: loc._kw_end = s0 + int(c['kwarm'])   # CX96 kswitch: stage-merge warm-up window = steps s0+1 .. s0+kwarm
        if c['bpfin'] > 0: loc.bp_t0 = int((1 - c['bpfin']) * steps) + 1   # CX82 fix: the snapshot's anchor_state carries the OLD bp_t0 (1e12); a resumed bpfin arm must use its own
    add_attach(loc, c)   # CX82 A11/A12 (after the resume load if any; skips modules already present; no-op without pattach)
    if RT is not None:
        sst = CK.G.get('steer_state') if (CK is not None and c['resume']) else None
        if sst:
            RT.load_state(sst)
            FK = (c['steer'] or {}).get('fork')
            if FK and int(FK['step']) == s0: RT.fork_reset(s0, FK.get('record'))   # CX84 (H1)
            RT.read_new(s0, replay=True)   # restore the version chain; replay versions accepted before the kill / written by a fork
        else: RT.init_fresh((c['steer'] or {}).get('initial'))
        if c['reseed']: RT.reseed = c['reseed']   # CX84 (M1): saved with the steering state of every checkpoint
        if c['reseed'] and c['resume'] and getattr(RT, 'reseed_ck', None) != c['reseed']:   # noise-control branch: same state, different stochastic-rounding / replay draws (CX84 M1: once)
            if getattr(loc, 'qgen', None) is not None: loc.qgen.manual_seed(c['seed'] + 4242 + 7919 * int(c['reseed']))
            if getattr(loc, 'rrng', None) is not None: loc.rrng = np.random.RandomState(c['seed'] + 5577 + 7919 * int(c['reseed']))
            RT.log('RESEED', salt=int(c['reseed']))
        RT.write_state(s0)
    ckl = c['ck'] if isinstance(c['ck'], list) else []
    ckm = {int(k * UNIT // (B * L)): k for k in ckl}; ckm[steps] = BX
    if _BG.on(c): GD = _BG.Guard(c, steps, UNIT, B, L, out)   # core F90 blow-up guard (reads + rolling checkpoints only until it fires)
    if GD is not None and GD.ref:   # fixed-reference probe (gd_ref, default on): the window ratios read ONE held-out sequence through the current model
        if getattr(m.params, 'dropout', 0.0):
            GD.ref = False; print('GUARD_REF_OFF dropout > 0 (the reference forward would consume RNG); legacy live-batch window ratios', flush=True)
        else:
            _rw = torch.from_numpy(_BG.reference_window(d, L, tr)).to(dev); _rx = _rw[None, :-1].contiguous()
            def _gd_ref():
                sv_ = (loc._gd_rms, loc._gd_alog); cl_ = [(l_, l_.pre_rms, l_.pre_max) for l_ in m.layers if isinstance(l_, CutLayer)]
                try:
                    with torch.no_grad():
                        _, outs_ = loc.body(_rx); loc._gd_probe(_rx, outs_)
                    return dict(rms=list(loc._gd_rms), alog=list(loc._gd_alog or []))
                finally:   # read-only: the live readings and the CutLayer records are restored
                    loc._gd_rms, loc._gd_alog = sv_
                    for l_, pr_, pm_ in cl_: l_.pre_rms = pr_; l_.pre_max = pm_
            GD.ref_fn = _gd_ref
    ck_on = bool(ckl)
    if RT is not None and c['steer'].get('ck_every') and CK is not None:
        ce_ = SL.resolve_len(c['steer']['ck_every'], RT.geo); ck_on = True
        for k_ in range(ce_, steps + 1, ce_): ckm.setdefault(k_, round(k_ * B * L / UNIT, 6))
    ckset = {}; losses = []; s_start = 1
    if c.get('ckx'):
        ckset = {int(k * UNIT // (B * L)): k for k in c['ckx'] if k <= BX}; ckset[steps] = BX
        pxy, poffs = probe_batch(d, B, L)
        if out: torch.save(dict(xy=torch.from_numpy(pxy), offsets=poffs, source='dev docs concatenated (prefix+scored), windows of L+1'), out[:-5] + '_probe_batch.pt')
    if c.get('resume58'):     # CX58 (merged core: key renamed resume -> resume58; 'resume' = CX60/CX82 ckpt): resume from a full checkpoint (all state incl. RNG and data position = numpy global RNG)
        ck = torch.load(c['resume58'], map_location=dev, weights_only=False)
        check_body_resume(ck.get('cfg'), c, cfg)
        if c.get('stage_predict_after'):
            loc.stage_predictor.load_state_dict(ck['stage_predictor'])
        m.load_state_dict(ck['body']); opt.load_state_dict(ck['body_opt'])
        if loc.prox is not None:
            [p_.load_state_dict(sd) for p_, sd in zip(loc.prox, ck['decoders'])]; loc.popt.load_state_dict(ck['decoder_opt'])
            resume_plr_from_cfg(loc.popt, c, 'solcore')   # spike probe 10 Dec 2026: the checkpoint's popt lr silently overrode the cfg plr
            if loc.rb is not None:
                queues = checked_replay(c, ck.get('replay'), len(loc.rb), ck['local'], 'solcore resume58')
                for q, items in zip(loc.rb, queues): q.clear(); q.extend(items)
            loc.aq = list(ck['aq'])
        for k_, v_ in ck['local'].items(): setattr(loc, k_, v_)
        R_ = ck['rng']; import random as _r; _r.setstate(R_['python']); np.random.set_state(R_['numpy']); torch.set_rng_state(R_['torch'].cpu())
        if R_['cuda'] is not None: torch.cuda.set_rng_state_all([t_.cpu() for t_ in R_['cuda']])
        if R_.get('qgen') is not None: loc.qgen.set_state(R_['qgen'].cpu())
        if R_.get('rrng') is not None: loc.rrng.set_state(R_['rrng'])
        if R_.get('jrng') is not None: loc.jrng.set_state(R_['jrng'])
        curve = ck['metrics']['curve']; cos = ck['metrics']['cos']; s_start = ck['step'] + 1
        if c.get('resume_stop'): steps_stop = c['resume_stop']
    if s_start > 1: s0 = s_start - 1   # merged core: CX58 resume58 start step
    if GD is not None and GD.ckx and not (c['resume'] or c.get('resume58')):
        # Keep the initial state until the first post-update checkpoint passes.
        GD._ck(0, loc, CK, m, opt, curve, opt.param_groups[0]['lr'], ckm if ck_on else {})
    completed_steps = s0
    for s in range(s0 + 1, steps + 1):
        if c.get('resume_stop') and s > c['resume_stop']: break
        if RT is not None:   # CX83: live-edit poll (reader = this process) + the knobs of this step
            if RT.poll_due(s): RT.apply_payload(RT.read_new(s), s)
            loc.sk = RT.knobs(s)
        _wu = int(loc.sk['wu']) if (RT is not None and 'wu' in loc.sk) else wu; _lf = loc.sk['lrfloor'] if (RT is not None and 'lrfloor' in loc.sk) else c['lrfloor']   # CX83 steer wu / lrfloor (absent = legacy)
        lr_s = (c['lr'] * min(1.0, s / _wu)) if c.get('lr_hold') else body_lr(c['lr'], s, steps, _wu, _lf)   # lr_hold: linear warmup to lr, then constant (no cosine)
        for group in opt.param_groups:
            group['lr'] = lr_s
        if c['e4'] and loc.ema_cos is not None and s >= int(c['e4x0'] * UNIT // (B * L)):   # CX86 E4 (e4x0: brake only from x0) trust brake: lr *= clamp(anchor cosine EMA, e4lo, 1) per decoder-driven group
            for g_ in range(loc.K - 1): opt.param_groups[g_]['lr'] = lr_s * (min(1.0, max(c['e4lo'], loc.ema_cos[g_])) if loc.ema_cos[g_] != 0.0 else 1.0)
        if c['plrs'] != 'const' and loc.prox is not None:   # CX55 decoder-lr schedule: cos = follow the body's warmup+cosine; warm = body warmup then constant; cos10 = cosine with a 10 % floor
            fr = lr_s / c['lr']; pm = fr if c['plrs'] == 'cos' else (min(1.0, s / wu) if c['plrs'] == 'warm' else max(0.1, fr))
            [g.__setitem__('lr', c['plr'] * pm) for g in loc.popt.param_groups]
        if p2 and loc.prox is not None and s >= p2s:   # CX82 decoder-lr schedule from x0: 'const' = plr*mult; 'cos' = plr*(floor+(1-floor)*cosine from x0 to the end)
            if p2['mode'] == 'const': lp_ = c['plr'] * p2['mult']
            else: lp_ = c['plr'] * (p2['floor'] + (1 - p2['floor']) * 0.5 * (1 + math.cos(math.pi * (s - p2s) / max(1, steps - p2s))))
            [g.__setitem__('lr', lp_) for g in loc.popt.param_groups]
        if RT is not None:   # CX83 steered multipliers (absent knob = legacy path untouched)
            if 'lr_mult' in loc.sk: lr_s = lr_s * loc.sk['lr_mult']; [g.__setitem__('lr', lr_s) for g in opt.param_groups]
            if loc.prox is not None:
                if 'plr_mult' in loc.sk: [g.__setitem__('lr', c['plr'] * loc.sk['plr_mult']) for g in loc.popt.param_groups]; plr_on = True
                elif plr_on and c['plrs'] == 'const' and not p2: [g.__setitem__('lr', c['plr']) for g in loc.popt.param_groups]; plr_on = False
        if c['perm']:   # CX60: non-repeating data order (permutation built once before the loop, so a resumed run uses the same order)
            ix = _pm[(s - 1) * B: s * B] * L
        else: ix = np.random.randint(0, len(tr) - L - 1, B)
        xy = torch.from_numpy(np.stack([tr[i:i + L + 1] for i in ix]).astype(np.int64)).to(dev)
        x, y = xy[:, :-1].contiguous(), xy[:, 1:].contiguous()
        if GD is not None: loc._gd_due = GD.due(s)
        if loc.K == 1 and c['bc'] == 'none':
            if GD is not None and loc._gd_due:
                outputs = []
                hook = m.layers[-1].register_forward_hook(
                    lambda module, args, output: outputs.append(output.detach()))
                try:
                    m(x, y)
                finally:
                    hook.remove()
                loc._gd_probe(x, outputs)
            else:
                m(x, y)
            loss = m.last_loss; opt.zero_grad(set_to_none=True); loss.backward(); info = {}
        else:
            loc.t = s; _na0 = loc.n_anc_steps; tot, loss, info = loc.step_loss(x, y); opt.zero_grad(set_to_none=True); tot.backward()   # CX97: _na0 = anchor-step counter before this step
            loc.apply_body_correction(s)
        if s in diag: cos.append(dict(step=s, cos=cosdiag(loc, x, y, P)))
        if (c['kmax'] > 0 or c['kthr'] > 0) and loc.prox is not None:   # CX55 staleness cap on the decoder-driven groups 0..K-2 (k = steps since the last true-wish arrival)
            for g_ in range(loc.K - 1):
                k_ = s - loc.last_arr[g_]
                if c['kmax'] > 0 and k_ >= c['kmax']:   # HARD stall: the group does not update this step (no grad, AdamW skips it)
                    for p_ in P[g_]: p_.grad = None
                    loc.n_stall[g_] += 1
                if c['kthr'] > 0: opt.param_groups[g_]['lr'] = lr_s * min(1.0, c['kthr'] / max(1, k_))   # SOFT: lr *= Kthr/k beyond Kthr
        if c['sdiag']:   # CX96: per-step record (step, loss, per-group pre-clip grad norm, wish norms applied) -> res['step_diag']; read-only
            _sd.append((s, float(loss), [float(torch.sqrt(sum((p_.grad.detach().float() ** 2).sum() for p_ in u if p_.grad is not None))) for u in P], getattr(loc, 'sdn', []), getattr(loc, 'sdt', []))); loc.sdn = []; loc.sdt = []
        # REVIEW_2 #3: non-finite check on the clip norms (finite norms: bit-identical; one host read of the norms, the step already syncs on float(loss)). A group whose gradient norm is NaN / inf is NOT stepped
        # (grads dropped, AdamW skips it) instead of writing NaN into the weights; counted in res['clip_nonfinite_skips'] (+ stdout line). CX96 clipv: clip threshold (default 1.0 = unchanged; 1e9 = clip off)
        clip_units = [list(m.parameters())] if c['clip'] == 'global' else P
        _, skipped = clip_body_groups(clip_units, c['clipv'], dev)
        if skipped:
            loc.n_nf_skip = getattr(loc, 'n_nf_skip', 0) + len(skipped)
            if loc.n_nf_skip <= 5:
                print('CLIP_NONFINITE', s, skipped, flush=True)
        if c['anc_lrm'] != 1.0 or c['pred_lrm'] != 1.0:   # CX97 (opt-in, off = untouched): step-size multiplier AFTER the optimiser normalisation (Adam moments are unchanged; only the applied update scales): anc_lrm on anchor steps (a true wish was computed this step), pred_lrm on all other steps; K=1 / no-anchor runs: every step counts as 'other'
            _is_a = (loc.n_anc_steps > _na0) if (loc.K > 1 and c['bc'] != 'none') else False
            _mu = c['anc_lrm'] if _is_a else c['pred_lrm']; [g.__setitem__('lr', g['lr'] * _mu) for g in opt.param_groups]
        _ap = None
        if c['attprobe'] and s % c['attprobe'] == 0:   # CX96 attprobe (opt-in, READ-ONLY, no RNG use): per layer max|attention logit|, mean top softmax prob, entropy, residual RMS on the first 2 sequences + per-group update/weight ratio of this optimiser step
            with torch.no_grad():
                _pl = []; hh = m.tok_embeddings(x[:2]); T_ = hh.shape[1]; fc_, fs_ = m.freqs_cos[:T_], m.freqs_sin[:T_]
                for li_, ly_ in enumerate(m.layers):
                    lg_ = attention_probe_logits(ly_, hh, fc_, fs_)
                    future = torch.ones(T_, T_, dtype=torch.bool, device=lg_.device).triu(1)
                    peak = lg_.abs().masked_fill(future, 0).amax()
                    pr_ = torch.softmax(lg_.masked_fill(future, float('-inf')), -1)
                    ent_ = -(pr_ * torch.log(pr_.clamp_min(1e-30))).sum(-1)
                    _pl.append((li_, float(peak), float(pr_.max(-1).values.mean()), float(ent_.mean()), float(hh.float().pow(2).mean().sqrt())))
                    hh = ly_(hh, fc_, fs_)
                _w0 = [[p_.detach().clone() for p_ in u] for u in P]
            _ap = (s, _pl)
        opt.step()
        if _ap is not None:
            with torch.no_grad(): _ur = [float(torch.sqrt(sum(((p_.detach() - w_) ** 2).sum() for p_, w_ in zip(u, w0_))) / torch.sqrt(sum((w_ ** 2).sum() for w_ in w0_))) for u, w0_ in zip(P, _w0)]
            _att.append(_ap + (_ur,)); del _w0
        if c['mem54'] and loc.prox is not None:
            pd_ = getattr(loc, 'pl_done', None)
            if loc.ploss is not None: decoder_backward(loc.ploss); pd_ = (pd_ or 0.0) + float(loc.ploss); loc.ploss = None
            if pd_ is not None: loc.popt.step(); loc.popt.zero_grad(set_to_none=True); info['ploss'] = pd_; loc.pl_done = None
        elif loc.prox is not None and loc.ploss is not None:
            loc.popt.zero_grad(set_to_none=True); decoder_backward(loc.ploss); loc.popt.step(); info['ploss'] = float(loc.ploss); loc.ploss = None
        completed_steps = s
        if not math.isfinite(float(loss)): curve.append(dict(step=s, bpc=float('nan'), diverged=True)); break
        if c['steplog']: step_losses.append((s, float(loss)))
        if c['cutnorm'] and s % 50 == 0: _cnl.append((s, [(round(float(l_.pre_rms), 4), round(float(l_.pre_max), 2)) for l_ in m.layers if isinstance(l_, CutLayer)]))   # CX104: pre-norm cut RMS / max|h| every 50 steps (training batch of that step's last forward)
        if s == kill_s:
            te = time.time(); bpre = evaluate(m, st, nch, L, dev); reinit_layers(m, opt, c['kill']['layers']); bpost = evaluate(m, st, nch, L, dev); ev_s += time.time() - te
            kills.append(dict(step=s, layers=c['kill']['layers'], bpc_before=bpre, bpc_after=bpost)); print(json.dumps(kills[-1]), flush=True)
        scheduled_save = CK is not None and (ck_on and s in ckm or (RT is not None and RT.should_stop(s)))
        guard_save = GD is not None and s in GD.ckx and GD.due(s)
        if scheduled_save and not guard_save:
            CK.save(s, ckm.get(s, round(s * B * L / UNIT, 6)), loc, m, opt, curve, lr_s, s / steps)
        if out and s in set(max(1, int(f * steps)) for f in c['snap']):     # representation snapshots (t548u): weights only, no RNG use
            torch.save({k: v.detach().cpu() for k, v in m.state_dict().items()}, out[:-5] + '_snap%.2f.pt' % (s / steps))
        if s in marks:
            te = time.time()
            if RT is not None and RT.dir: b, ps_ = evaluate_ps(m, st, nch, L, dev)
            else: b = evaluate(m, st, nch, L, dev)
            ev_s += time.time() - te
            curve.append(dict(x=marks[s], step=s, tokens=s * B * L, bpc=b, train_loss_nats=float(loss), s=round(time.time() - t0 - ev_s, 1), **info))
            if loc.wd: curve[-1]['wish_cos'] = loc.wd[-1]
            if c.get('zdiag'): curve[-1]['zdiag'] = zdiag_sp(m, loc, d, dev, s, marks[s])   # CX93c opt-in readout (off: no call, bit-identical)
            if c['abr']: curve[-1]['abr_steps'] = getattr(loc, 'abr_n', 0); loc.abr_n = 0   # core F84: per-mark count of steps where abr replaced the predicted guess by the true wish
            if c['dlog'] and (loc.dl or (c['dlog0'] and loc.dcs)):   # CX55: per-group means since the previous mark (decoder anchor loss = rel. sq. error to the quantised true wish; live cos to the exact true wish; cos of the raw broadcast)
                kk = sorted(set(loc.dl) | set(loc.dcs))
                curve[-1]['dloss'] = [round(float(np.mean(loc.dl.get(k, [float('nan')]))), 5) for k in kk]
                curve[-1]['dcos'] = [round(float(np.mean(loc.dcs.get(k, [float('nan')]))), 4) for k in kk]
                curve[-1]['dcos_top'] = [round(float(np.mean(loc.dct.get(k, [float('nan')]))), 4) for k in kk]
                loc.dl, loc.dcs, loc.dct = {}, {}, {}
            if c['e0diag'] and loc.e0:   # CX86 diagnostics, per cut (bottom -> top), means since the previous mark
                gg_ = sorted(loc.e0); ks_ = sorted(set(k for g_ in gg_ for k in loc.e0[g_]))
                _agg = lambda L_: (sum(a_ for a_, b_ in L_) / sum(b_ for a_, b_ in L_)) if isinstance(L_[0], tuple) else float(np.mean(L_))   # ratios = sum(num)/sum(den) over the window
                curve[-1]['e0'] = {k: [(float('%.5g' % _agg(loc.e0[g_][k])) if loc.e0[g_].get(k) else None) for g_ in gg_] for k in ks_}; loc.e0 = {}
            if loc.sdg:   # CX95 1a per cut (bottom -> top), means since the previous mark
                gg_ = sorted(loc.sdg); ks_ = sorted(set(k for g_ in gg_ for k in loc.sdg[g_]))
                curve[-1]['sdiag'] = {k: [(round(float(np.mean(loc.sdg[g_][k])), 5) if loc.sdg[g_].get(k) else None) for g_ in gg_] for k in ks_}; loc.sdg = {}
            if loc.e2c: curve[-1]['e2cos'] = [round(float(np.mean(loc.e2c[k])), 4) for k in sorted(loc.e2c)]; loc.e2c = {}
            if c['e4'] and loc.ema_cos is not None: curve[-1]['e4s'] = [round(min(1.0, max(c['e4lo'], v)) if v != 0.0 else 1.0, 4) for v in loc.ema_cos]
            print(json.dumps(curve[-1]), flush=True)
            if RT is not None and RT.dir:
                a_ = RT.hist.active(s) or {}
                SL.append_jsonl(os.path.join(RT.dir, 'evals.jsonl'), dict(step=s, x=round(s * B * L / UNIT, 6), bpc=b, n=len(ps_['bits']), bits=ps_['bits'], chars=ev_chars, version=a_.get('version'), chain=RT.hist.chain_hash()[:12], t=round(time.time(), 2)))
                if 'dcos' in curve[-1]: SL.append_jsonl(os.path.join(RT.dir, 'metrics.jsonl'), dict(kind='dec', step=s, x=round(s * B * L / UNIT, 6), dloss=curve[-1].get('dloss'), dcos=curve[-1].get('dcos'), dcos_top=curve[-1].get('dcos_top')))
        if c.get('losslog'): losses.append(float(loss))
        if GD is not None:
            scheduled_marks = ckm if ck_on else {}
            if scheduled_save and s not in scheduled_marks:
                scheduled_marks = dict(scheduled_marks)
                scheduled_marks[s] = round(s * B * L / UNIT, 6)
            fired = GD.after_step(s, loss, loc, CK, m, opt, curve, lr_s, scheduled_marks, batch=(x, y))
            if scheduled_save and guard_save and not any(step == s for step, _ in GD.kept):
                # Retain the requested snapshot for inspection, without rollback eligibility.
                CK.save(s, scheduled_marks[s], loc, m, opt, curve, lr_s, s / steps)
            if fired:
                break
        if out and s in ckset:   # CX58 full checkpoint at fixed token marks (1,2,5,10,20x + final): <arm>_<mark>x.pt
            import random as _r
            pr = probe_grads(m, loc, pxy, dev)
            ck = dict(step=s, steps=steps, mark_x=ckset[s], tokens=s * B * L, lr_now=opt.param_groups[0]['lr'], cfg=c, code_sha256=code_hash(), groups=loc.G,
                      body=m.state_dict(), body_opt=opt.state_dict(),
                      decoders=([p_.state_dict() for p_ in loc.prox] if loc.prox is not None else None), decoder_opt=(loc.popt.state_dict() if loc.prox is not None else None),
                      decoder_lr_now=([g_['lr'] for g_ in loc.popt.param_groups] if loc.prox is not None else None),
                      replay=([list(q) for q in loc.rb] if loc.rb is not None else None), aq=list(loc.aq), anc=dict(N=c['anc'], abits=c['abits'], adelay=c['adelay'], quant='per-token absmax, stochastic rounding; scales are per stored wish (implicit in replay wq)'),
                      local={k_: getattr(loc, k_) for k_ in LOCAL_STATE if hasattr(loc, k_)},
                      rng=dict(python=_r.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(), cuda=(torch.cuda.get_rng_state_all() if dev == 'cuda' else None),
                               qgen=(loc.qgen.get_state() if hasattr(loc, 'qgen') else None), rrng=(loc.rrng.get_state() if hasattr(loc, 'rrng') else None), jrng=(loc.jrng.get_state() if hasattr(loc, 'jrng') else None)),
                      data=dict(train=c.get('train'), sampler=('window_permutation seed+9091 (perm=1)' if c['perm'] else 'np.random.randint over the token stream (global numpy RNG; position = rng.numpy)'), B=B, L=L),
                      metrics=dict(curve=curve, cos=cos, wish_cos=loc.wd, train_s=round(time.time() - t0 - ev_s, 1), gpu_util_mem=gpu_util(),
                                   peak_mem_bytes=(int(torch.cuda.max_memory_allocated()) if dev == 'cuda' else 0), losses=losses if c.get('losslog') else None),
                      probe=pr, probe_batch_file=os.path.basename(out[:-5] + '_probe_batch.pt'))
            if c.get('stage_predict_after'):
                ck['stage_predictor'] = loc.stage_predictor.state_dict()
            fn = out[:-5] + '_%gx.pt' % ckset[s]; torch.save(ck, fn + '.tmp'); os.replace(fn + '.tmp', fn); del ck, pr
        if RT is not None:   # CX83: train-loss window + check interval + clean stop
            tlw.append(float(loss))
            if s % RT.poll == 0 and RT.dir:
                SL.append_jsonl(os.path.join(RT.dir, 'metrics.jsonl'), dict(kind='train', step=s, x=round(s * B * L / UNIT, 6), loss=sum(tlw) / len(tlw), n=len(tlw), wall=round(time.time() - t0 - ev_s, 1))); tlw = []
            if RT.check_due(s): SL.on_check(RT, s)
            if RT.should_stop(s): RT.log('STOP', step=s); RT.write_state(s, dict(stopped=True)); break
    res = dict(cfg=c, groups=loc.G, params=npar, params_no_emb=npar - nemb, teacher_trainable_params=0, tokens=completed_steps * B * L, steps=completed_steps, curve=curve,
               final_bpc=(curve[-1]['bpc'] if curve else None), cos=cos, wish_cos=loc.wd, anc_bits_per_token_per_cut=(loc.anc_bits / max(1, loc.K - 1) / (max(1, completed_steps) * B * L)) if c['anc'] > 0 else 0.0, kills=kills, train_s=round(time.time() - t0 - ev_s, 1), wall_s=round(time.time() - t0, 1),
               anc_frac_steps=(loc.n_anc_steps / completed_steps) if completed_steps else 0.0,
               anc_cut_frac=[n / max(1, completed_steps) for n in (loc.n_anc_cuts or [0] * max(1, loc.K - 1))],
               anc_bp_work=(loc.anc_work / completed_steps) if completed_steps else 0.0, stall_frac=[n / max(1, completed_steps) for n in loc.n_stall],  # mean fraction of depth touched by each pass, averaged over all steps
               ema_cos_final=list(loc.ema_cos) if loc.ema_cos is not None else [],
               decoder_params=(sum(p.numel() for p in loc.prox.parameters()) if loc.prox is not None else 0),
               peak_mem_bytes=(int(torch.cuda.max_memory_allocated()) if c['device'] == 'cuda' and torch.cuda.is_available() else 0), step_losses=step_losses, step_diag=_sd, **(dict(attprobe=_att) if c['attprobe'] else {}), **(dict(cn_log=_cnl) if c['cutnorm'] else {}))
    if c['sdiag']:   # Gaussian reference for the concentration numbers (iid noise of the same shape)
        gz = torch.Generator().manual_seed(31337); zz = torch.randn(B * L, m.params.dim, generator=gz, dtype=torch.float64) ** 2
        res.update(sdiag_gauss={('tok%g' % fr): _topfrac(zz, max(1, math.ceil(fr * zz.size(-1)))) for fr in (0.01, 0.05, 0.10)} | {('ten%g' % fr): _topfrac(zz.flatten(), int(fr * zz.numel())) for fr in (0.01, 0.05, 0.10)})
    if c.get('losslog'): res['losses'] = losses
    if c['e1'] or c['e2'] or c['e3'] or c['e4'] or c['e0diag']:   # CX86 overhead counters
        ntc = (max(1, completed_steps) * B * L) * max(1, loc.K - 1)
        res.update(e1_updates=loc.e1_n, e2_bits_per_token_per_cut=loc.e2_bits / ntc, e3_bits_per_token_per_cut=loc.e3_bits / ntc, e3_extra_true_wish_frac=loc.e3_tw / max(1, completed_steps))
    if loc.dqon:   # CX88 counters
        res.update(dtq_bits_per_token=loc.dq_bits, dtq_bf16_bits_per_token=16 * m.params.dim, dtq_rel_err=float(loc.dq_err) / max(1, loc.dq_n), dtq_cos=float(loc.dq_cos) / max(1, loc.dq_n),
                   dtq_energy_kept=(float(loc.dq_kept) / max(1, loc.dq_n) if c['qdtr'] else 1.0), dtq_basis_refreshes=loc.dq_refresh, dtq_msgs=loc.dq_n, dtq_cfg={k: c[k] for k in ('qdt', 'qdtm', 'qdtrot', 'qdto', 'qdtr', 'qdtrb', 'qdtrm', 'qdtre', 'qdtr0')})
    if c.get('stage_predict_after'):
        res.update(stage_predictor_updates=loc.stage_predictor.updates,
                   stage_predictor_params=sum(p.numel() for p in loc.stage_predictor.model.parameters()))
    if completed_steps != steps:
        res.update(planned_steps=steps, planned_tokens=steps * B * L)
    if getattr(loc, 'n_nf_skip', 0): res['clip_nonfinite_skips'] = loc.n_nf_skip   # REVIEW_2 #3 (key only present when it happened)
    if GD is not None: res = GD.finish(res, cfg, out, train, CK)   # core F90
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out + '.tmp', 'w') as stream:
            json.dump(res, stream, indent=1)
        os.replace(out + '.tmp', out)
    return res

if __name__ == '__main__':
    out = sys.argv[1]; cfg = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    r = train(cfg, out); print('DONE', out, r['final_bpc'], flush=True)
