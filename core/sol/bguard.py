"""core F90 (Ondrej t1104u): automatic blow-up guard for the single-process trainer (solcore.train), cfg `guard` (1 / True; '' / 0 = off, legacy).
Bit-identical to guard off until it fires: it only reads the loss / cut hidden RMS (float() reads, no RNG) and writes rolling "last good" checkpoints (solckpt.save).
 - rolling checkpoints every gd_ckx x (default 0.5), keep the last gd_keep (default 3); none are written while a warning is open (suspect state).
 - every gd_chk x (default 0.05) a check: train-loss EMA (beta gd_beta) vs its minimum over the last gd_win x, and the RMS of the hidden state at each cut
   vs its minimum over the last gd_win x. Every check is logged (res['guard']['checks'], stdout GUARD lines).
 - REVIEW_2 #2: the RMS series also include the top-of-stream RMS (last group output) and, with cutnorm, the PRE-norm cut RMS; per-layer max |attention logit| (first sequence) is tracked
   the same way (ratio to its window min; fires at gd_alog, default 10, 0 = off).
 - loss rule (11 Dec 2026, gd_base 'median'): EMA vs the window MEDIAN; soft at max(gd_rel / 2, gd_noise / 2 * sigma), hard at max(gd_rel, gd_noise * sigma) (sigma = robust
   relative noise of the EMA in the window, MAD based) for gd_confirm (2) consecutive checks; a loss-only soft hold is released after gd_hold x (0.1). gd_base 'min' = legacy:
 - RMS / attention-logit soft warnings (ratio above sqrt(gd_rms) / sqrt(gd_alog)) expire like loss-only ones while the ratio stays below the escalation ceiling limit ** (0.5 + 0.5 * gd_soft_esc)
   (default gd_soft_esc 0.7 = 7.08); above the ceiling they hold checkpoints without expiry, above the hard limit (gd_rms / gd_alog) they fire. gd_soft_esc 0 = legacy (no expiry).
 - fixed-reference probe (11 Dec 2026, AF124-100x-h step 40,000 false fire; gd_ref 1 = default, 0 = legacy): the window ratios of hidden RMS and attention logits compare the
   CURRENT model on ONE deterministic held-out reference sequence (reference_window: the first dev window, never trained on) with that sequence's own history
   (ref_rms / min over the window). The live training-sequence probe compared different sequences at every check (stage-1 RMS 13..160 on ordinary batches, a 12.4x
   false fire). The live sequence still gives the same-sequence update ratios (post-update / pre-update, immediate 10x limit), non-finite and loss checks.
   Older guard_state without reference history starts a fresh reference window (GUARD_REF_INIT); all other guard history is kept.
 - (legacy) fires when EMA > (1 + gd_rel) * recent min EMA (default +3 %) OR any cut RMS > gd_rms * its recent min (default 10x within gd_win = 1x); not before gd_warm x.
 - action: roll back to the newest rolling checkpoint saved BEFORE the warning opened (soft warning = EMA > (1 + gd_rel / 3) * min or RMS > sqrt(gd_rms) * min),
   switch to the safe config and continue to the same end step: gd_safe 'auto' = K 2 + replay rep 16 (body + body optimiser + RNG + data position from the
   checkpoint, fresh decoders), or a backprop finish ('bp': exact backprop from the rollback step) when the run already is K<=2 with rep>=16 or after a previous fire;
   a dict gd_safe = explicit overrides. At most gd_max fires. Every event goes to res['guard']['events'], the run manifest (<out>.manifest.json 'guard_events') and stdout."""
import os, json, math, glob, re, torch

def on(c): return c.get('guard') in (1, True, '1') or isinstance(c.get('guard'), dict)

def _growth_ratio(values, baselines):
    if any(not math.isfinite(value) for value in values) or any(not math.isfinite(base) for base in baselines):
        return math.inf
    return max((value / max(1e-30, base) for value, base in zip(values, baselines)), default=1.0)

def ref_on(c): return bool(int(c.get('gd_ref', 1) or 0))

def reference_window(d, L, tr=None):
    """The deterministic guard reference sequence: tokens (L + 1,) int64, the first held-out dev window (dev_prefix + dev_scored concatenated, never trained on);
    falls back to the first window of the training shard when the data has no dev split. Identical on every stage, replica, generation and resume."""
    import numpy as np
    try:
        dv = np.concatenate([np.concatenate([np.asarray(a), np.asarray(b)]) for a, b in zip(d['dev_prefix'], d['dev_scored'])]).astype(np.int64)
        if len(dv) >= L + 1:
            return dv[:L + 1].copy()
    except (KeyError, TypeError, ValueError):
        pass
    if tr is None or len(tr) < L + 1:
        raise ValueError('guard reference: no dev split and no training shard of %d tokens' % (L + 1))
    return np.asarray(tr[:L + 1]).astype(np.int64)

def _median(values):
    v = sorted(values); n = len(v)
    if not n: return math.nan
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


# The network reduces these severities by max, across stages and replicas.
# LOSS_HOLD (alias SOFT_HOLD) is the *expiring* soft hold: a loss-only soft warning, or an RMS / attention-logit ratio above its soft limit (sqrt(gd_rms),
# sqrt(gd_alog)) but not above its escalation ceiling (see gd_soft_esc). PROTECTED_HOLD never expires: an unconfirmed hard loss exceedance, or an RMS / logit
# ratio above the escalation ceiling (still below the hard limit that fires). ROLLBACK = a hard fire.
CLEAR, LOSS_HOLD, PROTECTED_HOLD, ROLLBACK = range(4)
SOFT_HOLD = LOSS_HOLD


class CheckpointVote:
    """Every rank sees the same verdict. Only a real save can reset the hold."""
    def __init__(self, detector):
        self.limit = round(float(detector.c.get('gd_hold', 0.1)) * detector.spx)
        self.since = None
        self.clean_step = None
        self.released = False

    def allow(self, step, verdict, scheduled):
        # Checks between saves must not re-arm the timer. Otherwise alternating
        # warnings, even on a single rank, can block every checkpoint forever.
        if verdict >= PROTECTED_HOLD:
            return False
        if verdict == CLEAR:
            return True
        if self.since is None and scheduled:
            self.since = step
        if not self.limit or self.since is None or step - self.since < self.limit:
            return False
        if not self.released:
            print('GUARD_GLOBAL_HOLD_EXPIRED', step, self.since, flush=True)
            self.released = True
        return True

    def state_for_save(self, step, verdict):
        if verdict == CLEAR:
            self.clean_step, self.since, self.released = step, None, False
        return dict(clean_step=self.clean_step, since=self.since, released=self.released)

    def restore(self, step, state):
        # Older guarded checkpoints were written only with a unanimous clear.
        self.clean_step = state.get('clean_step', step)
        self.since = state.get('since')
        self.released = state.get('released', False)


class Guard:
    def __init__(s, c, steps, UNIT, B, L, out):
        s.c, s.steps, s.out = c, steps, out; s.spx = max(1, UNIT // (B * L))   # steps per 1x
        s.ckx = set(max(1, int(round(k * s.spx * c['gd_ckx']))) for k in range(1, int(steps / (s.spx * c['gd_ckx'])) + 1))
        s.chk = max(1, int(round(c['gd_chk'] * s.spx))); s.win = max(1, int(round(c['gd_win'] * s.spx))); s.warm = int(round(c['gd_warm'] * s.spx))
        s.ref = ref_on(c); s.ref_hist = []; s.ref_alog_hist = []
        s.ema = None; s.hist = []; s.rms_hist = []; s.kept = []; s.warn_s = None; s.fired = None; s.checks = []; s.depth = int(c.get('gd_depth', 0))
        if c['gd_keep'] < 1:
            raise ValueError('gd_keep must retain at least one rollback checkpoint')
        s.owned = set()
        s.events = list(c.get('gd_events') or [])
    def due(s, t): return not getattr(s, 'dead', False) and (t % s.chk == 0 or t in s.ckx)
    def discover_checkpoints(s, CK, before_step):
        if not s.kept and not getattr(s, '_scan', False):   # F95: a guard restarted by a rollback (new process-internal train) re-discovers the rolling checkpoints on disk
            s._scan = True
            import glob, re
            want_ = s.c.get('run_id') or (CK.G['arm'] if CK is not None else None)
            pattern = glob.escape(CK.G['arm']) + '_*.pt' if CK is not None else ''
            for f_ in glob.glob(os.path.join(CK.G['ckdir'], pattern)) if CK is not None else []:
                suffix = os.path.basename(f_)[len(CK.G['arm']) + 1:]
                if re.fullmatch(r'(?:[0-9.]+x|s[0-9]+)\.pt', suffix):
                    try: ck_ = torch.load(f_, map_location='cpu', weights_only=False); st_ = int(ck_['step'])
                    except Exception: continue
                    if st_ >= before_step or ck_.get('run_id') != want_: continue   # F96: only checkpoints written by THIS run (run_id, default = arm); foreign / older files are ignored
                    if ck_.get('guard_role') not in ('rolling', 'scheduled'):
                        continue
                    if ck_['guard_role'] == 'rolling':
                        s.owned.add(f_)
                    s.kept.append((st_, f_))
            s.kept.sort(); s.kept = s.kept[-int(s.c['gd_keep']):]
    def after_step(s, t, loss, loc, CK, m, opt, curve, lr_s, ckm, batch=None):
        if getattr(s, 'dead', False): return False   # REVIEW P4b: guard disabled after a give-up
        s.discover_checkpoints(CK, t)
        lv = float(loss)
        update_rms = update_alog = 1.0
        can_save = t in s.ckx and CK is not None
        if can_save:
            # The training forward used the pre-update body. Check the weights to be saved
            # on the very same tokens, including faults introduced by the optimizer step.
            x, y = batch
            pre_rms, pre_alog = loc._gd_rms, loc._gd_alog
            with torch.no_grad():
                _, outputs = loc.body(x)
                loc._gd_probe(x, outputs)
                logits = m.output(m.norm(outputs[-1]))
                post_loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten()).item()
            lv = max(lv, post_loss) if math.isfinite(post_loss) else math.inf
            can_save = not s.c.get('gd_alog') or bool(pre_alog and loc._gd_alog)
            update_rms = _growth_ratio(loc._gd_rms, pre_rms)
            update_alog = _growth_ratio(loc._gd_alog or [], pre_alog or [])
        ref = s.ref_fn() if (s.ref and s.due(t) and getattr(s, 'ref_fn', None) is not None) else None
        fired = s.observe(t, lv, loc, update_rms, update_alog, ref=ref)
        if fired:
            s.fire(t, fired)
            if s.fired['rollback'] is None:
                s.fired['mode'] = 'no_rollback_continue'
                s.dead = True
                print('GUARD_GIVEUP no rollback checkpoint; guard disabled, run continues', flush=True)
                return False
            return True
        if can_save and s.warn_s is None:
            s._ck(t, loc, CK, m, opt, curve, lr_s, ckm)
        return False

    def restored(s, state):
        """Resume: load a saved guard_state. A state written before the fixed-reference probe (no 'ref_hist') keeps all of its history (loss EMA, live RMS / logit
        windows, warning and hold state) and starts a FRESH reference window; the reference windows of a newer state are kept."""
        state = dict(state or {}); fresh = s.ref and 'ref_hist' not in state
        vars(s).update(state)
        if fresh:
            s.ref_hist, s.ref_alog_hist = [], []; s.__dict__.pop('_wref', None)
            print('GUARD_REF_INIT ' + json.dumps(dict(reason='guard_state without reference history', kept=sorted(k for k in state))), flush=True)
        return fresh

    def observe(s, t, lv, loc, update_rms=1.0, update_alog=1.0, ref=None, extra=None):
        """Advance the detector. The caller owns checkpoint and restart policy.
        update_rms / update_alog: same-sequence (live probe) post-update / pre-update growth. ref: dict(rms=[...], alog=[...]) of the fixed reference sequence
        after the update (and after averaging); with ref the window ratios use the reference history, else (gd_ref 0 / no reference) the live readings (legacy).
        extra: additional fields for the GUARD record (pre / local / post RMS)."""
        s.network_vote = CLEAR
        s.ema = lv if s.ema is None else s.c['gd_beta'] * s.ema + (1 - s.c['gd_beta']) * lv
        if not math.isfinite(lv): s.ema = float('inf')
        if s.due(t) and t < s.warm:   # warm-up: no history (hidden RMS / loss move by large factors early in training); windows start at gd_warm
            # F96 warm-up-safe check: only non-finite loss, or a loss-EMA spike > gd_warm_rel (default 0.25 = +25 %) above the minimum loss EMA so far
            # (normal training: loss falls, spike ~0; hidden RMS is NOT used here: it grows ~300x from init in a normal run)
            if not hasattr(s, '_wmin'): s._wmin = s.ema
            s._wmin = min(s._wmin, s.ema)
            spike = s.ema / max(1e-30, s._wmin) - 1
            # REVIEW_1 #3 (9 Dec 2026): warm-up-aware RMS JUMP rule: weights x30 at step 7 raised the loss only +1.6 % (invisible to the loss rule). Hidden RMS grows smoothly in normal warm-up
            # (x~300 over 1x), so a step-to-step jump of any cut's RMS by more than gd_warm_jump (default 10; 0 = rule off) between two consecutive warm-up checks is a blow-up. Read-only (float reads, no RNG).
            rms_ = [float(v) for v in (getattr(loc, '_gd_rms', None) or [])]; prev_ = getattr(s, '_wrms', None); jump = 1.0
            al = list(getattr(loc, '_gd_alog', None) or [])
            if ref is not None:   # fixed reference: consecutive-check jump of the SAME sequence (the live probe compared different sequences)
                rr_ = [float(v) for v in ref.get('rms') or []]; ra_ = [float(v) for v in ref.get('alog') or []]; pw_ = getattr(s, '_wref', None) or {}
                jump = max(update_rms, _growth_ratio(rr_, pw_.get('rms') or rr_)); alog_jump = max(update_alog, _growth_ratio(ra_, pw_.get('alog') or ra_))
                s._wref = dict(rms=rr_, alog=ra_)
            else:
                jump = max(update_rms, _growth_ratio(rms_, prev_ or rms_))
                alog_jump = max(update_alog, _growth_ratio(al, getattr(s, '_walog', None) or al))
            s._walog = al
            ga = float(s.c.get('gd_alog', 10.0))
            s._wrms = rms_; s._wjmax = max(getattr(s, '_wjmax', 1.0), jump if math.isfinite(jump) else 1e30)
            wj = float(s.c.get('gd_warm_jump', 10.0))
            bad = (not math.isfinite(s.ema)) or spike > float(s.c.get('gd_warm_rel', 0.25)) or not math.isfinite(jump) or (wj > 0 and jump > wj) or (ga > 0 and alog_jump > ga)
            if bad:
                rec = dict(step=t, x=round(t / s.spx, 4), ema=s.ema if math.isfinite(s.ema) else 'inf', ema_min=s._wmin, rel=round(spike, 5) if math.isfinite(spike) else 'inf', rms_jump=round(jump, 3) if math.isfinite(jump) else 'inf', rms=[round(v, 4) for v in rms_], alog_ratio=alog_jump, warmup=True, fire=True)
                print('GUARD ' + json.dumps(rec, default=str), flush=True); s.checks.append(rec)
                return rec
            return None
        if s.due(t):
            rms = list(getattr(loc, '_gd_rms', None) or [])
            s.hist.append((t, s.ema)); s.rms_hist.append((t, rms))
            s.hist = [h for h in s.hist if h[0] > t - s.win]; s.rms_hist = [h for h in s.rms_hist if h[0] > t - s.win]
            emin = min(h[1] for h in s.hist)
            def wratio(vals_, hist_):   # value / its minimum over the window, per series; inf when any reading is non-finite
                r_ = [vals_[g] / max(1e-30, min(h[1][g] for h in hist_ if len(h[1]) > g)) for g in range(len(vals_))]
                return max(r_, default=1.0) if all(math.isfinite(v) for v in vals_) else math.inf
            live_rr = wratio(rms, s.rms_hist)
            # REVIEW_2 #2: per-layer max |attention logit| (loc._gd_alog), same window-min ratio rule with threshold gd_alog (default 10; 0 = off); folded into amax so soft/hard/records use it
            al = list(getattr(loc, '_gd_alog', None) or []); s.alog_hist = [h for h in getattr(s, 'alog_hist', []) if h[0] > t - s.win] + ([(t, al)] if al else [])
            live_ar = wratio(al, s.alog_hist)
            ref_rms = ref_al = None
            if ref is not None:   # fixed reference sequence: the historical ratios compare the same tokens through the current model
                ref_rms = [float(v) for v in ref.get('rms') or []]; ref_al = [float(v) for v in ref.get('alog') or []]
                s.ref_hist = [h for h in getattr(s, 'ref_hist', []) if h[0] > t - s.win] + [(t, ref_rms)]
                s.ref_alog_hist = [h for h in getattr(s, 'ref_alog_hist', []) if h[0] > t - s.win] + ([(t, ref_al)] if ref_al else [])
                hist_r, hist_a = wratio(ref_rms, s.ref_hist), wratio(ref_al, s.ref_alog_hist)
            else:
                hist_r, hist_a = live_rr, live_ar
            fin_ = lambda v_: all(math.isfinite(x_) for x_ in v_)
            if not fin_(rms): hist_r = math.inf   # a non-finite live reading always fires (unchanged)
            if not fin_(al): hist_a = math.inf
            rmax, amax = max(hist_r, update_rms), max(hist_a, update_alog)
            s._amax = max(getattr(s, '_amax', 1.0), amax if math.isfinite(amax) else 1e30); ga = float(s.c.get('gd_alog', 10.0))
            # Loss rule (11 Dec 2026, AF124-100x-h): the old rule compared the loss EMA with the MINIMUM of its own window (+1 % soft, +3 % hard). On a plateau the
            # window min is the lowest noise dip, so ordinary noise (max/min spread 3.5-3.7 % over 1x at 124M) held checkpoints for 8,900 steps and fired four false
            # rollbacks. gd_base 'median' (default) measures against the window MEDIAN with a noise-aware threshold (gd_noise x robust sigma of the EMA, MAD based) and
            # needs gd_confirm consecutive loss-only exceedances to fire. gd_base 'min' = the legacy rule (reproducing old runs; exact legacy: gd_confirm 1, gd_hold 0).
            ev_ = [h[1] for h in s.hist if math.isfinite(h[1])]
            legacy = s.c.get('gd_base', 'median') == 'min'
            if legacy or not ev_:
                base = emin; sig = 0.0; soft_thr = s.c['gd_rel'] / 3; hard_thr = s.c['gd_rel']
            else:
                base = _median(ev_); sig = 1.4826 * _median([abs(v - base) for v in ev_]) / max(1e-30, base); k_ = float(s.c.get('gd_noise', 6.0))
                hard_thr = max(s.c['gd_rel'], k_ * sig); soft_thr = max(s.c['gd_rel'] / 2, k_ / 2 * sig)
            rel = s.ema / max(1e-30, base) - 1
            loss_hard = (not math.isfinite(s.ema)) or rel > hard_thr
            loss_soft = loss_hard or rel > soft_thr
            # RMS / attention-logit soft warnings (11 Dec 2026, second AF124-100x-h failure): the stage-1 RMS ratio (value / window MINIMUM) of the 124M run flaps between
            # 1.0 and 5.6 on every replica in normal late training (soft limit sqrt(10) = 3.16, hard 10). The old rule held checkpoints on every soft RMS / logit warning
            # with no expiry, so eight flapping replicas starved the fleet of any common checkpoint. Now a soft warning below the escalation ceiling
            # ceil = limit ** (0.5 + 0.5 * gd_soft_esc) (default gd_soft_esc 0.7: RMS 7.08, logit 7.08) is an expiring SOFT_HOLD like a loss-only warning (released after gd_hold x).
            # Above the ceiling the warning is PROTECTED (never expires) and above the hard limit it fires, both unchanged. gd_soft_esc 0 = legacy (no expiring RMS / logit hold).
            gr = float(s.c['gd_rms']); esc = min(1.0, max(0.0, float(s.c.get('gd_soft_esc', 0.7)))); ceil_r = gr ** (0.5 + 0.5 * esc); ceil_a = (ga ** (0.5 + 0.5 * esc)) if ga > 0 else math.inf
            other_soft = rmax > math.sqrt(gr) or (ga > 0 and amax > math.sqrt(ga))
            other_esc = rmax > ceil_r or (ga > 0 and amax > ceil_a) or not math.isfinite(rmax) or not math.isfinite(amax)   # soft warning that may NOT expire
            other_band = other_soft and not other_esc                                                                         # soft warning inside the expiring band
            other_hard = rmax > gr or (ga > 0 and amax > ga) or not math.isfinite(s.ema)
            s._hard_n = getattr(s, '_hard_n', 0) + 1 if loss_hard else 0
            confirm = max(1, int(s.c.get('gd_confirm', 2)))
            hard = t >= s.warm and (other_hard or (loss_hard and s._hard_n >= confirm))
            # Local expiry must never hide a severity from the global vote.
            if other_esc or loss_hard:
                s.network_vote = PROTECTED_HOLD
            elif loss_soft or other_band:
                s.network_vote = SOFT_HOLD
            soft_any = loss_soft or other_band
            if other_esc or loss_hard or not soft_any: s._soft_ok = False   # a released soft hold re-arms when everything is back inside its band or something escalates
            soft = other_esc or loss_hard or (soft_any and not getattr(s, '_soft_ok', False))
            if t < s.warm: soft = False
            if soft and s.warn_s is None: s.warn_s = t
            if not soft and not hard: s.warn_s = None
            # A soft warning (loss-only, or RMS / logit inside the expiring band; no escalation, no pending hard) may hold checkpoints for at most gd_hold x; then the hold is
            # released (logged) so checkpoints resume, and the same kind of warning does not re-open until all channels are back inside their soft bands (11 Dec 2026: no limit before).
            hold = int(round(float(s.c.get('gd_hold', 0.1)) * s.spx)); expired = False
            if (s.warn_s is not None and not hard and not other_esc and not loss_hard and soft_any and hold > 0 and t - s.warn_s >= hold):
                kind = '+'.join(k for k, on_ in (('loss', loss_soft), ('rms', rmax > math.sqrt(gr)), ('alog', ga > 0 and amax > math.sqrt(ga))) if on_)
                print('GUARD_HOLD_EXPIRED ' + json.dumps(dict(step=t, warn_step=s.warn_s, held=t - s.warn_s, kind=kind, rel=round(rel, 5), soft_thr=round(soft_thr, 5), rms_ratio=round(rmax, 3), alog_ratio=round(amax, 3))), flush=True)
                s.warn_s = None; s._soft_ok = True; expired = True
            rec = dict(step=t, x=round(t / s.spx, 4), ema=round(s.ema, 5) if math.isfinite(s.ema) else 'inf', ema_min=round(emin, 5), base=round(base, 5), sigma_rel=round(sig, 6),
                       rel=round(rel, 5) if math.isfinite(rel) else 'inf', soft_thr=round(soft_thr, 5), hard_thr=round(hard_thr, 5), hard_n=s._hard_n,
                       rms=[round(v, 4) for v in rms], rms_ratio=round(rmax, 3) if math.isfinite(rmax) else 'inf', alog=[round(v, 3) for v in al], alog_ratio=round(amax, 3) if math.isfinite(amax) else 'inf',
                       warn=s.warn_s, hold_expired=expired, fire=bool(hard))
            rd_ = lambda v_: (round(v_, 3) if math.isfinite(v_) else 'inf')
            # rms_ratio / alog_ratio = the fired quantity = max(historical ratio, same-sequence update ratio); the parts are logged separately.
            rec.update(ref=ref is not None, hist_rms_ratio=rd_(hist_r), update_rms_ratio=rd_(update_rms), live_window_rms_ratio=rd_(live_rr),
                       hist_alog_ratio=rd_(hist_a), update_alog_ratio=rd_(update_alog), live_window_alog_ratio=rd_(live_ar))
            if ref is not None:
                rec.update(ref_rms=[round(v, 4) for v in ref_rms], ref_alog=[round(v, 3) for v in ref_al], ref_n=len(s.ref_hist))
            if extra:
                rec.update(extra)
            s.checks.append(rec); print('GUARD ' + json.dumps(rec), flush=True)
            if hard:
                return rec
        return None

    def detector_state(s):
        fields = ('ema', 'hist', 'rms_hist', 'alog_hist', 'warn_s', '_wmin', '_wrms', '_walog', '_hard_n', '_soft_ok') + (('ref_hist', 'ref_alog_hist', '_wref') if s.ref else ())
        return {key: getattr(s, key) for key in fields if hasattr(s, key)}

    def _ck(s, t, loc, CK, m, opt, curve, lr_s, ckm):   # rolling last-good checkpoint (state only; no RNG)
        owned = t not in ckm
        CK.save(t, ckm.get(t, round(t / s.spx, 6)), loc, m, opt, curve, lr_s, t / s.steps,
                guard_role='rolling' if owned else 'scheduled')
        fn = CK.G['saved'][-1]
        s.kept.append((t, fn))
        if owned:
            s.owned.add(fn)
        removed = False
        while len(s.kept) > s.c['gd_keep']:
            _, old = s.kept.pop(0)
            if old in s.owned:
                s.owned.remove(old)
                if os.path.exists(old):
                    os.remove(old)
                    removed = True
        if removed:
            CK.manifest()
        return False
    def fire(s, t, rec):
        cand = [k for k in s.kept if k[0] < t and (s.warn_s is None or k[0] < s.warn_s)]
        ck = cand[-1] if cand else None
        c = s.c; safe = c['gd_safe']
        if isinstance(safe, dict): ov = dict(safe); mode = 'dict'
        elif c.get('af_raw') or safe == 'bp' or s.depth > 0 or c['kthr'] > 0 or c['e4'] or c.get('cutnorm') or (safe == 'auto' and c['K'] <= 2 and c['rep'] >= 16): ov = {}; mode = 'bp'   # kthr / e4 / cutnorm (REVIEW_2 #2): the K2 fallback changes the number of CutLayers = the state_dict keys, so the rollback checkpoint could not be loaded: bp finish keeps K
        else: ov = dict(K=2, rep=16, cuts=None, ancg=None, pdimg=None, orcg=[], repg=None); mode = 'K2rep16'
        if mode == 'K2rep16' and not c.get('allow_intra_gpu_decoders'):
            from solcore import stage_boundaries
            boundaries = stage_boundaries(c)
            if boundaries:
                ov['cuts'] = [min(boundaries, key=lambda cut: abs(2 * cut - c['nl']))]
            else:
                ov, mode = {}, 'bp'
        s.fired = dict(step=t, x=round(t / s.spx, 4), warn_step=s.warn_s, check=rec, rollback=(dict(step=ck[0], x=round(ck[0] / s.spx, 4), ckpt=ck[1]) if ck else None), mode=mode, overrides=ov, depth=s.depth)
        s.events.append(s.fired); print('GUARD_FIRE ' + json.dumps(s.fired, default=str), flush=True); s.manifest_event(s.fired)
    def manifest_event(s, ev):
        if not s.out: return
        p = s.out + '.manifest.json'
        try:
            with open(p) as stream:
                doc = json.load(stream)
        except Exception: doc = {}
        doc.setdefault('guard_events', []).append(json.loads(json.dumps(ev, default=str)))
        tmp = p + '.tmp%d' % os.getpid()
        with open(tmp, 'w') as stream:
            json.dump(doc, stream, indent=1, default=str)
        os.replace(tmp, p)
    def finish(s, res, cfg, out, train, CK=None):
        """called by solcore.train before it writes res: no fire -> annotate; fire -> resume from the rollback checkpoint with the safe config (same end step)."""
        if getattr(s, 'dead', False):   # REVIEW P4b: gave up (no rollback checkpoint) and continued to the end: record it, do not restart
            g = dict(checks=s.checks, events=s.events, warm_jump_max=round(float(getattr(s, '_wjmax', 1.0)), 3), alog_ratio_max=round(float(getattr(s, '_amax', 1.0)), 3), rolling=[k[1] for k in s.kept], gave_up='no rollback checkpoint; run continued (guard disabled)')
            res['guard'] = dict(res.get('guard') or {}, **g); return res
        cv = res.get('curve') or []
        if not s.fired and cv and cv[-1].get('diverged'):   # non-finite loss: the trainer's own divergence stop came first -> treat as a fire
            s.discover_checkpoints(CK, int(cv[-1]['step']))
            s.fire(int(cv[-1]['step']), dict(step=int(cv[-1]['step']), nonfinite=True, fire=True))
        g = dict(checks=s.checks, events=s.events, warm_jump_max=round(float(getattr(s, '_wjmax', 1.0)), 3), alog_ratio_max=round(float(getattr(s, '_amax', 1.0)), 3), rolling=[k[1] for k in s.kept])
        if not s.fired or s.fired['rollback'] is None or s.depth + 1 > s.c['gd_max']:
            if s.fired: g['gave_up'] = 'no rollback checkpoint' if s.fired['rollback'] is None else 'gd_max reached'
            res['guard'] = dict(res.get('guard') or {}, **g) if res.get('guard') else g; return res
        ck = s.fired['rollback']; c2 = dict(cfg); c2.update(s.fired['overrides']); c2.update(resume=ck['ckpt'], gd_depth=s.depth + 1, gd_events=s.events)
        if s.fired['mode'] == 'bp': c2['bpfin'] = (s.steps - ck['step'] - 0.5) / s.steps   # bp_t0 = rollback step + 1 (exact backprop finish)
        else: c2['gd_body'] = 1   # K changes: load body / body optimiser / RNG / data position only, fresh decoders
        if c2.get('stage_predict_after'):
            c2['stage_predict_after'] = 0  # Recovery switches to BP or a new partition.
        res2 = train(c2, out)
        prev = res2.get('guard') or {}
        res2['guard'] = dict(checks=s.checks + prev.get('checks', []), events=prev.get('events', s.events), rolling=prev.get('rolling', []), first_run=dict(final_step_before_fire=s.fired['step'], curve_before_fire=res.get('curve')), **({'gave_up': prev['gave_up']} if prev.get('gave_up') else {}))
        res2['cfg'] = res.get('cfg'); res2['cfg_after_guard'] = c2
        return res2
