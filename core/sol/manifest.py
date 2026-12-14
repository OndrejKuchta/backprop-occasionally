"""manifest.py -- core F81: run manifest, strict config keys, resume identity check, per-round knob-change log. I/O only: never touches the numerics.
 * check_keys(cfg): unknown top-level config keys are an ERROR (exit 2) with a close-match hint (cfg `strict_cfg: 0` = warn only, to reproduce old runs).
 * start(cfg, resolved, kind, p, outp): writes manifest.json (run id, exp, arm, git/code hash, full resolved config incl. amp, planned knob schedule, resume source,
   hardware, start time) BEFORE step 1; on a resume with a manifest already in the run dir it refuses a different run id / config (exit 79) unless `manifest_override: 1`.
 * round_change(...) (called from steerlib on every knob SWITCH) appends {step, round, version, knob, old, new} to manifest_rounds.jsonl.
 Opt-out (only to reproduce old runs): cfg `manifest: 0`.   Tests: tests/hard/manifest_test.py"""
import os, sys, re, json, time, hashlib, socket, difflib, threading, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
EXTRA_KEYS = {'body_head_dim', 'rfdtok', 'allow_replay_free_resume', 'core_guard', 'core_id_expected', 'run_id', 'exp', 'arm', 'run_dir', 'manifest', 'manifest_override', 'manifest_hf', 'strict_cfg', 'code_commit', 'amp', 'amp54', 'tf32', 'data54', 'allow_intra_gpu_decoders', 'stages',
              'gd_ref', 'ext_stop', 'ext_steps', 'ext_lr_hold', 'ext_train', 'ext_marks', 'ext_ckpt'}   # AF124M 100x->110x continuation keys (solnet.py)   # bguard fixed-reference probe (default 1 when omitted, read via bguard.ref_on): not in DEF, so it must be listed here or an explicit value is rejected
VOLATILE = {'ext_stop', 'ext_steps', 'ext_lr_hold', 'ext_train', 'ext_marks', 'ext_ckpt', 'allow_replay_free_resume', 'lr_damp', 'core_guard', 'core_id_expected', 'resume_step', 'resume', 'hosts', 'lport', 'run_dir', 'auth_file', 'pod_deadline', 'log_every', 'ping_s', 'accept_timeout', 'manifest', 'manifest_override',
            'manifest_hf', 'strict_cfg', 'code_commit', 'amp54'}
VOLATILE_SUB = {'ckpt': {'dir', 'hf_exp', 'hf_mode', 'hf_fallback_after_s', 'hf_fallback_every_s'}, 'ft': {'hb', 'hb_s'}, 'diloco': {'rid', 'oport', 'ohosts', 'join_step', 'join_full', 'oport_base'},
                'steer': {'dir'}}
_KEY_RES = [re.compile(r"""\[\s*['"]([A-Za-z_][A-Za-z0-9_]*)['"]\s*\]"""), re.compile(r"""\.(?:get|pop)\(\s*['"]([A-Za-z_][A-Za-z0-9_]*)['"]"""),
            re.compile(r"""['"]([A-Za-z_][A-Za-z0-9_]*)['"]\s+in\s+c(?:fg)?\b""")]
_KNOWN = [None]
def known_keys(defaults=None):
    if _KNOWN[0] is None:
        ks = set(EXTRA_KEYS)
        for f in ('solcore.py', 'solnet.py', 'sol.py', 'solckpt.py', 'manifest.py'):
            try:
                with open(os.path.join(HERE, f)) as stream: src = stream.read()
            except OSError: continue
            for rx in _KEY_RES: ks.update(rx.findall(src))
        _KNOWN[0] = ks
    return _KNOWN[0] | set(defaults or ())
def check_keys(cfg, defaults=None, where=''):
    unk = sorted(k for k in cfg if k not in known_keys(defaults) and not str(k).startswith('_'))
    if not unk: return
    hint = []
    for k in unk:
        m = difflib.get_close_matches(k, sorted(known_keys(defaults)), n=2, cutoff=0.6)
        hint.append('%s%s' % (k, (' (did you mean %s?)' % ' / '.join(m)) if m else ''))
    msg = 'CONFIG ERROR%s: unknown config keys (they would be silently ignored): %s' % (' ' + where if where else '', '; '.join(hint))
    if cfg.get('strict_cfg', 1) in (0, False, '0'): sys.stderr.write(msg.replace('ERROR', 'WARNING') + ' [strict_cfg=0: continuing]\n'); sys.stderr.flush(); return
    sys.stderr.write(msg + '\n'); sys.stderr.flush(); sys.exit(2)
def validate_network(cfg, DEF, DEF_NET):
    """Fail before connecting peers when an active local option has no network implementation."""
    supported = {
        'e1', 'e1once', 'e1g', 'wu', 'lrfloor', 'gd_warm', 'gd_win', 'gd_chk',
        'gd_beta', 'gd_rel', 'gd_rms', 'gd_warm_rel', 'gd_warm_jump', 'gd_alog',
        'gd_base', 'gd_noise', 'gd_confirm', 'gd_hold', 'gd_soft_esc',
        'rfdfix', 'abr', 'abr_corr', 'abr_emb', 'clipv', 'qknorm', 'cutnorm',
        'stage_predict_after', 'cutnormK', 'cutnormt', 'wperp', 'syncrb', 'steer', 'reseed', 'perm',
    }
    # The historical NET_KEYS also contained inherited placeholders.
    inactive = {'diag', 'embdet', 'kill', 'kmax', 'kthr', 'ls', 'pt_w', 'plrs',
                'sbd_ema', 'share', 'snap', 'teacher', 'wdiag', 'worc', 'bc_r',
                'sbd_ent', 'pt_groups', 'pt_head', 'pt_lags', 'amin', 'amax', 'oja_lr',
                'rlog', 'lw', 'fd', 'evals', 'split'}
    network_keys = set('''
        W projection_after projection_stages af_raw accept_timeout actckpt amp54 ancpu auth_file bwmb ckpt data54 dcos dcos_every
        diloco dtop elag fix fl free ft gnlog hosts inject log_every lport lr_damp mb
        memcap_gb memprof msave msgdir mstat nanguard netem nsteps outer_timeout pevery
        pffn pinasync ping_s pod_deadline rbcpu reseed resume_step sync tf32 tprof train
        twmb wire wire_act wire_bw wire_dt wire_embg wire_rows xmarks arch allow_rfd_nofix
        mirror_check stream_dtop top_lookahead
    '''.split())
    unknown = set(cfg) - set(DEF) - EXTRA_KEYS - network_keys
    bad = sorted(k for k in cfg if k in DEF and k not in EXTRA_KEYS and
                 (k in inactive or (k not in DEF_NET and k not in supported)) and cfg[k] != DEF[k])
    bad.extend(sorted(k for k in unknown if not k.startswith('_')))
    if bad:
        raise ValueError('Unsupported network trainer settings: ' + ', '.join(bad))
    for key in ('stream_dtop','top_lookahead'):
        if key in cfg and cfg[key] not in (0, 1):
            raise ValueError(key + ' must be 0 or 1')
    if 'gd_ref' in cfg and cfg['gd_ref'] not in (0, 1, '0', '1', False, True):
        raise ValueError('gd_ref must be 0 (legacy live-sequence window ratios) or 1 (fixed-reference probe, the default)')


def amp_requested(cfg):
    """CX99: a cfg saved by a run carries `amp54: true` (not `amp`): both mean bf16 autocast, so a rebuilt config keeps it."""
    return bool(cfg.get('amp') or cfg.get('amp54'))
def identity(cfg):
    c = {k: v for k, v in cfg.items() if k not in VOLATILE and not str(k).startswith('_')}
    for k, drop in VOLATILE_SUB.items():
        if isinstance(c.get(k), dict): c[k] = {a: b for a, b in c[k].items() if a not in drop}
    if (cfg.get('diloco') or {}).get('R', 1) and int((cfg.get('diloco') or {}).get('R', 1)) > 1: c.pop('train', None)   # replicas read their own data shard by design
    c['amp'] = amp_requested(cfg); c.pop('amp54', None)
    return c
def config_id(cfg): return hashlib.sha256(json.dumps(identity(cfg), sort_keys=True, default=str).encode()).hexdigest()
def code_sha():
    h = hashlib.sha256()
    for f in sorted(os.listdir(HERE)):
        if f.endswith('.py'): h.update(f.encode()); h.update(open(os.path.join(HERE, f), 'rb').read())
    return h.hexdigest()
def git_info(cfg):
    out = dict(commit=cfg.get('code_commit') or os.environ.get('CORE_COMMIT') or 'unversioned', dirty=None, code_sha256=code_sha())
    try:
        top = subprocess.run(['git', '-C', HERE, 'rev-parse', '--show-toplevel'], capture_output=True, text=True, timeout=10)
        if top.returncode == 0:
            out['commit'] = cfg.get('code_commit') or subprocess.run(['git', '-C', HERE, 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=10).stdout.strip()
            out['dirty'] = bool(subprocess.run(['git', '-C', HERE, 'status', '--porcelain', '--', HERE], capture_output=True, text=True, timeout=20).stdout.strip())
    except Exception: pass
    return out
def _sha_of(path):
    try:
        sc = path + '.sha256'
        if os.path.exists(sc): return open(sc).read().split()[0]
        if os.path.getsize(path) < 300 * 2**20: return hashlib.sha256(open(path, 'rb').read()).hexdigest()
    except OSError: pass
    return None
def _hw():
    d = dict(host=socket.gethostname(), pod_id=os.environ.get('RUNPOD_POD_ID'), gpu=None)
    try:
        import torch
        if torch.cuda.is_available(): d['gpu'] = torch.cuda.get_device_name(0)
    except Exception: pass
    return d
def planned_schedule(cfg):
    st = cfg.get('steer') or {}; sched = dict(initial=st.get('initial'), versions=[])
    d = st.get('dir')
    try:
        vd = os.path.join(d, 'versions')
        for f in sorted(os.listdir(vd)):
            if f.endswith('.json'): sched['versions'].append(json.load(open(os.path.join(vd, f))))
    except Exception: pass
    return sched

class Manifest:
    def __init__(s, path, rounds_path, doc, rid, p, H):
        s.path, s.rounds_path, s.doc, s.rid, s.p, s.H = path, rounds_path, doc, rid, p, H; s.lock = threading.Lock(); s.leader = (rid == 0 and p == 0)
    def round_change(s, step, version, old, new):
        if not s.leader: return
        rnd = (int(step) // s.H) if s.H else int(step)
        rows = []
        for k in sorted(set(old or {}) | set(new or {})):
            if (old or {}).get(k) != (new or {}).get(k): rows.append(dict(step=int(step), round=rnd, version=version, knob=k, old=(old or {}).get(k), new=(new or {}).get(k)))
        if not rows: return
        with s.lock:
            with open(s.rounds_path, 'a') as f:
                for r in rows: f.write(json.dumps(r, default=str) + '\n')
ACTIVE = [None]
def round_change(step, version, old, new):
    if ACTIVE[0] is not None: ACTIVE[0].round_change(step, version, old, new)

GUARD_FILES = ['solcore.py', 'solnet.py', 'bguard.py', 'sol.py', 'solckpt.py', 'steerlib.py', 'manifest.py', 'diloco.py', 'cx59run.py', 'diloco_core.py', 'model.py', 'cx16.py']
def core_id():
    """core F86: id of the trainer code actually running (same algorithm as core/tools/core_guard.py)."""
    h = hashlib.md5()
    for f in GUARD_FILES:
        q = os.path.join(HERE, f); h.update(f.encode()); h.update(open(q, 'rb').read() if os.path.exists(q) else b'<missing>')
    return h.hexdigest()[:12]
def guard(cfg):
    """core F86 launch guard: with core_guard: 1 (set by orch84 for every pod launch) the running code must be the approved core the launcher checked."""
    cid = core_id()
    if cfg.get('core_guard') in (1, True, '1') and cfg.get('core_id_expected') != cid:
        sys.stderr.write('CORE GUARD: running code id %s != approved core id %s -> refused (exit 80)\n' % (cid, cfg.get('core_id_expected'))); sys.stderr.flush(); sys.exit(80)
    return cid
def start(cfg, resolved, kind, p, outp, stem_dir=None):
    """returns the Manifest (or None when cfg manifest=0). resolved = defaults + cfg. Exit 79 on a resume with another run id / config."""
    cid = guard(cfg)
    if cfg.get('manifest', 1) in (0, False, '0'): return None
    dl = cfg.get('diloco') or {}; rid = int(dl.get('rid', 0) or 0)
    run_dir = cfg.get('run_dir'); run_id = cfg.get('run_id') or os.path.basename(outp.rstrip('/')); exp = cfg.get('exp') or ''
    if run_dir:
        os.makedirs(run_dir, exist_ok=True); lead = rid == 0 and p == 0
        path = os.path.join(run_dir, 'manifest.json' if lead else 'manifest_r%ds%d.json' % (rid, p)); rpath = os.path.join(run_dir, 'manifest_rounds.jsonl')
    else:
        path = '%s%s.manifest.json' % (outp, '' if kind == 'single' else '_p%d' % p); rpath = '%s%s.manifest_rounds.jsonl' % (outp, '' if kind == 'single' else '_p%d' % p)
    res = dict(resolved); res['amp'] = amp_requested(cfg)
    src = None
    if resolved.get('resume'): src = dict(kind='ckpt', path=resolved['resume'], sha256=_sha_of(resolved['resume']))
    elif resolved.get('resume_step'):
        ck = (resolved.get('ckpt') or {}).get('dir'); src = dict(kind='step', step=int(resolved['resume_step']), ckpt_dir=ck)
        try:
            cand = sorted(f for f in os.listdir(ck) if re.search(r'_p%d_s0*%d\.pt$' % (p, int(resolved['resume_step'])), f)); fn = os.path.join(ck, cand[-1]) if cand else None
            src['path'] = fn; src['sha256'] = _sha_of(fn) if fn else None
        except Exception: pass
    doc = dict(manifest_version=1, run_id=run_id, exp=exp, arm=cfg.get('arm') or run_id, kind=kind, stage=p, replica=rid, git=dict(git_info(cfg), core_id=cid, core_guard=bool(cfg.get('core_guard'))), config=json.loads(json.dumps(res, default=str)),
               config_id=config_id(res), knob_schedule=planned_schedule(cfg), resume=src, hardware=_hw(), start_time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), start_unix=time.time())
    resuming = bool(resolved.get('resume') or resolved.get('resume_step'))
    if resuming and os.path.exists(path):
        try: old = json.load(open(path))
        except Exception: old = None
        override = cfg.get('manifest_override') in (1, True, '1')
        if old and (old.get('run_id') != doc['run_id'] or old.get('config_id') != doc['config_id']):
            diff = sorted(k for k in set(old.get('config', {})) | set(doc['config']) if k not in VOLATILE and old.get('config', {}).get(k) != doc['config'].get(k))[:12]
            msg = 'MANIFEST MISMATCH on resume: manifest run_id %s / config_id %s vs this start %s / %s; differing keys %s' % (old.get('run_id'), str(old.get('config_id'))[:12], doc['run_id'], doc['config_id'][:12], diff)
            if not override: sys.stderr.write(msg + ' -> refused (set manifest_override: 1 to override)\n'); sys.stderr.flush(); sys.exit(79)
            sys.stderr.write(msg + ' -> OVERRIDDEN\n'); doc['override'] = dict(was=dict(run_id=old.get('run_id'), config_id=old.get('config_id')), time=time.strftime('%F %T'))
        if old and 'prior_starts' in old: doc['prior_starts'] = old['prior_starts']
        if old: doc.setdefault('prior_starts', []).append(dict(start_time=old.get('start_time'), resume=old.get('resume'), hardware=old.get('hardware'), git=old.get('git'), config_id=old.get('config_id')))
    tmp = '%s.tmp%d' % (path, os.getpid()); json.dump(doc, open(tmp, 'w'), indent=1, default=str); os.replace(tmp, path)
    M = Manifest(path, rpath, doc, rid, p, int(dl.get('H', 0) or 0)); ACTIVE[0] = M
    return M
