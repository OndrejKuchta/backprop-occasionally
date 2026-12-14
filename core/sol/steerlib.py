"""CX83 steerlib: LIVE SCHEDULE STEERING for the Anticipated Feedback trainers (single-process cx83core and lockstep cx83net).

A *schedule* maps the global lockstep step to knob values. It is stored as an append-only chain of *versions* (<run>/steer/versions/vNNNN.json).
Version k is a COMPLETE knob table with an `apply_from_step`; the value of a knob at step s is evaluated from the newest version whose apply_from_step <= s.
Every process derives its settings locally from the step number (no per-step messaging). Live edits = a new version file; the reader (stage 0, or the single process)
polls the directory at poll steps (s % poll == 0), validates the new version and, in the multi-process trainer, broadcasts the ACCEPTED records over the lockstep
channel (kind STEER, chained p -> p+1) so every stage switches at exactly the same step. Rejected versions never crash a run.

Training-length units (Ondrej t982u): every `at` may be "140x" (x = tokens per parameter, global over all replicas), "0.7run" (fraction of the run),
"step:200" / `at_step` (raw step override) or a bare int (raw step). steps_per_x = unit / (B * L * R) (unit = non-embedding params, the program's x unit).

Knobs (type, range): anc (int period of the true-wish anchor, 0 = off; the 'K=10' of conversation), plr_mult (decoder lr multiplier, optional cosine), lr_mult (body lr multiplier),
rep_on (0/1 replay), repk (replay samples / decoder / step), repw (replay loss weight), bp_on (0/1 final exact-BP phase; single-process core only).
A knob that is absent from the active version = legacy behaviour (cfg values), so an absent / empty schedule is bit-identical to the old code."""
import os, sys, json, math, time, hashlib, bisect, fractions, glob, re, socket

SCHEMA = 1
KNOBS = {   # name: (type, lo, hi)
    'anc': ('int', 0, 10 ** 6), 'plr_mult': ('float', 0.0, 1000.0), 'lr_mult': ('float', 0.0, 1000.0),
    'rep_on': ('bool', 0, 1), 'repk': ('int', 0, 64), 'repw': ('float', 0.0, 100.0), 'bp_on': ('bool', 0, 1),
    'wu': ('int', 1, 10 ** 9), 'lrfloor': ('float', 0.0, 1.0)}   # wu = warmup steps, lrfloor = cosine floor (fraction of peak lr); both change the lr FORMULA from apply_from on (step change unless ramped)
SUPPORT = {'core': set(KNOBS), 'net': {'anc', 'plr_mult', 'lr_mult', 'rep_on', 'repk', 'repw', 'wu', 'lrfloor'}}

class SteerError(Exception): pass

def canon(o): return json.dumps(o, sort_keys=True, separators=(',', ':'))
def sha(o): return hashlib.sha256(canon(o).encode()).hexdigest()
def now(): return time.strftime('%Y-%m-%dT%H:%M:%S%z')

# ------------------------------------------------------------------ geometry / unit conversion
class Geo:
    """unit = tokens per x (non-embedding params), B*L tokens per step per replica, R replicas, steps = total steps per replica."""
    def __init__(s, unit, B, L, R=1, steps=None, bx=None):
        s.unit, s.B, s.L, s.R = int(unit), int(B), int(L), int(R)
        s.steps = int(steps) if steps is not None else (int(bx * unit) // (s.B * s.L * s.R) if bx is not None else None)
    @property
    def steps_per_x(s): return fractions.Fraction(s.unit, s.B * s.L * s.R)
    def step_of_x(s, x): return int(fractions.Fraction(str(x)) * s.unit // (s.B * s.L * s.R))
    def x_of_step(s, st): return float(st * s.B * s.L * s.R / s.unit)
    def to_dict(s): return dict(unit=s.unit, B=s.B, L=s.L, R=s.R, steps=s.steps)
    @staticmethod
    def from_dict(d): return Geo(d['unit'], d['B'], d['L'], d.get('R', 1), d.get('steps'))
    def same(s, o): return s.to_dict() == o.to_dict()

_RX = re.compile(r'^\s*([0-9]*\.?[0-9]+(?:e[+-]?\d+)?)\s*(x|run|%)\s*$', re.I)
def resolve_at(at, geo, at_step=None):
    """-> (step:int, human description). at: '140x' | '0.7run' | '70%' | 'step:200' | '200s' | int (raw step). at_step overrides."""
    if at_step is not None:
        if not isinstance(at_step, int) or isinstance(at_step, bool) or at_step < 0: raise SteerError('at_step must be an int >= 0, got %r' % (at_step,))
        return at_step, 'step %d (raw)' % at_step
    if isinstance(at, bool) or at is None: raise SteerError('bad `at`: %r' % (at,))
    if isinstance(at, int):
        if at < 0: raise SteerError('negative step %d' % at)
        return at, 'step %d (raw)' % at
    if isinstance(at, float): raise SteerError('`at` float %r: use "<n>x", "<f>run" or an int step' % at)
    t = str(at).strip()
    m = re.match(r'^(?:step:|s)?(\d+)(?:s|step)?$', t)
    if m and not _RX.match(t):
        return int(m.group(1)), 'step %d (raw)' % int(m.group(1))
    m = _RX.match(t)
    if not m: raise SteerError('cannot parse `at`=%r' % (at,))
    v, u = m.group(1), m.group(2).lower()
    if u == 'x': st = geo.step_of_x(v); return st, '%sx -> step %d (steps_per_x %.4f)' % (v, st, float(geo.steps_per_x))
    if geo.steps is None: raise SteerError('run length unknown, cannot resolve %r' % (at,))
    f = fractions.Fraction(v) / (100 if u == '%' else 1)
    st = int(f * geo.steps); return st, '%s%s -> step %d of %d' % (v, u, st, geo.steps)

def resolve_len(v, geo, default=None):
    """a length in steps from '10x' / '0.1run' / int steps"""
    if v is None: return default
    if isinstance(v, int) and not isinstance(v, bool): return max(1, v)
    st, _ = resolve_at(v, geo); return max(1, st)

# ------------------------------------------------------------------ schedule evaluation
def _norm_seg(knob, seg):
    if not isinstance(seg, dict): raise SteerError('%s: segment must be an object, got %r' % (knob, seg))
    allowed = {'at', 'at_step', 'v', 'ramp', 'shape', 'cos'}
    bad = set(seg) - allowed
    if bad: raise SteerError('%s: unknown segment keys %s' % (knob, sorted(bad)))
    if 'at' not in seg and 'at_step' not in seg: raise SteerError('%s: segment without `at`' % knob)
    return seg

class Schedule:
    """one resolved version"""
    def __init__(s, rec, geo):
        s.rec, s.geo = rec, geo; s.res = {}; s.desc = {}
        knobs = rec.get('knobs')
        if not isinstance(knobs, dict): raise SteerError('`knobs` must be an object')
        for k, segs in knobs.items():
            if k not in KNOBS: raise SteerError('unknown knob %r (known: %s)' % (k, sorted(KNOBS)))
            typ, lo, hi = KNOBS[k]
            if not isinstance(segs, list) or not segs: raise SteerError('%s: needs a non-empty list of segments' % k)
            out = []; prev = -1
            for sg in segs:
                sg = _norm_seg(k, sg); a, d = resolve_at(sg.get('at'), geo, sg.get('at_step'))
                if a <= prev: raise SteerError('%s: segments must be strictly increasing in time (%s resolves to step %d <= %d)' % (k, sg.get('at', sg.get('at_step')), a, prev))
                prev = a
                cos = sg.get('cos')
                if cos is not None:
                    if typ != 'float': raise SteerError('%s: cos only for float knobs' % k)
                    if not isinstance(cos, dict) or set(cos) - {'floor'}: raise SteerError('%s: cos must be {"floor": f}' % k)
                    fl = cos.get('floor', 0.0)
                    if not _num(fl) or not (0 <= fl <= 1): raise SteerError('%s: cos.floor must be in [0,1]' % k)
                v = sg.get('v', 1.0 if cos is not None else None)
                if v is None: raise SteerError('%s: segment without `v`' % k)
                v = _typed(k, typ, v, lo, hi)
                ramp = resolve_len(sg['ramp'], geo) if sg.get('ramp') is not None else 0
                if ramp and typ != 'float': raise SteerError('%s: ramps only for float knobs' % k)
                if ramp and cos is not None: raise SteerError('%s: ramp and cos cannot be combined' % k)
                if ramp and not out: raise SteerError('%s: the first segment cannot ramp (nothing to ramp from)' % k)
                shape = sg.get('shape', 'linear')
                if shape not in ('linear', 'cosine'): raise SteerError('%s: shape must be linear|cosine' % k)
                out.append(dict(a=a, v=v, ramp=ramp, shape=shape, floor=(cos['floor'] if cos is not None else None), cos=cos is not None, desc=d))
            s.res[k] = out
    def _val(s, k, i, st):
        g = s.res[k][i]
        if g['cos']:
            S = s.geo.steps
            if S is None: raise SteerError('cos needs the run length')
            c_ = g['floor'] + (1 - g['floor']) * 0.5 * (1 + math.cos(math.pi * (st - g['a']) / max(1, S - g['a'])))   # same expression as CX82 plr2 cos
            return c_ if g['v'] == 1.0 else g['v'] * c_
        if g['ramp'] and st < g['a'] + g['ramp']:
            p0 = s._val(k, i - 1, g['a']); fr = (st - g['a']) / g['ramp']
            if g['shape'] == 'cosine': fr = 0.5 * (1 - math.cos(math.pi * fr))
            return p0 + (g['v'] - p0) * fr
        return g['v']
    def at(s, k, st):
        segs = s.res.get(k)
        if not segs: return None
        i = bisect.bisect_right([g['a'] for g in segs], st) - 1
        return None if i < 0 else s._val(k, i, st)
    def knobs(s, st):
        out = {}
        for k in s.res:
            v = s.at(k, st)
            if v is not None: out[k] = v
        return out

def _num(v): return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
def _typed(k, typ, v, lo, hi):
    if typ == 'int':
        if isinstance(v, bool) or not isinstance(v, int): raise SteerError('%s: needs an integer, got %r' % (k, v))
    elif typ == 'bool':
        if isinstance(v, bool): v = int(v)
        if v not in (0, 1) or isinstance(v, float): raise SteerError('%s: needs 0/1, got %r' % (k, v))
    else:
        if not _num(v): raise SteerError('%s: needs a finite number, got %r' % (k, v))
        v = float(v)
    if not (lo <= v <= hi): raise SteerError('%s: %r out of range [%s, %s]' % (k, v, lo, hi))
    return v

def make_record(version, parent, apply_from, knobs, geo, note='', author='steer.py', branch_of=None, extra=None, parent_hash=None):
    """build a version record. apply_from: any `at` spec (resolved here). parent_hash (CX84) = hash of the parent record: the record only applies on top of exactly that chain."""
    st, desc = resolve_at(apply_from, geo)
    rec = dict(schema=SCHEMA, version=int(version), parent=parent, apply_from_step=st, apply_from_spec=apply_from, apply_from_desc=desc, knobs=knobs, note=note, author=author, created=now())
    if parent_hash is not None: rec['parent_hash'] = parent_hash
    if branch_of: rec['branch_of'] = branch_of
    if extra: rec.update(extra)
    rec['hash'] = rec_hash(rec); return rec

def rec_hash(rec):
    d = dict(version=rec['version'], parent=rec['parent'], apply_from_step=rec['apply_from_step'], knobs=rec['knobs'])
    if rec.get('parent_hash') is not None: d['parent_hash'] = rec['parent_hash']   # CX84: only records that carry it (CX83 records hash exactly as before)
    return sha(d)

# ------------------------------------------------------------------ history (the version chain)
class History:
    def __init__(s, geo, trainer, require_ph=False):
        s.geo, s.trainer = geo, trainer; s.recs = []; s.scheds = []; s.require_ph = require_ph
    @property
    def last_version(s): return s.recs[-1]['version'] if s.recs else -1
    def validate(s, rec, cur_step, margin, replay=False):
        """raise SteerError unless `rec` may be appended now. replay=True (resume of an already accepted version): only apply_from > cur_step."""
        if not isinstance(rec, dict): raise SteerError('record is not an object')
        for k in ('version', 'parent', 'apply_from_step', 'knobs', 'hash'):
            if k not in rec: raise SteerError('missing field %r' % k)
        if rec.get('schema') != SCHEMA: raise SteerError('schema %r != %d' % (rec.get('schema'), SCHEMA))
        if not isinstance(rec['version'], int) or isinstance(rec['version'], bool): raise SteerError('version must be an int')
        if rec['version'] <= s.last_version: raise SteerError('version %d is not newer than %d' % (rec['version'], s.last_version))
        if rec['parent'] != (s.last_version if s.recs else None): raise SteerError('parent %r != active head %r (edit was made on a stale head; re-propose)' % (rec['parent'], s.last_version if s.recs else None))
        if not isinstance(rec['apply_from_step'], int) or isinstance(rec['apply_from_step'], bool): raise SteerError('apply_from_step must be an int')
        if rec_hash(rec) != rec['hash']: raise SteerError('hash mismatch (file was edited by hand or corrupted)')
        ph = s.recs[-1]['hash'] if s.recs else None   # CX84 (H2): a record written for another chain (parent / branch with the same version numbers) must not apply here
        if rec.get('parent_hash') is not None and rec['parent_hash'] != ph: raise SteerError('parent_hash %s != hash of the active head %s (the edit was written for a different run / branch chain)' % (str(rec['parent_hash'])[:12], str(ph)[:12]))
        if s.require_ph and s.recs and rec.get('parent_hash') is None: raise SteerError('record has no parent_hash (cfg steer.require_parent_hash): re-propose with CX84 steer.py')
        sc = Schedule(rec, s.geo)
        bad = set(sc.res) - SUPPORT[s.trainer]
        if bad: raise SteerError('knob(s) %s not supported by the %s trainer (supported: %s)' % (sorted(bad), s.trainer, sorted(SUPPORT[s.trainer])))
        if s.recs:
            if rec['apply_from_step'] <= s.recs[-1]['apply_from_step']: raise SteerError('apply_from_step %d must be after the previous version apply step %d' % (rec['apply_from_step'], s.recs[-1]['apply_from_step']))
            lim = cur_step if replay else cur_step + margin
            if rec['apply_from_step'] <= lim:
                raise SteerError('apply_from_step %d is not in the future: run is at step %d (+ safety margin %d) -> the edit is too late' % (rec['apply_from_step'], cur_step, 0 if replay else margin))
        return sc
    def append(s, rec, cur_step, margin, replay=False):
        sc = s.validate(rec, cur_step, margin, replay); s.recs.append(rec); s.scheds.append(sc); return sc
    def append_unchecked(s, rec):   # restoring a verified chain
        sc = Schedule(rec, s.geo); s.recs.append(rec); s.scheds.append(sc)
    def truncate(s, n):   # CX84: keep the first n records (fork / leader replacement)
        drop = s.recs[n:]; s.recs = s.recs[:n]; s.scheds = s.scheds[:n]; return drop
    def copy(s):
        h = History(s.geo, s.trainer, s.require_ph); h.recs = list(s.recs); h.scheds = list(s.scheds); return h
    def idx(s, st):
        i = bisect.bisect_right([r['apply_from_step'] for r in s.recs], st) - 1
        return i
    def knobs(s, st):
        i = s.idx(st); return {} if i < 0 else s.scheds[i].knobs(st)
    def active(s, st):
        i = s.idx(st); return None if i < 0 else s.recs[i]
    def chain_hash(s): return sha([r['hash'] for r in s.recs])

# ------------------------------------------------------------------ recipe backends (where the coordinator finds new versions)
def parse_recipe_text(txt):
    """recipe file = JSON (valid YAML 1.2) {"schema":1,"run":..,"versions":[records]}; hand-written block YAML needs PyYAML on the coordinator"""
    try: o = json.loads(txt)
    except ValueError:
        try: import yaml
        except ImportError: raise SteerError('recipe is not JSON and PyYAML is not installed on the coordinator')
        try: o = yaml.safe_load(txt)
        except Exception as e: raise SteerError('recipe is not valid YAML/JSON: %s' % e)
    if not isinstance(o, dict) or not isinstance(o.get('versions'), list): raise SteerError('recipe must be an object with a `versions` list')
    return o

class LocalBackend:
    """toy / local-file backend: <run>/steer/versions/vNNNN.json files (one per version)"""
    name = 'local'
    def __init__(s, rt): s.rt = rt
    def kick(s): pass
    def candidates(s, known, replay):
        out = []
        try: names = sorted(f for f in os.listdir(s.rt.vdir) if re.match(r'^v\d{4}\.json$', f))
        except OSError: names = []
        for f in names:
            n = int(f[1:5])
            if n <= known: continue
            marker = os.path.exists(os.path.join(s.rt.vdir, 'v%04d.accepted' % n))
            try: rec = json.load(open(os.path.join(s.rt.vdir, f)))
            except (ValueError, OSError) as e: rec = SteerError('malformed JSON: %s' % e)
            out.append((n, rec, replay and marker, f))
        return out
    def source_info(s): return dict(backend='local')

class RemoteBackend:
    """R>1: the stage 0 of a replica other than 0 does not read any recipe; replica 0's coordinator pushes its accepted records here at the DiLoCo outer sync (kind SREC)."""
    name = 'remote'
    def __init__(s, rt): s.rt = rt; s.pending = {}; s.stop = None
    def kick(s): pass
    def push(s, recs, stop_at=None):
        for r in recs: s.pending[r['version']] = r
        if stop_at is not None: s.stop = stop_at
    def plist(s): return [r for _, r in sorted(s.pending.items())]
    def candidates(s, known, replay):
        out = [(n, r, False, 'replica0') for n, r in sorted(s.pending.items()) if n > known]; s.pending = {}; return out
    def source_info(s): return dict(backend='remote')

class HFBackend:
    def __init__(self, *args, **kwargs):
        raise ValueError("This release uses local steering files only.")

class SteerRT:
    """cfg['steer'] = {dir, poll, check, margin, eval, autoshow, initial}. reader = the process that reads the directory (stage 0 / single process)."""
    def __init__(s, scfg, geo, trainer, stage=0, reader=True, rid=0, rmode=False):
        s.cfg = scfg; s.geo = geo; s.trainer = trainer; s.stage = stage; s.reader = reader; s.rid = rid; s.rmode = bool(rmode); s.H = None; s.rej_seen = set(); s.src = None
        s.dir = scfg.get('dir'); s.vdir = os.path.join(s.dir, 'versions') if s.dir else None
        if reader and not s.dir:
            raise SteerError("steer.dir is required on the reader for schedule versions and stop requests")
        s.poll = resolve_len(scfg.get('poll'), geo, 1)
        s.check = resolve_len(scfg.get('check'), geo, 0) if scfg.get('check') else 0
        s.margin = resolve_len(scfg.get('margin'), geo, 2 * s.poll)
        s.eval_every = resolve_len(scfg.get('eval'), geo, 0) if scfg.get('eval') else 0
        s.hist = History(geo, trainer, bool(scfg.get('require_parent_hash'))); s.stop_at = None; s.stop_req_seen = None; s._cur = None; s._kc = {}
        if s.dir: os.makedirs(os.path.join(s.dir, 'versions'), exist_ok=True); os.makedirs(os.path.join(s.dir, 'control'), exist_ok=True)
        s.known_paths = set()
        bk = scfg.get('backend', 'local')
        if s.rmode:   # CX84 (C1): R>1 -- EVERY replica's stage 0 consumes the queue filled at the DiLoCo outer sync by the current leader (lowest present replica); src = where a leader reads edits
            s.backend = RemoteBackend(s)
            if reader: s.src = HFBackend(s, bk) if (isinstance(bk, dict) and bk.get('type') == 'hf') else LocalBackend(s)
        elif isinstance(bk, dict) and bk.get('type') == 'hf' and reader: s.backend = HFBackend(s, bk)
        elif isinstance(bk, dict) and bk.get('type') == 'remote' and reader: s.backend = RemoteBackend(s)
        else: s.backend = LocalBackend(s)
    # --- logging
    def log(s, kind, **kw):
        row = dict(t=round(time.time(), 3), kind=kind, stage=s.stage, rid=s.rid, **kw)
        print('STEER ' + json.dumps(row), flush=True)
        if s.dir:
            try:
                with open(os.path.join(s.dir, 'events%s.jsonl' % ('' if s.stage == 0 else '_p%d' % s.stage)), 'a') as f: f.write(json.dumps(row) + '\n')
            except OSError: pass
    def resolved_log(s):
        s.log('RESOLVED', geo=s.geo.to_dict(), steps_per_x=float(s.geo.steps_per_x), poll_steps=s.poll, poll_x=round(s.poll / float(s.geo.steps_per_x), 6),
              check_steps=s.check, eval_steps=s.eval_every, margin_steps=s.margin)
    # --- initial / restore
    def init_fresh(s, initial_knobs=None):
        """reader of a fresh run: v0000 from the directory if present, else from cfg initial knobs (written to disk)"""
        p0 = os.path.join(s.vdir, 'v0000.json')
        if os.path.exists(p0):
            rec = json.load(open(p0)); s.hist.validate(rec, 0, 0); s.hist.append(rec, 0, 0)
        else:
            rec = make_record(0, None, 0, initial_knobs or {}, s.geo, note='initial schedule (cfg)', author='trainer')
            s.hist.append(rec, 0, 0); _write_json(p0, rec)
            _write_json(os.path.join(s.vdir, 'v0000.accepted'), dict(poll_step=0, apply_from_step=0, hash=rec['hash']))
        s.log('INIT', version=0, hash=s.hist.recs[0]['hash'], knobs=list(s.hist.recs[0]['knobs']))
    def state_dict(s):   # recipe hash (chain) is stored in every checkpoint; CX84: + the R>1 queue (records delivered at an outer sync, appended at the next poll)
        d = dict(schema=SCHEMA, geo=s.geo.to_dict(), records=list(s.hist.recs), stop_at=s.stop_at, chain=s.hist.chain_hash(), source=s.backend.source_info())
        if s.rmode: d['pending'] = s.backend.plist(); d['pending_stop'] = s.backend.stop
        if getattr(s, 'reseed', None): d['reseed'] = s.reseed   # CX84 (M1): single-process trainer marks a noise-control reseed as done
        return d
    def load_state(s, st):
        if not Geo.from_dict(st['geo']).same(s.geo): raise SteerError('checkpoint geometry %s != run geometry %s' % (st['geo'], s.geo.to_dict()))
        s.hist = History(s.geo, s.trainer)
        for r in st['records']:
            if rec_hash(r) != r['hash']: raise SteerError('checkpoint schedule record v%s fails its hash' % r.get('version'))
            s.hist.append_unchecked(r)
        s.stop_at = st.get('stop_at'); s._kc = {}; s._cur = None; s.reseed_ck = st.get('reseed')
        if s.rmode:
            s.backend.pending = {r['version']: r for r in st.get('pending', [])}; s.backend.stop = st.get('pending_stop')
        s.log('RESTORED', versions=[(r['version'], r['apply_from_step'], r['hash'][:12]) for r in s.hist.recs], chain=s.hist.chain_hash()[:16])
    def adopt(s, payload, step=None):
        """non-reader stages: take the reader's full history at start (verifying it extends / equals what the checkpoint restored).
        CX84: a differing tail that has not applied yet at `step` (re-join after a leader replacement) is replaced instead of failing."""
        recs = payload['history']
        have = s.hist.recs; k = 0
        while k < min(len(have), len(recs)) and have[k]['hash'] == recs[k]['hash']: k += 1
        if k < len(have):
            bad = [r for r in have[k:] if step is None or r['apply_from_step'] <= step]
            if bad: raise SteerError('this stage restored a schedule that differs from the reader (v%s %s)' % (bad[0]['version'], bad[0]['hash'][:12]))
            s.log('ADOPT_REPLACE', dropped=[(r['version'], r['hash'][:12]) for r in have[k:]]); s.hist.truncate(k); have = s.hist.recs
        for r in recs[len(have):]: s.hist.append_unchecked(r)
        s.stop_at = payload.get('stop_at', s.stop_at); s._kc = {}; s._cur = None
        s.log('ADOPTED', versions=[(r['version'], r['apply_from_step'], r['hash'][:12]) for r in s.hist.recs], chain=s.hist.chain_hash()[:16])
    def start_payload(s): return dict(kind='start', history=list(s.hist.recs), stop_at=s.stop_at)
    # --- CX84 (C1): R>1 consensus at the DiLoCo outer sync. Every replica's stage 0 sends leader_payload() at outer step O; after the averaging set is agreed, every
    # member applies the payload of the LOWEST member (apply_leader). Only an expected-lowest replica reads new edits (from its src backend) and pre-validates them
    # exactly as every replica will append them at the next poll np = first poll step > O (apply_from > np + margin): acceptance is deterministic, no replica can diverge.
    def known_chain(s): return list(s.hist.recs) + (s.backend.plist() if s.rmode else [])
    def leader_payload(s, O, read=True):
        np_ = (O // s.poll + 1) * s.poll; chain = s.known_chain(); new = []; stop_at = s.backend.stop if s.backend.stop is not None else s.stop_at
        if read and s.src is not None:
            tmp = History(s.geo, s.trainer, s.hist.require_ph)
            for r in chain: tmp.append_unchecked(r)
            s.src.kick(); src_name = s.src.name
            for n, rec, _rpl, src in s.src.candidates(tmp.last_version, False):
                try:
                    if isinstance(rec, SteerError): raise rec
                    if isinstance(rec, dict) and rec.get('version') != n: raise SteerError('record v%04d contains version %r' % (n, rec.get('version')))
                    tmp.append(rec, np_, s.margin); new.append(rec)
                    s.log('LEADER_ACCEPT', version=n, hash=rec['hash'], apply_from_step=rec['apply_from_step'], outer_step=O, next_poll=np_, source=s.src.source_info())
                except SteerError as e:
                    rk = (n, rec.get('hash') if isinstance(rec, dict) else str(rec))
                    if rk not in s.rej_seen:
                        s.rej_seen.add(rk); s.log('REJECT', version=n, reason=str(e), outer_step=O, next_poll=np_, source=src)
                        try:
                            _write_json(os.path.join(s.vdir, 'v%04d.rejected.json' % n), rec if not isinstance(rec, SteerError) else str(rec))
                            _write_json(os.path.join(s.vdir, 'v%04d.reject_reason.json' % n), dict(reason=str(e), outer_step=O, t=round(time.time(), 3)))
                        except OSError: pass
                    if src_name == 'hf': break
                    if src_name == 'local':
                        try: os.replace(os.path.join(s.vdir, 'v%04d.json' % n), os.path.join(s.vdir, 'v%04d.rejected.json' % n))
                        except OSError: pass
            q = None; sp = os.path.join(s.dir, 'control', 'stop.json') if s.dir else None
            if sp and os.path.exists(sp):
                try: q = json.load(open(sp))
                except (ValueError, OSError): q = None
            elif getattr(s.src, 'stop_req', None): q = s.src.stop_req()
            if q is not None and canon(q) != s.stop_req_seen:
                s.stop_req_seen = canon(q); req = q.get('stop_at_step')
                if isinstance(req, bool) or (req is not None and not isinstance(req, int)): s.log('STOP_REJECT', reason='stop_at_step must be an int')
                else:
                    stop_at = max(int(req) if req is not None else 0, np_ + s.margin); s.log('LEADER_STOP', stop_at=stop_at, outer_step=O)
        return dict(chain=chain + new, stop_at=stop_at, O=O, rid=s.rid, n_new=len(new))
    def apply_leader(s, pl, step):
        """member of the averaging set: take the leader's chain. Records this replica does not have yet go to the queue (appended at the next poll).
        A differing tail that has not applied yet is replaced (leader change); a difference that already applied raises (caller exits -> orchestrator re-joins)."""
        own = s.known_chain(); ch = pl['chain']; k = 0
        while k < min(len(own), len(ch)) and own[k]['hash'] == ch[k]['hash']: k += 1
        if k < len(own):
            bad = [r for r in own[k:] if r['apply_from_step'] <= step]
            if bad: raise SteerError('schedule chain diverged from the leader r%s at an applied version v%s' % (pl.get('rid'), bad[0]['version']))
            nh = len(s.hist.recs)
            if k < nh: s.hist.truncate(k)
            s.backend.pending = {}; s.log('LEADER_REPLACE', leader=pl.get('rid'), dropped=[(r['version'], r['hash'][:12]) for r in own[k:]], outer_step=step)
            own = s.known_chain()
        new = ch[len(own):]
        if new: s.backend.push(new); s.log('SREC', outer_step=step, leader=pl.get('rid'), versions=[r['version'] for r in new])
        if pl.get('stop_at') != s.stop_at and pl.get('stop_at') is not None and pl.get('stop_at') != s.backend.stop:
            s.backend.stop = pl['stop_at']; s.log('SREC_STOP', outer_step=step, leader=pl.get('rid'), stop_at=pl['stop_at'])
    def join_payload(s): return dict(chain=s.known_chain(), napplied=len(s.hist.recs), stop_at=(s.backend.stop if s.rmode and s.backend.stop is not None else s.stop_at))
    def adopt_join(s, pl, J):
        """re-joining replica (stage 0): take the leader's chain at join step J (own restored history may be older; a differing tail must not have applied by J)"""
        own = list(s.hist.recs); ch = pl['chain']; k = 0
        while k < min(len(own), len(ch)) and own[k]['hash'] == ch[k]['hash']: k += 1
        bad = [r for r in own[k:] if r['apply_from_step'] <= J]
        if bad: raise SteerError('re-join: own restored schedule differs from the leader at an applied version v%s' % bad[0]['version'])
        s.hist.truncate(k)
        for r in ch[k:pl['napplied']]: s.hist.append_unchecked(r)
        if s.rmode: s.backend.pending = {r['version']: r for r in ch[pl['napplied']:]}; s.backend.stop = pl.get('stop_at')
        else: s.stop_at = pl.get('stop_at')
        s._kc = {}; s._cur = None; s.log('JOIN_ADOPT', join_step=J, versions=[(r['version'], r['apply_from_step'], r['hash'][:12]) for r in ch], chain=sha([r['hash'] for r in ch])[:16])
    def fork_reset(s, N, rec=None):
        """CX84 (H1): a branch resumed from the parent's checkpoint N keeps only the parent's versions with apply_from_step <= N (a parent version accepted before N
        but applying later must not leak into the branch), then appends the branch's own version (cfg steer.fork.record; replay check apply_from > N)."""
        k = 0
        while k < len(s.hist.recs) and s.hist.recs[k]['apply_from_step'] <= N: k += 1
        drop = s.hist.truncate(k)
        if s.rmode: s.backend.pending = {}; s.backend.stop = None
        s.stop_at = None; s._kc = {}; s._cur = None
        if drop: s.log('FORK_TRUNCATE', step=N, dropped=[(r['version'], r['apply_from_step'], r['hash'][:12]) for r in drop])
        if rec is not None and s.reader:
            s.hist.append(rec, N, 0, replay=True); s.log('FORK_VERSION', step=N, version=rec['version'], hash=rec['hash'], apply_from_step=rec['apply_from_step'])
            if s.vdir:
                _write_json(os.path.join(s.vdir, 'v%04d.json' % rec['version']), rec)
                _write_json(os.path.join(s.vdir, 'v%04d.accepted' % rec['version']), dict(poll_step=N, apply_from_step=rec['apply_from_step'], hash=rec['hash'], fork=True))
    # --- per-step
    def poll_due(s, st): return bool(s.dir or not s.reader) and st % s.poll == 0
    def check_due(s, st): return s.check > 0 and st % s.check == 0
    def read_new(s, step, replay=False):
        """reader: scan the directory, validate the next versions, append the accepted ones; returns the payload to broadcast"""
        pl = dict(kind='poll', step=step, accept=[], reject=[], stop_at=None)
        for n, rec, rpl, src in s.backend.candidates(s.hist.last_version, replay):
            f = 'v%04d.json' % n
            try:
                if isinstance(rec, SteerError): raise rec
                if isinstance(rec, dict) and rec.get('version') != n: raise SteerError('record %s contains version %r' % (f, rec.get('version')))
                s.hist.append(rec, step, s.margin, replay=rpl)
                _write_json(os.path.join(s.vdir, 'v%04d.accepted' % n), dict(poll_step=step, apply_from_step=rec['apply_from_step'], hash=rec['hash'], t=round(time.time(), 3), source=s.backend.source_info()))
                if s.backend.name in ('hf', 'remote'): _write_json(os.path.join(s.vdir, f), rec)   # local copy of what HF delivered (audit / fork lineage)
                pl['accept'].append(rec)
                s.log('ACCEPT', version=n, hash=rec['hash'], apply_from_step=rec['apply_from_step'], poll_step=step, how=rec.get('apply_from_desc'), replay=bool(replay), source=s.backend.source_info())
            except SteerError as e:
                rk = (n, rec.get('hash') if isinstance(rec, dict) else str(rec))
                if rk in s.rej_seen:   # CX84 (M3): an HF recipe keeps offering a rejected version at every poll: log / write it once
                    if s.backend.name == 'hf': break
                    continue
                s.rej_seen.add(rk)
                pl['reject'].append((n, str(e)))
                s.log('REJECT', version=n, reason=str(e), poll_step=step, source=src)
                try:
                    if s.backend.name == 'local': os.replace(os.path.join(s.vdir, f), os.path.join(s.vdir, 'v%04d.rejected.json' % n))
                    else: _write_json(os.path.join(s.vdir, 'v%04d.rejected.json' % n), rec if not isinstance(rec, SteerError) else str(rec))
                    _write_json(os.path.join(s.vdir, 'v%04d.reject_reason.json' % n), dict(reason=str(e), poll_step=step, t=round(time.time(), 3)))
                except OSError: pass
                if s.backend.name == 'hf': break   # the recipe is an ordered chain: later versions cannot apply on top of a rejected one (re-propose)
        # control: clean stop request
        sp = os.path.join(s.dir, 'control', 'stop.json')
        if s.backend.name == 'remote':
            if s.backend.stop is not None and s.backend.stop != s.stop_at: s.stop_at = int(s.backend.stop); pl['stop_at'] = s.stop_at; s.log('STOP_ACCEPT', stop_at=s.stop_at, poll_step=step, source='replica0')
        elif os.path.exists(sp) or (getattr(s.backend, 'stop_req', None) and s.backend.stop_req()):
            try:
                q = json.load(open(sp)) if os.path.exists(sp) else s.backend.stop_req(); req = q.get('stop_at_step'); tag = canon(q)
                if tag != s.stop_req_seen:
                    s.stop_req_seen = tag
                    if req is None: req = step + s.margin
                    if not isinstance(req, int) or isinstance(req, bool): raise SteerError('stop_at_step must be an int')
                    if req <= step + (0 if replay else s.margin): req = step + s.margin
                    s.stop_at = int(req); pl['stop_at'] = s.stop_at; s.log('STOP_ACCEPT', stop_at=s.stop_at, poll_step=step)
            except (SteerError, ValueError, OSError) as e: s.log('STOP_REJECT', reason=str(e))
        s.write_state(step); return pl
    def apply_payload(s, pl, step):
        """non-reader stages (reader already appended inside read_new)"""
        if not s.reader:
            for rec in pl.get('accept', []):
                s.hist.append(rec, step, s.margin, replay=True)   # the reader decided; here only structural checks (chain, hash, knobs)
                s.log('ACCEPT', version=rec['version'], hash=rec['hash'], apply_from_step=rec['apply_from_step'], poll_step=pl['step'], how=rec.get('apply_from_desc'))
            for n, why in pl.get('reject', []): s.log('REJECT', version=n, reason=why, poll_step=pl['step'])
            if pl.get('stop_at') is not None: s.stop_at = pl['stop_at']; s.log('STOP_ACCEPT', stop_at=s.stop_at, poll_step=pl['step'])
        s._kc = {}
    def write_state(s, step, extra=None):
        if not (s.dir and s.reader): return
        h = s.hist; a = h.active(step)
        d = dict(step=step, x=round(s.geo.x_of_step(step), 6), t=round(time.time(), 3), active_version=(a or {}).get('version'), active_hash=(a or {}).get('hash'), head_version=h.last_version, chain=h.chain_hash(),
                 history=[dict(version=r['version'], apply_from_step=r['apply_from_step'], hash=r['hash'], desc=r.get('apply_from_desc'), note=r.get('note')) for r in h.recs],
                 knobs_now=h.knobs(step), geo=s.geo.to_dict(), poll=s.poll, margin=s.margin, check=s.check, stop_at=s.stop_at, pid=os.getpid(), trainer=s.trainer)
        if s.rmode and s.H: d['outer_H'] = s.H; d['earliest_apply'] = ((step // s.H) + 1) * s.H // s.poll * s.poll + s.poll + s.margin + 1; d['pending'] = [r['version'] for r in s.backend.plist()]   # CX84 R>1
        if extra: d.update(extra)
        _write_json(os.path.join(s.dir, 'state.json'), d)
    def knobs(s, st):
        """settings for step st (logs a SWITCH the first time a version becomes active on this process)"""
        i = s.hist.idx(st)
        if i != s._cur:
            r = s.hist.recs[i] if i >= 0 else None
            if r is not None:
                s.log('SWITCH', step=st, version=r['version'], hash=r['hash'], apply_from_step=r['apply_from_step'], knobs=s.hist.knobs(st))
                try:
                    import manifest as _MF; af = int(r['apply_from_step']); _MF.round_change(af, r['version'], s.hist.knobs(max(0, af - 1)), s.hist.knobs(af))   # core F81: knob change per round
                except Exception: pass
            s._cur = i
        return s.hist.knobs(st)
    def should_stop(s, st): return s.stop_at is not None and st >= s.stop_at

def _write_json(path, obj):
    tmp = '%s.tmp%d' % (path, os.getpid())
    with open(tmp, 'w') as stream:
        json.dump(obj, stream, indent=1)
    os.replace(tmp, path)

def rt_from_cfg(c, trainer, stage=0, reader=True, rid=0, B=None, L=None, unit=None, R=1, steps=None):
    sc = c.get('steer')
    if not sc: return None
    geo = Geo(unit if unit is not None else c['unit'], B or c['B'], L or c['L'], R, steps)
    return SteerRT(sc, geo, trainer, stage, reader, rid)

# ------------------------------------------------------------------ eval noise helpers (shared by trainers and steer.py)
def paired_delta(a, b):
    """a, b = eval rows {bits:[...], chars:[...]} on the SAME held-out units. -> (delta bpc b-a, standard error from paired per-unit differences)"""
    ba, bb, ca = a['bits'], b['bits'], a['chars']
    if len(ba) != len(bb) or ca != b['chars']: raise SteerError('eval rows are not on identical held-out units')
    n = len(ba); C = float(sum(ca))
    d = [bb[i] - ba[i] for i in range(n)]; md = sum(d) / n
    var = sum((x - md) ** 2 for x in d) / max(1, n - 1)
    return sum(d) / C, math.sqrt(n * var) / C

def conversion_table(cases):
    """cases: list of dict(name, unit, B, L, R, bx_total, marks=[x..]) -> markdown"""
    out = ['| case | unit (params) | B x L | R | tokens/step (all replicas) | steps per x (per replica) | run (x) | total steps/replica | marks (x -> step) |', '|---|---|---|---|---|---|---|---|---|']
    for c in cases:
        g = Geo(c['unit'], c['B'], c['L'], c['R'], bx=c['bx_total'])
        mk = ', '.join('%gx->%d' % (x, g.step_of_x(x)) for x in c.get('marks', []))
        out.append('| %s | %s | %dx%d | %d | %s | %.2f | %g | %d | %s |' % (c['name'], format(c['unit'], ','), c['B'], c['L'], c['R'], format(c['B'] * c['L'] * c['R'], ','), float(g.steps_per_x), c['bx_total'], g.steps, mk))
    return '\n'.join(out)

# ------------------------------------------------------------------ shared trainer helpers
def append_jsonl(path, row):
    with open(path, 'a') as f: f.write(json.dumps(row) + '\n')

def on_check(rt, step, extra=None):
    """steering check interval reached (every `check` steps = e.g. every 10x): marker file + event, and (cfg steer.autoshow) the monitor script in the background"""
    if not rt.dir: return
    row = dict(step=step, x=round(rt.geo.x_of_step(step), 6), t=round(time.time(), 3), chain=rt.hist.chain_hash()[:12], active=(rt.hist.active(step) or {}).get('version'))
    if extra: row.update(extra)
    os.makedirs(os.path.join(rt.dir, 'checks'), exist_ok=True); _write_json(os.path.join(rt.dir, 'checks', 'check_%09d.json' % step), row)
    rt.log('CHECK', step=step, x=row['x'], autoshow=bool(rt.cfg.get('autoshow')))
    if rt.cfg.get('autoshow'):
        import subprocess
        here = os.path.dirname(os.path.abspath(__file__)); runs = os.path.dirname(os.path.abspath(rt.dir))
        try: subprocess.Popen([rt.cfg.get('python') or sys.executable, os.path.join(here, 'steer.py'), 'show', runs, '--auto'], stdout=open(os.path.join(rt.dir, 'autoshow.log'), 'a'), stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as e: rt.log('AUTOSHOW_FAIL', reason=str(e))

# ------------------------------------------------------------------ telemetry analysis (coordinator / steer.py show)
def _med(v):
    v = sorted(x for x in v if x is not None)
    return None if not v else (v[len(v) // 2] if len(v) % 2 else 0.5 * (v[len(v) // 2 - 1] + v[len(v) // 2]))
def _mean(v):
    v = [x for x in v if x is not None]; return sum(v) / len(v) if v else None

def tele_analyze(rows, last=3, base=2, straggler_ratio=1.5, link_ratio=4.0, link_min_ms=5.0):
    """rows: telemetry rows (kind 'tele') of one run. -> dict(stages=[...], links=[...], flags=[...], baseline=...).
    Per (rid, stage): mean of the last `last` summaries; baseline = mean of the first `base` summaries of the same worker."""
    by = {}
    for r in rows:
        if r.get('kind') == 'tele': by.setdefault((r.get('rid', 0), r['stage']), []).append(r)
    st = []
    for (rid, p), rs in sorted(by.items()):
        rs = sorted(rs, key=lambda r: r['step']); cur, b0 = rs[-last:], rs[:base]
        g = [x['gpu']['util'] for x in cur if x.get('gpu')]
        st.append(dict(rid=rid, stage=p, step=rs[-1]['step'], n=len(rs), busy=_mean([x['busy_frac'] for x in cur]), compute_s=_mean([x['compute_s'] for x in cur]), step_s=_mean([x['step_s'] for x in cur]),
                       wait_up_s=_mean([x['wait_up_s'] for x in cur]), wait_down_s=_mean([x['wait_down_s'] for x in cur]), outer_s=_mean([x.get('outer_s') for x in cur]),
                       gpu_util=_mean(g) if g else None, gpu_mem=(max((x['gpu']['mem_mib'] for x in cur if x.get('gpu')), default=None)), base_compute_s=_mean([x['compute_s'] for x in b0]),
                       tele_cpu_frac=cur[-1].get('tele_cpu_frac'), pid=cur[-1].get('pid'),
                       links={q: dict(rtt_ms=_mean([x['links'][q]['rtt_ms'] for x in cur if q in x['links']]), bw_MBps=_mean([x['links'][q]['bw_MBps'] for x in cur if q in x['links']]), sent_MB=sum(x['links'][q]['sent_MB'] for x in cur if q in x['links'])) for q in cur[-1]['links']}))
    flags = []; links = []
    for s_ in st:
        for q, l in s_['links'].items(): links.append(dict(rid=s_['rid'], a=s_['stage'], b=int(q), **l))
    med_c = _med([s_['compute_s'] for s_ in st]); bmax = max([s_['busy'] for s_ in st], default=0)
    for s_ in st:
        # the top stage (output head + loss + decoders) is structurally heavier than the middle stages, so it is only judged against its OWN baseline
        # and against the same stage in the other replicas; middle stages are judged against the other middle stages of the replica (needs >= 2 of them)
        ptop = max(o['stage'] for o in st if o['rid'] == s_['rid']); is_top = s_['stage'] == ptop
        others = [o['compute_s'] for o in st if o is not s_ and o['rid'] == s_['rid'] and o['stage'] != ptop and o['stage'] != 0] if (not is_top and s_['stage'] != 0) else [o['compute_s'] for o in st if o is not s_ and o['stage'] == s_['stage'] and o['rid'] != s_['rid']]
        mo = _med(others)
        s_['vs_others'] = (s_['compute_s'] / mo) if mo and s_['compute_s'] is not None else None
        s_['vs_base'] = (s_['compute_s'] / s_['base_compute_s']) if s_.get('base_compute_s') and s_['n'] > base + 1 else None
        s_['wait_pct'] = 100 * ((s_['wait_up_s'] or 0) + (s_['wait_down_s'] or 0)) / s_['step_s'] if s_['step_s'] else None
        s_['flag'] = ''
        if len(st) > 1 and ((s_['vs_others'] or 0) >= straggler_ratio or (s_['vs_base'] or 0) >= straggler_ratio):
            s_['flag'] = 'STRAGGLER (compute %.1fx %s)' % (max(s_['vs_others'] or 0, s_['vs_base'] or 0), 'its peers' if (s_['vs_others'] or 0) >= (s_['vs_base'] or 0) else 'its own baseline'); flags.append(dict(kind='straggler', rid=s_['rid'], stage=s_['stage'], why=s_['flag']))
    mr = _med([l['rtt_ms'] for l in links]); mb = _med([l['bw_MBps'] for l in links])
    for l in links:
        l['flag'] = ''
        if l['rtt_ms'] is not None and mr is not None and l['rtt_ms'] >= max(link_min_ms, link_ratio * mr): l['flag'] = 'SLOW LINK (RTT %.1f ms = %.0fx median)' % (l['rtt_ms'], l['rtt_ms'] / max(mr, 1e-9))
        elif l['bw_MBps'] is not None and mb is not None and l['bw_MBps'] < 0.25 * mb: l['flag'] = 'LOW BANDWIDTH (%.0f MB/s)' % l['bw_MBps']
        if l['flag']: flags.append(dict(kind='link', rid=l['rid'], a=l['a'], b=l['b'], why=l['flag']))
    for s_ in st:   # a stage that mostly waits while its upstream link is flagged is blocked by the LINK, not by compute
        up_link = [l for l in links if l['rid'] == s_['rid'] and l['b'] == s_['stage'] and l['flag'].startswith('SLOW')] + [l for l in links if l['rid'] == s_['rid'] and l['a'] == s_['stage'] - 1 and l['b'] == s_['stage'] and l['flag'].startswith('SLOW')]
        if s_['wait_pct'] is not None and s_['wait_pct'] > 40 and up_link and not s_['flag']: s_['flag'] = 'waits on slow link %d-%d' % (up_link[0]['a'], up_link[0]['b'])
    return dict(stages=st, links=links, flags=flags, median_compute_s=med_c, median_rtt_ms=mr)

class HFTeleUploader:
    def __init__(self, *args, **kwargs):
        raise ValueError("This release uses local telemetry only.")
