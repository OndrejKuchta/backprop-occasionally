"""core F81 tests: run manifest, strict config keys, CX99 amp round trip, resume identity, rounds log.
 a) single-process CPU run: manifest.json written BEFORE the run result, full resolved cfg (defaults filled), config round trip == identical config_id
 b) CX99: cfg saved by a run (amp54 only) rebuilt -> amp/bf16 identical (amp_requested + identity + config_id); unknown key (typo ampp) = exit 2, strict_cfg 0 = warn
 c) resume identity: other run_id / other config on resume -> exit 79; manifest_override -> allowed and recorded; same -> ok (prior_starts)
 d) rounds log: knob change appended with step, round, old, new
 e) 2-process net run: manifest.json (lead) + manifest_r0s1.json in run_dir; restart of stage with resume_step and another run_id is refused (exit 79) before any socket"""
import sys, os, json, subprocess, time
from pathlib import Path
import tempfile

CORE = Path(__file__).resolve().parents[2]
SOL = str(CORE / 'sol')
sys.path.insert(0, SOL)
import manifest as MF, solcore as C
PY = sys.executable
tmp = tempfile.TemporaryDirectory(prefix='manifest-test-')
O = tmp.name
RES = O + '/HARD.txt'
sys.path.insert(0, str(CORE / 'tools'))
from demo_data import generate
TR, NPZ = generate(O)
os.environ['AF_BIND_ADDRESS'] = '127.0.0.1'
ok_all = True
def say(*a):
    t = ' '.join(str(x) for x in a); print(t, flush=True); open(RES, 'a').write(time.strftime('%F %T ') + t + '\n')
def chk(name, cond, extra=''):
    global ok_all; ok_all &= bool(cond); say('MANIFEST(F81)', name, extra, '->', 'PASS' if cond else 'FAIL')
cfg0 = dict(dim=32, nl=4, B=4, L=64, bx=0.2, unit=25600, device='cpu', seed=100, data54=NPZ, train=TR, lr=0.002, K=2, bc='top', bc_only=True, clip='group', proxy='tf', pdim=32,
            pdist=0.0, anc=10, abits=4, adelay=1, plr=0.001, mem54=1, rep=4, repk=1, run_id='mt_a', manifest_hf=0, exp='CORE', arm='armA')
def sol(name, cfg, **kw):
    out = '%s/%s.json' % (O, name); r = subprocess.run([PY, SOL + '/sol.py', out, json.dumps(cfg)], capture_output=True, text=True, timeout=600); return out, r
# a)
out, r = sol('a', cfg0)
mp = out + '.manifest.json'
chk('a1 single run rc %d, manifest written %s' % (r.returncode, os.path.exists(mp)), r.returncode == 0 and os.path.exists(mp))
m = json.load(open(mp)); res = json.load(open(out))
chk('a2 manifest written before the result (mtime)', os.path.getmtime(mp) <= os.path.getmtime(out))
chk('a3 identity fields: run_id/exp/arm/git/code_sha/hardware/start_time', m['run_id'] == 'mt_a' and m['exp'] == 'CORE' and m['arm'] == 'armA' and m['git']['code_sha256'] and m['hardware']['host'] and m['start_time'] and 'dirty' in m['git'], str(m['git']['commit'])[:12])
chk('a4 resolved config has defaults filled (amp, seed, K, bits, lrs, schedules)', all(k in m['config'] for k in ('amp', 'seed', 'K', 'abits', 'lr', 'plr', 'lrfloor', 'wu', 'steer', 'cuts', 'rep')) and m['config']['amp'] is False)
chk('a5 knob_schedule present', 'knob_schedule' in m)
c2 = json.loads(json.dumps(m['config']))
MF.check_keys(c2, C.DEF, 'roundtrip')
chk('a6 round trip: saved config reloaded -> same config_id and same identity', MF.config_id(c2) == m['config_id'] and MF.identity(c2) == MF.identity(m['config']))
# b)
cfg_amp = dict(cfg0, amp=True, run_id='mt_b')
out_b, r = sol('b', cfg_amp); resb = json.load(open(out_b)); mb = json.load(open(out_b + '.manifest.json'))
saved = resb['cfg']
chk('b1 amp run: manifest config.amp True; result cfg carries amp54 (not amp): %s' % sorted(k for k in saved if k.startswith('amp')), mb['config']['amp'] is True and 'amp54' in saved and 'amp' not in saved)
chk('b2 CX99: cfg rebuilt from the saved result keeps bf16 (amp_requested) and the same config_id as the original', MF.amp_requested(saved) and MF.config_id(C.resolve_local_config(saved)) == mb['config_id'] == MF.config_id(C.resolve_local_config(cfg_amp)))
chk('b3 amp and no-amp configs are different identities', MF.config_id(dict(C.DEF, **cfg_amp)) != MF.config_id(dict(C.DEF, **cfg0)))
out_c, r = sol('c', dict(cfg0, ampp=True, run_id='mt_c'))
chk('b4 typo key ampp is an ERROR (rc %d) with a hint, no run' % r.returncode, r.returncode == 2 and 'did you mean' in r.stderr and not os.path.exists(out_c), r.stderr.strip().split('\n')[-1][:140])
out_w, r = sol('w', dict(cfg0, ampp=True, run_id='mt_w', strict_cfg=0))
chk('b5 strict_cfg=0: only a WARNING (rc %d)' % r.returncode, r.returncode == 0 and 'WARNING' in r.stderr)
out_s, r = sol('s', dict(saved, run_id='mt_s'))
chk('b6 the saved result cfg (amp54, resolved keys) is accepted back (rc %d)' % r.returncode, r.returncode == 0)
# c) resume identity (direct calls, subprocess for SystemExit codes)
def start_rc(cfgx, resolved_extra, d):
    code = ("import sys,json; sys.path.insert(0,%r); import manifest as M, solcore as C\ncfg=json.loads(sys.argv[1]); M.start(cfg, dict(C.DEF, **cfg), 'single', 0, sys.argv[2]); print('STARTED')" % SOL)
    r = subprocess.run([PY, '-c', code, json.dumps(cfgx), d + '/o'], capture_output=True, text=True); return r.returncode, r.stderr
D = O + '/res'; os.makedirs(D)
base = dict(cfg0, run_id='mt_r', run_dir=D)
rc, _ = start_rc(base, {}, D); chk('c0 fresh start writes manifest.json in run_dir', rc == 0 and os.path.exists(D + '/manifest.json'))
rc, _ = start_rc(dict(base, resume='/nonexistent.pt'), {}, D); chk('c1 resume with the same run id + config accepted', rc == 0)
resumed = json.load(open(D + '/manifest.json'))
previous = resumed['prior_starts'][-1]
chk('c1b resume preserves prior core and configuration identity',
    previous['git']['core_id'] == MF.core_id() and previous['config_id'] == resumed['config_id'])
rc, e = start_rc(dict(base, resume='/nonexistent.pt', run_id='other_run'), {}, D); chk('c2 resume with ANOTHER run id refused (rc %d)' % rc, rc == 79 and 'MISMATCH' in e)
rc, e = start_rc(dict(base, resume='/nonexistent.pt', lr=0.003), {}, D); chk('c3 resume with ANOTHER config (lr) refused (rc %d), differing key named' % rc, rc == 79 and 'lr' in e)
rc, e = start_rc(dict(base, resume='/nonexistent.pt', lr=0.003, manifest_override=1), {}, D)
mm = json.load(open(D + '/manifest.json')); chk('c4 manifest_override allows it and records it', rc == 0 and 'override' in mm and len(mm.get('prior_starts', [])) >= 2)
rc, _ = start_rc(dict(base, run_id='fresh2', lr=0.5), {}, D); chk('c5 a FRESH start (no resume) is never refused', rc == 0)
rc, _ = start_rc(dict(base, manifest=0), {}, D + '/none'); chk('c6 opt-out manifest=0 writes nothing', rc == 0 and not os.path.exists(D + '/none/manifest.json'))
# d) rounds log
code = ("import sys,json; sys.path.insert(0,%r); import manifest as M, solcore as C\ncfg=dict(run_id='mt_d', run_dir=%r, diloco=dict(H=50)); M.start(cfg, dict(C.DEF, **cfg), 'single', 0, %r)\n"
        "M.round_change(1200, 2, dict(anc=10, plr_mult=1.0), dict(anc=20, plr_mult=1.0)); M.round_change(1300, 3, dict(a=1), dict(a=1, b=2))" % (SOL, O + '/rnd', O + '/rnd/o'))
r = subprocess.run([PY, '-c', code], capture_output=True, text=True)
rows = [json.loads(l) for l in open(O + '/rnd/manifest_rounds.jsonl')] if os.path.exists(O + '/rnd/manifest_rounds.jsonl') else []
chk('d1 knob change appended (step, round, old, new): %s' % rows, len(rows) == 2 and rows[0] == dict(step=1200, round=24, version=2, knob='anc', old=10, new=20) and rows[1]['knob'] == 'b' and rows[1]['old'] is None, r.stderr[-100:])
# e) net run
NB = dict(dim=64, nl=12, B=4, L=128, bx=0.1, unit=61440, device='cpu', seed=100, data54=NPZ, train=TR, lr=0.001, bc='top', bc_only=True, clip='group', proxy='tf', pdim=64, pdist=0.0,
          anc=10, abits=4, adelay=1, plr=0.001, mem54=1, rep=16, repk=1, rfd=2, rfde=0.001, rrr=3, rrsel='rr', rslot='rand', evalfr=[], log_every=20, ping_s=0.5)
RD = O + '/netrun'
def runnet(tag, PB, extra, procs=(0, 1)):
    pr = []
    for p in procs:
        cfg = dict(NB, hosts=[['127.0.0.1', PB], ['127.0.0.1', PB + 1]], lport=PB + p, run_dir=RD, run_id='net_mt', manifest_hf=0, exp='CORE', arm='netarm', **extra)
        pr.append(subprocess.Popen([PY, SOL + '/solnet.py', str(p), '%s/%s' % (O, tag), json.dumps(cfg)], stdout=open('%s/%s_p%d.log' % (O, tag, p), 'w'), stderr=subprocess.STDOUT))
    t0 = time.time()
    while any(x.poll() is None for x in pr) and time.time() - t0 < 60:
        if tag == 'net2' and json.load(open(RD + '/manifest.json')).get('prior_starts'):
            break  # the missing peer cannot arrive in this identity-only test
        time.sleep(0.3)
    for x in pr:
        if x.poll() is None: x.kill()
        x.wait()
    return [x.returncode for x in pr]
rc = runnet('net1', 36300, {})
chk('e1 2-process net run rc %s; manifest.json (lead) + manifest_r0s1.json in run_dir' % rc, rc == [0, 0] and os.path.exists(RD + '/manifest.json') and os.path.exists(RD + '/manifest_r0s1.json'))
mn = json.load(open(RD + '/manifest.json')); m1 = json.load(open(RD + '/manifest_r0s1.json'))
chk('e2 both stages: same run_id and config_id (hosts/lport/rid are not identity), K = 2 default, layout fields', mn['run_id'] == m1['run_id'] == 'net_mt' and mn['config_id'] == m1['config_id'] and mn['config']['K'] == 2 and mn['exp'] == 'CORE')
rc = runnet('net2', 36310, dict(resume_step=5), procs=(0,))
chk('e3 restart with resume_step and SAME identity passes the manifest check before peer connection', rc != [79] and bool(json.load(open(RD + '/manifest.json')).get('prior_starts')))
code = ''
cfgx = dict(NB, hosts=[['127.0.0.1', 36320], ['127.0.0.1', 36321]], lport=36320, run_dir=RD, run_id='WRONG_ID', manifest_hf=0, exp='CORE', arm='netarm', resume_step=5)
r = subprocess.run([PY, SOL + '/solnet.py', '0', O + '/net3', json.dumps(cfgx)], capture_output=True, text=True, timeout=120)
chk('e4 restart with resume_step and ANOTHER run id refused (rc %d)' % r.returncode, r.returncode == 79 and 'MISMATCH' in r.stderr)
say('MANIFEST(F81) ALL', 'PASS' if ok_all else 'FAIL'); sys.exit(0 if ok_all else 1)
