"""
Phoenix core pipeline — models, swap, temporal, jobs, cleanup.
UI lives in app.py. Constants live in config.py.
"""
import os
for _k, _v in {
    "GRADIO_ANALYTICS_ENABLED": "False",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "DISABLE_TELEMETRY": "1",
    "DO_NOT_TRACK": "1",
    "GRADIO_TEMP_DIR": "/tmp/gradio",
}.items():
    os.environ.setdefault(_k, _v)
os.environ["GRADIO_TEMP_DIR"] = "/tmp/gradio"
try:
    os.makedirs("/tmp/gradio", exist_ok=True)
    os.makedirs("/tmp/phoenix_uploads", exist_ok=True)
except Exception:
    pass

import gradio as gr
import cv2, numpy as np, subprocess, threading, uuid, time, shutil, bisect, logging, queue, tempfile, re
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

# PHASE 1: Optional boundary validation (safe fallback if unavailable)
try:
    from swap_engine import validate_detection_confidence, TrackingState, FaceTrackState
    HAS_PHASE1 = True
except ImportError:
    HAS_PHASE1 = False
    def validate_detection_confidence(bbox, frame_shape, landmarks=None):
        return 1.0

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Fix Gradio client schema crash on HF
try:
    import gradio_client.utils as _gc_utils
    _orig_get_type = _gc_utils.get_type
    def _safe_get_type(schema):
        if not isinstance(schema, dict):
            return "Any"
        return _orig_get_type(schema)
    _gc_utils.get_type = _safe_get_type
    if hasattr(_gc_utils, "_json_schema_to_python_type"):
        _orig_js = _gc_utils._json_schema_to_python_type
        def _safe_js(schema, defs=None):
            if not isinstance(schema, dict):
                return "Any"
            try:
                return _orig_js(schema, defs)
            except TypeError:
                return "Any"
        _gc_utils._json_schema_to_python_type = _safe_js
        def _safe_js_public(schema):
            defs = schema.get("$defs") if isinstance(schema, dict) else None
            return _safe_js(schema, defs)
        _gc_utils.json_schema_to_python_type = _safe_js_public
except Exception as _patch_err:
    logging.warning("gradio schema patch skipped: %s", _patch_err)

def _cpu_allowance():
    """CPUs this process may really use.

    os.cpu_count() reports the HOST's cores, not what the container is allowed:
    a Hugging Face cpu-basic Space is limited to 2 vCPUs of CPU *time* (a cgroup
    quota) while seeing every core of the machine it runs on. Anything sized
    from cpu_count() - thread pools above all - then runs several times more
    threads than can ever execute at once, and a CFS quota punishes that hard:
    all the threads burn the quota in the first milliseconds of each 100 ms
    period and the whole container is frozen for the rest of it.
    """
    n = max(1, os.cpu_count() or 1)
    try:
        n = min(n, len(os.sched_getaffinity(0)))
    except Exception:
        pass
    quotas = []

    def _v2(path):
        parts = open(path).read().split()
        if len(parts) == 2 and parts[0] != "max":
            quotas.append(float(parts[0]) / float(parts[1]))

    def _v1(qpath, ppath):
        q = int(open(qpath).read())
        p = int(open(ppath).read())
        if q > 0 and p > 0:
            quotas.append(q / float(p))

    # The container's own cgroup is normally the root of what it can see, but
    # not always: read where this process actually sits and every ancestor of
    # it (a quota on a parent applies too), as well as the root.
    own = {}
    try:
        for line in open("/proc/self/cgroup").read().splitlines():
            _h, _ctrl, _path = (line.split(":", 2) + ["", ""])[:3]
            own["v2" if _h == "0" and _ctrl == "" else ("v1" if "cpu" in _ctrl.split(",") else "")] = _path
    except Exception:
        pass

    def _chain(path):
        segs = [x for x in (path or "/").split("/") if x]
        return ["/" + "/".join(segs[:i]) if i else "" for i in range(len(segs), -1, -1)]

    for base in _chain(own.get("v2")):
        try:
            _v2("/sys/fs/cgroup%s/cpu.max" % base)
        except Exception:
            pass
    for base in _chain(own.get("v1")):
        for root in ("/sys/fs/cgroup/cpu", "/sys/fs/cgroup/cpu,cpuacct"):
            try:
                _v1("%s%s/cpu.cfs_quota_us" % (root, base), "%s%s/cpu.cfs_period_us" % (root, base))
                break
            except Exception:
                continue
    if quotas:
        quota = min(quotas)
        if quota > 0:
            n = min(n, max(1, int(-(-quota // 1))))    # ceil: 1.5 CPUs -> 2
    return max(1, n)


_cpu_n = _cpu_allowance()
# CPU-only policy: one small native thread budget shared by ORT/OpenCV/BLAS.
# Cap the default at 4 so an 8-vCPU HF Pro box does not thrash when ffmpeg
# also runs. Override with PHOENIX_NATIVE_THREADS=1..8 for A/B tests.
try:
    _default_native = max(1, min(4, _cpu_n))
    _native_threads = max(1, min(8, int(os.environ.get("PHOENIX_NATIVE_THREADS", str(_default_native)))))
except Exception:
    _native_threads = max(1, min(4, _cpu_n))
os.environ.setdefault("OMP_NUM_THREADS", str(_native_threads))
os.environ.setdefault("ORT_NUM_THREADS", str(_native_threads))
os.environ.setdefault("MKL_NUM_THREADS", str(_native_threads))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(_native_threads))
try:
    cv2.setNumThreads(_native_threads)
    cv2.setUseOptimized(True)
except Exception:
    pass

_tmp_registry, _reg_lock = set(), threading.Lock()
def _reg(path):
    with _reg_lock: _tmp_registry.add(path)
    return path

def _cleanup():
    try:
        from config import RETAIN_SEC as _RS, ORPHAN_SEC as _OS
        RETAIN, ORPHAN = int(_RS), int(_OS)
    except Exception:
        RETAIN, ORPHAN = 10800, 86400  # 3h history files, 24h orphan tmp
    cycle = 0
    while True:
        now = time.time(); cycle += 1
        try:
            with _lock:
                known = set(jobs.keys())
                expired = []
                for j in jobs.values():
                    if j.get('done_at') and now - j['done_at'] > RETAIN and j.get('result_path'):
                        expired.append(j['result_path'])
                        j['result_path'] = None
                        if j.get('status') == 'done':
                            j['message'] = (j.get('message','') or '') + " · file auto-deleted"
            for rp in expired:
                try:
                    _server_delete_result(rp) if str(rp).startswith(str(PERSISTENT_OUTPUT_DIR)) else os.remove(rp)
                except Exception: pass
                with _reg_lock: _tmp_registry.discard(rp)
            # Remove expired authoritative server outputs even if the in-memory
            # job registry was lost during a Space restart.
            try:
                root = _persistent_output_dir()
                if root is not None:
                    for meta in root.glob("*/metadata.json"):
                        try:
                            import json
                            d = json.loads(meta.read_text(encoding="utf-8"))
                            if float(d.get("expires_at") or 0) <= now:
                                job_dir = meta.parent
                                shutil.rmtree(job_dir, ignore_errors=True)
                                logging.info("Expired server output deleted → %s", job_dir)
                        except Exception:
                            pass
            except Exception:
                pass
            with _reg_lock: _reg_snapshot = list(_tmp_registry)
            for fp in _reg_snapshot:
                try:
                    p = Path(fp)
                    if not p.exists():
                        with _reg_lock: _tmp_registry.discard(fp)
                    elif (now - p.stat().st_mtime > ORPHAN and not any(jid in p.name for jid in known)):
                        p.unlink()
                        with _reg_lock: _tmp_registry.discard(fp)
                except Exception: pass
            if cycle % 3:
                time.sleep(180)
                continue
            for pat in ["face_*","src_*","vid_*","raw_*","result_*","image_swap_*"]:
                for f in Path("/tmp").glob(pat):
                    try:
                        if any(jid in f.name for jid in known): continue
                        if now - f.stat().st_mtime > ORPHAN: f.unlink()
                    except Exception: pass
            gdir = Path(os.environ.get("GRADIO_TEMP_DIR","/tmp/gradio"))
            try:
                gdir.mkdir(parents=True, exist_ok=True)
                Path("/tmp/gradio").mkdir(parents=True, exist_ok=True)
            except Exception:
                pass
            if gdir.exists():
                for f in gdir.rglob("*"):
                    try:
                        if f.is_file() and now - f.stat().st_mtime > ORPHAN: f.unlink()
                    except Exception: pass
            # Expired per-session dirs (audit NSDOS-016)
            try:
                sroot = Path("/tmp/swamitech_sessions")
                if sroot.is_dir():
                    for d in sroot.iterdir():
                        if not d.is_dir():
                            continue
                        sj = d / "session.json"
                        exp = None
                        if sj.is_file():
                            try:
                                import json
                                with open(sj) as f:
                                    exp = float((json.load(f) or {}).get("expires_at") or 0)
                            except Exception:
                                exp = None
                        mtime = d.stat().st_mtime
                        if (exp and now > exp) or (now - mtime > ORPHAN):
                            shutil.rmtree(d, ignore_errors=True)
            except Exception:
                pass
            _purge_kept_inputs(now)
        except Exception: pass
        time.sleep(180)

jobs, _lock = {}, threading.RLock()
# Bounded video workers (audit NSDOS-003) — do not spawn unbounded threads
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
VIDEO_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="phoenix-video")
_FFMPEG_ENCODER = None  # cached "libx264" / "h264_nvenc" probe
_JOB_FUTURES = {}

# Refresh-safe job snapshots. UI state is not the source of truth for jobs.
try:
    from config import PERSISTENT_OUTPUT_DIR, PERSISTENT_JOB_STATE_DIR, SERVER_OUTPUT_TTL_SEC
except Exception:
    PERSISTENT_OUTPUT_DIR = os.environ.get("PHOENIX_PERSISTENT_OUTPUT_DIR", "/data/phoenix_outputs")
    PERSISTENT_JOB_STATE_DIR = os.environ.get("PHOENIX_PERSISTENT_JOB_STATE_DIR", "/data/phoenix_jobs")
    SERVER_OUTPUT_TTL_SEC = 10800

# Prefer the mounted persistent volume for authoritative job state. Fall back
# to /tmp only when the volume is unavailable; this is explicitly logged so a
# deployment never silently claims persistence that it does not have.
_PERSIST_ROOT = Path(os.environ.get("PHOENIX_PERSISTENT_ROOT", PERSISTENT_JOB_STATE_DIR))
try:
    _PERSIST_ROOT.mkdir(parents=True, exist_ok=True)
    _PERSIST_OK = os.access(_PERSIST_ROOT, os.W_OK)
except Exception:
    _PERSIST_OK = False
if not _PERSIST_OK:
    _PERSIST_ROOT = Path("/tmp/swamitech_jobs")
    _PERSIST_ROOT.mkdir(parents=True, exist_ok=True)
    logging.warning("Persistent job volume unavailable; job metadata will be ephemeral at %s", _PERSIST_ROOT)
else:
    logging.info("Persistent job metadata directory: %s", _PERSIST_ROOT)
JOB_STATE_ROOT = _PERSIST_ROOT
_JOB_PERSIST_LAST = {}
_JOB_PERSIST_MIN_INTERVAL = 0.75
_RESUME = []
try:
    JOB_STATE_ROOT.mkdir(parents=True, exist_ok=True)
except Exception:
    pass

# ---- v11.2.203 (SDOS-203): saved inputs encrypted at rest -------------------------------------------------------------------
# The video, the replacement faces and the painted patch frames kept for a restart are written AES-256-GCM encrypted when the
# Space secret PHOENIX_STORE_KEY is set (Space settings -> Variables and secrets -> New secret; any long random text). Each file
# gets its own key (HKDF-SHA256 from the secret and a random salt) and is sealed in 4 MiB chunks: a changed, cut or reordered
# file does not decrypt. The key is never written to disk. Without the secret the files are kept as before (plain) and the log
# says so. A restart decrypts them into /tmp (not the persistent disk) for the job and deletes that copy afterwards.
_STORE_MAGIC = b"PHXENC1\n"
_STORE_CHUNK = 4 << 20


def _store_secret():
    v = (os.environ.get("PHOENIX_STORE_KEY") or "").strip()
    return v.encode("utf-8") if len(v) >= 16 else None


def _store_aes():
    try:
        from Cryptodome.Cipher import AES as _AES      # pycryptodomex, installed with pyzipper
        return _AES
    except Exception:
        return None


def _hkdf(secret, salt, info=b"phoenix-store-v1", n=32):
    import hmac, hashlib
    prk = hmac.new(salt, secret, hashlib.sha256).digest()
    out, t, i = b"", b"", 1
    while len(out) < n:
        t = hmac.new(prk, t + info + bytes([i]), hashlib.sha256).digest(); out += t; i += 1
    return out[:n]


def _store_can_encrypt():
    return _store_secret() is not None and _store_aes() is not None


def _encrypt_file(src, dest):
    """src (plain) -> dest (sealed). Raises on any failure; dest is only complete when this returns."""
    AES = _store_aes(); secret = _store_secret()
    if AES is None or secret is None:
        raise RuntimeError("encryption unavailable")
    salt = os.urandom(16); base = os.urandom(8); key = _hkdf(secret, salt)
    tmp = str(dest) + ".part"
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        fo.write(_STORE_MAGIC + salt + base)
        i = 0
        cur = fi.read(_STORE_CHUNK)
        while True:
            nxt = fi.read(_STORE_CHUNK)
            last = 1 if not nxt else 0
            c = AES.new(key, AES.MODE_GCM, nonce=base + i.to_bytes(4, "big"))
            c.update(b"%d:%d" % (i, last))
            ct, tag = c.encrypt_and_digest(cur)
            fo.write(len(ct).to_bytes(4, "big") + ct + tag)
            if last:
                break
            cur, i = nxt, i + 1
    os.replace(tmp, dest)
    _lock_file(dest)


def _decrypt_file(src, dest):
    """sealed src -> plain dest. Raises if the file was changed, cut or the secret differs."""
    AES = _store_aes(); secret = _store_secret()
    if AES is None or secret is None:
        raise RuntimeError("the Space secret PHOENIX_STORE_KEY is not set")
    with open(src, "rb") as fi, open(dest, "wb") as fo:
        if fi.read(len(_STORE_MAGIC)) != _STORE_MAGIC:
            raise ValueError("not a sealed file")
        salt = fi.read(16); base = fi.read(8); key = _hkdf(secret, salt)
        i, done = 0, False
        while True:
            hdr = fi.read(4)
            if not hdr:
                break
            n = int.from_bytes(hdr, "big"); ct = fi.read(n); tag = fi.read(16)
            if len(ct) != n or len(tag) != 16:
                raise ValueError("sealed file is cut")
            nxt = fi.peek(1)[:1] if hasattr(fi, "peek") else b""
            last = 0 if nxt else 1
            c = AES.new(key, AES.MODE_GCM, nonce=base + i.to_bytes(4, "big"))
            c.update(b"%d:%d" % (i, last))
            fo.write(c.decrypt_and_verify(ct, tag))
            i += 1
            if last:
                done = True
                break
        if not done:
            raise ValueError("sealed file is cut")


def _resume_tmp(jid):
    d = Path(tempfile.gettempdir()) / "phoenix_resume" / str(jid)
    d.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(d, 0o700)
    except Exception:
        pass
    return d


def _input_keep(jid):
    d = JOB_STATE_ROOT / "inputs" / jid
    d.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(d.parent, 0o700)
        os.chmod(d, 0o700)
    except Exception:
        pass
    return d


def _lock_file(path):
    try:
        os.chmod(path, 0o600)
    except Exception:
        pass


def _jsonable(v):
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return str(v)


def _keep_job_inputs(jid, src_paths, vp, cfg):
    """Copy the uploaded video, faces and painted patch frames onto the Space disk before work starts, for a restart.
    v11.2.203: sealed (AES-256-GCM) when the Space secret PHOENIX_STORE_KEY is set; the result-ZIP password is never saved."""
    import json
    try:
        d = _input_keep(jid)
        enc = _store_can_encrypt()
        sfx = ".enc" if enc else ""
        def _put(src, name):
            dest = d / (name + sfx)
            if enc:
                _encrypt_file(src, dest)
            else:
                shutil.copy2(src, dest)
                _lock_file(dest)
            return dest.name
        kept = {}
        for idx, p in src_paths.items():
            kept[str(int(idx))] = _put(p, f"face{int(idx)}.jpg")
        vname = _put(vp, "video.mp4")
        saved = _jsonable(cfg)
        had_pw = bool((saved.get("password") or "").strip()) if isinstance(saved, dict) else False
        if isinstance(saved, dict):
            saved.pop("password", None)                      # v11.2.203: never at rest
            pk = []
            for k, it in enumerate(saved.get("patches") or []):
                if not isinstance(it, dict):
                    continue
                it = dict(it)
                for key_, nm in (("image", f"patch{k}_frame.jpg"), ("mask", f"patch{k}_mask.png")):
                    if it.get(key_) and os.path.isfile(str(it[key_])):
                        it[key_] = _put(str(it[key_]), nm)
                pk.append(it)
            if pk:
                saved["patches"] = pk
        meta = d / "resume.json"
        meta.write_text(json.dumps({
            "src": kept, "video": vname, "cfg": saved, "enc": bool(enc), "had_password": had_pw,
            "expires_at": time.time() + 86400,
        }, separators=(",", ":")), encoding="utf-8")
        _lock_file(meta)
        logging.info("Kept job %s inputs on disk (%d faces), %s, deleted after 24 hours", jid, len(kept),
                     "ENCRYPTED (AES-256-GCM)" if enc else
                     "NOT encrypted - add the Space secret PHOENIX_STORE_KEY to encrypt them")
        return True
    except Exception as e:
        logging.warning("Could not keep job %s inputs: %s", jid, e)
        try:
            _drop_job_inputs(jid)
        except Exception:
            pass
        return False


def _resume_spec(jid):
    import json
    d = JOB_STATE_ROOT / "inputs" / jid
    meta = d / "resume.json"
    if not meta.is_file():
        return None
    try:
        raw = json.loads(meta.read_text(encoding="utf-8"))
        if time.time() > float(raw.get("expires_at") or 0):
            return None
        enc = bool(raw.get("enc"))
        vsrc = d / str(raw.get("video") or "video.mp4")
        if not vsrc.is_file() or vsrc.stat().st_size < 1000:
            return None
        out_dir = _resume_tmp(jid) if enc else None
        def _get(name):
            fp = d / str(name)
            if not fp.is_file():
                raise FileNotFoundError(str(name))
            if not enc:
                return str(fp)
            dest = out_dir / str(name)[:-4]                      # (drop ".enc")
            _decrypt_file(fp, dest)
            return str(dest)
        src = {int(k): _get(name) for k, name in (raw.get("src") or {}).items()}
        if not src:
            return None
        video = _get(vsrc.name)
        cfg = dict(raw.get("cfg") or {})
        pts = []
        for it in cfg.get("patches") or []:
            if isinstance(it, dict):
                it = dict(it)
                for key_ in ("image", "mask"):
                    if it.get(key_) and "/" not in str(it[key_]):
                        it[key_] = _get(it[key_])
                pts.append(it)
        if pts:
            cfg["patches"] = pts
        if raw.get("had_password"):
            logging.info("RESUMED job %s: its result-ZIP password is not kept on disk, so this run makes no encrypted ZIP", jid)
        return src, video, cfg
    except Exception as e:
        logging.warning("RESUME of job %s not possible: %s", jid, e)
        return None


def _drop_job_inputs(jid):
    shutil.rmtree(JOB_STATE_ROOT / "inputs" / jid, ignore_errors=True)


def _purge_kept_inputs(now):
    """Delete saved videos and faces once they are 24 hours old, or already finished.
    A job that is still rendering is left alone until it finishes."""
    import json
    root = JOB_STATE_ROOT / "inputs"
    if root.is_dir():
        for d in list(root.iterdir()):
            if not d.is_dir():
                continue
            jid = d.name
            exp = 0.0
            try:
                meta = d / "resume.json"
                if meta.is_file():
                    exp = float(json.loads(meta.read_text(encoding="utf-8")).get("expires_at") or 0)
            except Exception:
                exp = 0.0
            if exp <= 0:
                exp = d.stat().st_mtime + 86400
            with _lock:
                st = (jobs.get(jid) or {}).get("status")
            if st == "processing":
                continue
            if now >= exp or st in ("done", "error", "cancelled"):
                shutil.rmtree(d, ignore_errors=True)
                logging.info("Deleted saved upload for job %s", jid)
    for paint in (Path("/data/phoenix_patches"), Path(tempfile.gettempdir()) / "phoenix_patches"):
      if paint.is_dir():
        for d in list(paint.iterdir()):
            try:
                if d.is_dir() and now - d.stat().st_mtime > 86400:
                    shutil.rmtree(d, ignore_errors=True)
            except Exception:
                pass


def _job_state_path(jid):
    return JOB_STATE_ROOT / f"{jid}.json"

def _persist_job(jid, force=False):
    """Write a small atomic job snapshot without turning progress I/O into a
    per-frame bottleneck. Terminal state is always persisted immediately."""
    try:
        import json
        now = time.monotonic()
        with _lock:
            j = jobs.get(jid)
            if not j:
                return
            terminal = j.get("status") in ("done", "error", "cancelled")
            if not force and not terminal and now - _JOB_PERSIST_LAST.get(jid, 0.0) < _JOB_PERSIST_MIN_INTERVAL:
                return
            data = {k:v for k,v in j.items() if isinstance(v,(str,int,float,bool)) or v is None}
            _JOB_PERSIST_LAST[jid] = now
        tmp = _job_state_path(jid).with_suffix(".tmp")
        tmp.write_text(json.dumps(data, separators=(",",":")), encoding="utf-8")
        os.replace(tmp, _job_state_path(jid))
    except Exception as e:
        logging.debug("job snapshot failed for %s: %s", jid, e)

def _remove_job_snapshot(jid):
    try:
        _job_state_path(jid).unlink(missing_ok=True)
    except Exception:
        pass

def _restore_job_snapshots():
    """After a restart, a job that was still running is started again from the
    video and faces saved for it. A finished result is served as before."""
    import json
    try:
        for fp in JOB_STATE_ROOT.glob("*.json"):
            try:
                data=json.loads(fp.read_text(encoding="utf-8"))
                jid=fp.stem
                if not isinstance(data,dict): continue
                old=data.get("status")
                if old not in ("done","error","cancelled"):
                    age = time.time() - float(data.get("created_at") or 0)
                    spec = _resume_spec(jid)
                    if spec and age < 86400:
                        data.update(status="processing", progress=0, message="Saved video found. Continuing this same job.",
                                    eta_seconds=None, done_at=None)
                        _RESUME.append(jid)
                        logging.info("RESUMED job %s from the saved video and faces", jid)
                    else:
                        data.update(status="error", progress=int(data.get("progress") or 0),
                                     message="Processing interrupted by Space restart; please resubmit.",
                                     done_at=time.time(), eta_seconds=None)
                elif old == "done" and (not data.get("result_path") or not os.path.exists(data.get("result_path"))):
                    data.update(status="error", message="Completed result is no longer available after Space restart.", done_at=time.time())
                with _lock: jobs[jid]=data
            except Exception as e:
                logging.debug("job restore failed for %s: %s", fp, e)
    except Exception as e:
        logging.debug("job restore scan failed: %s", e)
_restore_job_snapshots()
threading.Thread(target=_cleanup, daemon=True).start()


def _running_inputs():
    """v11.2.223: (the running jobs' ids, the files they read) - for space_health's sampler and disk guard."""
    with _lock:
        ids = [j for j, d in jobs.items() if d.get("status") in ("processing", "queued")]
        ins = set()
        for d in jobs.values():
            if d.get("status") in ("processing", "queued"):
                for x in d.get("_inputs") or []:
                    ins.add(str(x))
    return ids, ins


try:
    import pyzipper
    _PYZIP_OK = True
except Exception:
    _PYZIP_OK = False

def _encrypt_zip(src_path, password, out_path):
    if not password:
        raise ValueError("no password supplied")
    # Prefer pyzipper — avoids password on process cmdline (audit NSDOS-013)
    if not _PYZIP_OK:
        raise RuntimeError("pyzipper is required for encrypted ZIP (install pyzipper)")
    with pyzipper.AESZipFile(out_path, 'w', compression=pyzipper.ZIP_DEFLATED, encryption=pyzipper.WZ_AES) as z:
        z.setpassword(password.encode('utf-8'))
        z.setencryption(pyzipper.WZ_AES, nbits=256)
        z.write(src_path, os.path.basename(src_path))
    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        raise RuntimeError("encrypted archive was not created")
    return out_path


def _autosave_cfg():
    try:
        from config import (
            AUTO_SAVE_ENABLED,
            AUTO_SAVE_DIR,
            AUTO_SAVE_RETAIN_SEC,
            HF_OUTPUT_REPO,
            HF_UPLOAD_ENABLED,
            RETAIN_SEC,
            ORPHAN_SEC,
        )
        return {
            "enabled": bool(AUTO_SAVE_ENABLED),
            "dir": AUTO_SAVE_DIR or "/tmp/.swamitech_autosave",
            "retain": int(AUTO_SAVE_RETAIN_SEC),
            "hf_repo": HF_OUTPUT_REPO or "",
            "hf_upload": bool(HF_UPLOAD_ENABLED),
            "retain_hist": int(RETAIN_SEC),
            "orphan": int(ORPHAN_SEC),
        }
    except Exception:
        return {
            "enabled": True,
            "dir": "/tmp/.swamitech_autosave",
            "retain": 86400 * 3,
            "hf_repo": os.environ.get("SWAMITECH_HF_OUTPUT_REPO", "").strip(),
            "hf_upload": bool(os.environ.get("HF_TOKEN")) and bool(
                os.environ.get("SWAMITECH_HF_OUTPUT_REPO", "").strip()
            ),
            "retain_hist": 21600,
            "orphan": 86400,
        }



def _persistent_output_dir():
    """Return/create the authoritative server output directory."""
    root = Path(os.environ.get("PHOENIX_PERSISTENT_OUTPUT_DIR", PERSISTENT_OUTPUT_DIR))
    try:
        root.mkdir(parents=True, exist_ok=True)
        if not os.access(root, os.W_OK):
            raise PermissionError(f"not writable: {root}")
        return root
    except Exception as e:
        logging.warning("Persistent output volume unavailable: %s", e)
        return None

# v11.2.223: started here, once _persistent_output_dir exists
try:
    import space_health as _SH_
    _out_root = _persistent_output_dir()
    _SH_.start(_running_inputs, [os.environ.get("GRADIO_TEMP_DIR", "/tmp/gradio")], [str(_out_root)] if _out_root else [])
    logging.info("space health: memory / disk watched; disk guard under %.0f GB free (SDOS-223)", _SH_.LOW_DISK_GB)
except Exception as _e:
    logging.warning("space health not started: %s", _e)


def _server_save_result(jid, result_path):
    """Atomically copy the completed result to authoritative server storage.

    This happens BEFORE the job is marked done. The Android client is therefore
    never the owner of the only completed copy. The server copy expires three
    hours after completion and is removed by the cleanup thread.
    """
    root = _persistent_output_dir()
    if root is None or not result_path or not os.path.isfile(result_path):
        raise RuntimeError("Persistent server storage is not available")
    job_dir = root / jid
    job_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(result_path).suffix.lower() or ".mp4"
    # Split parts asked for a sequential name (Phoenix_<group>-1.mp4). The
    # browser and the phone both download this path, so the name has to be
    # the file's own name. Anything else stays final.mp4.
    named = ""
    with _lock:
        named = str((jobs.get(jid) or {}).get("save_name") or "")
    named = os.path.basename(named).strip()
    if not re.fullmatch(r"Phoenix_[A-Z0-9]{8}(?:-\d{1,2})?\.mp4", named):
        named = f"final{suffix}"
    dest = job_dir / named
    tmp = job_dir / f"{named}.part"
    shutil.copy2(result_path, tmp)
    if not tmp.is_file() or tmp.stat().st_size < 1000:
        try: tmp.unlink()
        except Exception: pass
        raise RuntimeError("Server-side result copy is invalid or empty")
    os.replace(tmp, dest)
    meta = job_dir / "metadata.json"
    now = time.time()
    try:
        import json
        meta.write_text(json.dumps({
            "job_id": jid,
            "completed_at": now,
            "expires_at": now + int(SERVER_OUTPUT_TTL_SEC),
            "result": dest.name,
            "size_bytes": dest.stat().st_size,
        }, separators=(",", ":")), encoding="utf-8")
    except Exception as e:
        logging.warning("Server result metadata write failed for %s: %s", jid, e)
    logging.info("Authoritative server save → %s · expires in %ds", dest, int(SERVER_OUTPUT_TTL_SEC))
    return str(dest), now + int(SERVER_OUTPUT_TTL_SEC)

def _server_delete_result(result_path):
    if not result_path:
        return
    try:
        p = Path(result_path)
        if p.exists(): p.unlink()
        if p.parent.name and p.parent.name not in ("/", "phoenix_outputs"):
            # Only remove an empty per-job directory under the configured root.
            root = Path(os.environ.get("PHOENIX_PERSISTENT_OUTPUT_DIR", PERSISTENT_OUTPUT_DIR)).resolve()
            try:
                if p.parent.parent.resolve() == root and not any(p.parent.iterdir()):
                    p.parent.rmdir()
            except Exception:
                pass
    except Exception as e:
        logging.debug("server result delete failed: %s", e)

def _auto_save_result(jid, result_path, password=""):
    cfg = _autosave_cfg()
    notes = []
    dest = None
    pw = (password or "").strip()
    if not cfg["enabled"] or not result_path or not os.path.isfile(result_path):
        return ""
    if not pw:
        return " · 💾 autosave skipped (set Password for encrypted ZIP)"

    try:
        out_dir = cfg["dir"]
        os.makedirs(out_dir, mode=0o700, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        dest = os.path.join(out_dir, f"{stamp}_{jid[:8]}.zip")
        _encrypt_zip(result_path, pw, dest)
        notes.append("💾 encrypted autosave")
        logging.info("Encrypted auto-save → %s", dest)
    except Exception as e:
        logging.warning("Encrypted auto-save failed: %s", e)
        notes.append("autosave failed")
        dest = None

    if dest and cfg["hf_upload"] and cfg["hf_repo"]:
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=os.environ.get("HF_TOKEN"))
            path_in_repo = f"outputs/{time.strftime('%Y/%m')}/{os.path.basename(dest)}"
            api.upload_file(
                path_or_fileobj=dest,
                path_in_repo=path_in_repo,
                repo_id=cfg["hf_repo"],
                repo_type="dataset",
            )
            notes.append(f"☁ hub:{cfg['hf_repo']}")
            logging.info("Uploaded encrypted zip to %s/%s", cfg["hf_repo"], path_in_repo)
        except Exception as e:
            logging.warning("HF auto-upload failed: %s", e)
            notes.append("hub upload failed")

    return (" · " + " · ".join(notes)) if notes else ""


_fa = _sw = None
_ov_active = False
_loaded_device = [None]  # "gpu" | "cpu"
_device_pref = ["cpu"]   # safe default
_gpu_try_cached = [None]

try:
    import spaces as _spaces
    HAS_SPACES = True
except Exception:
    _spaces = None
    HAS_SPACES = False


def _is_zerogpu_space():
    for key in (
        "SPACES_ZERO_GPU", "SPACE_ZERO_GPU", "ZERO_GPU",
        "HF_SPACES_ZERO_GPU", "SPACES_GPU", "SPACE_GPU",
    ):
        val = (os.environ.get(key) or "").strip().lower()
        if val in ("1", "true", "yes", "on"):
            return True
    hw = (
        os.environ.get("SPACE_HARDWARE")
        or os.environ.get("SPACES_HARDWARE")
        or os.environ.get("HARDWARE")
        or os.environ.get("SPACE_HARDWARE_TARGET")
        or ""
    ).strip().lower()
    if any(x in hw for x in ("zerogpu", "zero-gpu", "zero_gpu", "zero gpu")):
        return True
    if any(x in hw for x in ("a10g", "a100", "t4", "l4", "zero")):
        if "cpu" not in hw:
            return True
    return False


if HAS_SPACES:
    @_spaces.GPU(duration=60)
    def _spaces_gpu_ping():
        return True
else:
    def _spaces_gpu_ping():
        return False


def _cuda_available():
    try:
        import torch
        if torch.cuda.is_available():
            return True
    except Exception:
        pass
    return False


def _gpu_worth_trying(prefer_gpu=True):
    if not prefer_gpu:
        return False
    if _gpu_try_cached[0] is False:
        return False
    if _cuda_available():
        return True
    if HAS_SPACES and _is_zerogpu_space():
        return True
    return False


def _device_status_text():
    pref = _device_pref[0]
    cuda = _cuda_available()
    zg = _is_zerogpu_space()
    active = _loaded_device[0] or "—"
    if pref == "cpu":
        mode = "CPU only (selected)"
    elif cuda:
        mode = "GPU active (CUDA attached)"
    elif zg and pref == "gpu":
        mode = "ZeroGPU Space — GPU attaches when job runs"
    elif pref == "gpu":
        mode = "CPU (no GPU on this Space — select CPU only)"
    else:
        mode = "CPU"
    extra = f" · models={active.upper()}" if _fa is not None else " · models not loaded yet"
    hw = " · ZeroGPU hw" if zg else " · CPU Space"
    return f"🖥 Device: {mode}{extra}{hw}"


def _get_providers(prefer_gpu=False):
    try:
        import onnxruntime as ort
        available = ort.get_available_providers()
    except Exception:
        return ["CPUExecutionProvider"]

    if prefer_gpu and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    if "OpenVINOExecutionProvider" in available:
        return [
            (
                "OpenVINOExecutionProvider",
                {
                    "device_type": "CPU_FP32",
                    "num_of_threads": int(_native_threads),
                    "performance_hint": "LATENCY",
                },
            ),
            "CPUExecutionProvider",
        ]
    if "CPUExecutionProvider" in available:
        return ["CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


from collections import OrderedDict
import hashlib

_SRC_CACHE_MAX = 128
_MASK_CACHE_MAX = 512

class _LRUCache:
    def __init__(self, maxsize=128):
        self.maxsize = maxsize
        self._d = OrderedDict()
        self._lock = threading.Lock()
    def get(self, key, default=None):
        with self._lock:
            if key in self._d:
                self._d.move_to_end(key)
                return self._d[key]
            return default
    def set(self, key, value):
        with self._lock:
            if key in self._d:
                self._d.move_to_end(key)
            self._d[key] = value
            while len(self._d) > self.maxsize:
                self._d.popitem(last=False)
    def __len__(self):
        return len(self._d)
    def clear(self):
        with self._lock:
            self._d.clear()

_src_face_cache = _LRUCache(_SRC_CACHE_MAX)
_mask_cache = _LRUCache(_MASK_CACHE_MAX)

# ---------------------------------------------------------------------------
# v11 "Aequus" aligned-space engine
# ---------------------------------------------------------------------------
import swap_engine as _E

try:
    from config import ENGINE_TUNABLES as _CFG_ENGINE
    _E.configure(**dict(_CFG_ENGINE or {}))
    logging.info("swap_engine %s configured from config.py", _E.ENGINE_VERSION)
except Exception as _e:
    logging.debug("engine tunables not overridden: %s", _e)

_COMPOSITOR = None


def _compositor():
    """Lazy AlignedCompositor bound to the currently loaded swapper."""
    global _COMPOSITOR
    if _COMPOSITOR is None or getattr(_COMPOSITOR, "swapper", None) is not _sw:
        _COMPOSITOR = _E.AlignedCompositor(_sw) if _sw is not None else None
    return _COMPOSITOR


def _img_sha(im):
    try:
        small = cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA)
        return hashlib.sha256(small.tobytes()).hexdigest()
    except Exception:
        return None

def _cached_source_face(im):
    k = _img_sha(im)
    if k is not None:
        hit = _src_face_cache.get(k)
        if hit is not None:
            return hit
    fs = _fa_get_all(im)
    f = max(fs, key=_area) if fs else None
    if k is not None and f is not None:
        _src_face_cache.set(k, f)
    return f

RES = {
    "540p (Fastest)": (960, 540),
    "640p (Fast)": (1136, 640),
    "680p": (1208, 680),
    "720p (HD)": (1280, 720),
    "900p (HD+)": (1600, 900),
    "1080p (Full HD)": (1920, 1080),
}

DET_MAX_W = 720
# Use the detector at its normal 640x640 preparation size. The video frame is
# still downscaled for speed, with an adaptive high-resolution probe for small
# or profile faces. This is materially safer than a permanently tiny 256 detector.
DET_SIZE = (480, 480)          # v11.2.242 (SDOS-242): see config.py - measured faster AND more confident
try:
    from config import DET_THRESH as _CFG_DET_THRESH
    DET_THRESH = float(_CFG_DET_THRESH)
except Exception:
    DET_THRESH = 0.32

def _make_det_frame(frm, max_w=DET_MAX_W):
    h, w = frm.shape[:2]
    if w <= max_w:
        return frm, 1.0, 1.0
    scale = max_w / float(w)
    nw, nh = max_w, max(2, int(round(h * scale)))
    det = cv2.resize(frm, (nw, nh), interpolation=cv2.INTER_AREA)
    return det, w / float(nw), h / float(nh)

def _scale_faces(faces, sx, sy):
    if sx == 1.0 and sy == 1.0:
        return faces
    for f in faces:
        f.bbox = f.bbox.astype(np.float32) * np.array([sx, sy, sx, sy], dtype=np.float32)
        if getattr(f, 'kps', None) is not None:
            f.kps = f.kps.astype(np.float32) * np.array([sx, sy], dtype=np.float32)
        lmk = getattr(f, 'landmark_2d_106', None)
        if lmk is not None and len(lmk):
            f.landmark_2d_106 = lmk.astype(np.float32) * np.array([sx, sy], dtype=np.float32)
    return faces


# Lazy recognition (SDOS-072 D1). Profiled on buffalo_l / 2 threads / a 720p
# frame holding 6 detectable faces:
#
#     detection (SCRFD-10GF @640) ..........  77.4 ms   ONCE per pass
#     landmark_2d_106 .......................   5.4 ms   PER FACE
#     genderage .............................   0.6 ms   PER FACE
#     recognition (w600k_r50) ...............  84.6 ms   PER FACE   <-- 93%
#
# FaceAnalysis.get() runs all three auxiliary models on every detection, so a
# frame with 6 boxes costs ~1083 ms of which ~508 ms is recognition on faces
# that this pipeline then throws away: _detect_want runs a SECOND blacked-out
# pass whenever it is short of `want`, the hi-res probe is a third, each zoom
# crop a fourth, and the results are merged, deduped and kps-gated down to the
# one or two people actually being swapped. Every discarded face had a 85 ms
# embedding computed for nothing.
#
# So recognition is deferred. The detection-space keypoints and the image the
# face came from are stashed on the face, and _embed_faces() fills the
# embedding in later, on the surviving set only, restoring those keypoints for
# the ArcFace crop. That makes the embedding BIT-IDENTICAL to the eager one
# (verified: max abs difference 0.000e+00) even though the bbox and kps have
# since been rescaled and shifted into full-frame coordinates.
_DEFER_EMB_ATTRS = ("_emb_img", "_emb_kps")


try:
    from config import DET_DEFER_EMBEDDING as _DEFER_EMB_ON
except Exception:
    _DEFER_EMB_ON = True

# Where the detector's time actually goes. A single "detector_avg=974ms" line
# cannot distinguish "one pass over ten faces" from "four passes over two",
# and those want opposite fixes - so count the three things that multiply.
_DET_COUNTERS = {"passes": 0, "raw_faces": 0, "embeds": 0}
_PICK_STATS = {"calls": 0, "dropped_ref": 0}


def _timeline_strip(tl, fps, nslots, bucket_sec=2.0):
    """A one-line picture of WHEN each person was swapped.

    One character per ``bucket_sec`` of output: '.' = nobody painted, a lower-
    case letter = that person painted in at least half the bucket (a = person
    1, b = person 2, ...), and '#' = everybody was painted. Aggregate coverage
    cannot say whether a missed person was missing from the start, the middle
    or the end, and "where" is the first thing needed to diagnose it.
    """
    try:
        step = max(1, int(round(float(fps) * float(bucket_sec))))
        out = []
        for a in range(0, len(tl), step):
            seg = tl[a:a + step]
            on = [sum(1 for m in seg if (m >> k) & 1) * 2 >= len(seg)
                  for k in range(max(1, int(nslots)))]
            if not any(on):
                out.append(".")
            elif all(on) and len(on) > 1:
                out.append("#")
            else:
                out.append("".join(chr(ord("a") + k) for k, v in enumerate(on) if v)[0])
        return "".join(out)
    except Exception:
        return ""


def _reset_job_counters():
    """Zero every module-level counter at the start of a job.

    These were introduced as per-job diagnostics but live at module level, and
    nothing ever reset them, so they accumulated for the whole life of the
    worker. In the logs of six consecutive jobs `occ_cut` read 326/2785, then
    365/4052, 404/5501 ... 901/12946 - a running total, not a job's own count -
    and `det_passes` only ever grew, so the per-job ratios in the summary line
    were meaningless after the first job.

    Worse, _CUT_STATS["disabled"] is a LATCH. The cut-density fail-safe sets it
    when the detector claims implausibly many cuts, and with nothing clearing
    it, one bad job silently switched the shot-cut barrier off for every later
    job in that process, whatever the footage.
    """
    for _d in (_DET_COUNTERS, _PICK_STATS):
        for _k in list(_d.keys()):
            _d[_k] = 0 if not isinstance(_d[_k], bool) else False
    try:
        _CUT_STATS.update({"cuts": 0, "frames": 0, "disabled": False})
    except NameError:
        pass
    try:
        _E.OCC_STATS.update({"frames": 0, "cut_frames": 0, "cut_area_sum": 0.0})
    except Exception:
        pass
    try:
        _FMK.reset()
    except NameError:
        pass
    try:
        _E.OCCNET_STATS.update({"frames": 0, "cut_frames": 0, "cut_area_sum": 0.0, "ms": 0.0, "wide": 0, "held": 0})
        _E.ERASE_STATS.update({"frames": 0, "erased": 0, "area_sum": 0.0, "ms": 0.0, "cut": 0})          # v11.2.214
        _E.MOUTH_STATS.update({"own": 0, "looks": 0, "changed": 0, "ignored": 0, "held": 0, "waiting": 0, "kept": 0})   # v11.2.232/241
        _E.LIMIT_STATS.update({"frames": 0, "held": 0, "outline": 0, "cut": 0.0, "err": 0})              # v11.2.234
        _E.STEADY_STATS.update({"frames": 0, "w_sum": 0.0, "shape": 0, "shape_w": 0.0, "held": 0, "trust": 0, "of_n": 0, "of_sum": 0.0, "of_max": 0.0})    # v11.2.239
    except Exception:
        pass
    try:
        _E.PROFILE_STATS.update({"frames": 0, "w_sum": 0.0})
        _E.EAT_STATS.update({"frames": 0, "w_sum": 0.0})
    except Exception:
        pass
    try:
        _GPEN.update({"calls": 0, "ms": 0.0, "fallback_logged": False, "blend_sum": 0.0, "skipped": 0})
    except NameError:
        pass


# --------------------------------------------------------------------------
# Shot-cut detection (SDOS-073)
# --------------------------------------------------------------------------
# Nothing in this pipeline knew what a scene change was. At a hard cut the
# tracker kept predicting the old shot's head for up to trk_max_missed
# detections, _nearest_aligned kept handing out the old shot's cached aligned
# crop with no bound on how far away in time it came from, and the geometry
# timeline happily INTERPOLATED between a detection before the cut and one
# after it - so the face slid from where the old shot left it to where the new
# shot found it, over up to max_bracket (~17 frames at 30fps). That is the
# reported "lag / pasting confusion / the pasted face holds on frame changes",
# and all three are the same root cause: no barrier at the cut.
#
# A cut is now a barrier. Geometry, cached pixels and tracker state all stop
# at it.
#
# PRECISION MATTERS MORE THAN RECALL here. A missed cut leaves exactly the
# behaviour this build already had. A FALSE cut resets live tracks and can put
# the original face back for a few frames - the defect family this engine has
# been fixed for repeatedly. So the test requires two independent signals to
# agree, and was calibrated to fire on none of: a static shot, a fast pan, a
# whip pan, a zoom, a flash/explosion, or a slow dissolve.
#
#   mad  - mean |difference| of a 64px greyscale, each frame normalised to
#          zero mean and unit variance first. The normalisation is what makes
#          a flash or an exposure ramp cancel instead of reading as a cut, and
#          it makes the threshold scene-independent, so it can be absolute.
#   corr - correlation of a coarse 8x8x8 BGR histogram between the two frames.
#          A pan keeps almost all of its content and so keeps corr ~0.99; a
#          cut to different material collapses it.
#
# Measured on synthetic sequences (12/12 correct):
#   hard cut   mad 1.12-1.16   corr -0.009..0.333   -> CUT
#   whip pan   mad 1.15-1.16   corr  0.999          -> rejected by corr
#   flash      mad 0.22        corr -0.008          -> rejected by mad
#   dissolve   mad 0.18        corr  0.747          -> rejected by mad
# Note the whip pan sits ABOVE the mad threshold: the AND is load-bearing,
# neither signal alone is safe.
#
# Known limit: a cut between two shots with near-identical colour palettes
# keeps corr high (measured 0.999) and is MISSED. That is the status quo, not
# a regression.
try:
    from config import (CUT_DETECT as _CUT_ON, CUT_MAD_MIN as _CUT_MAD,
                        CUT_HIST_CORR_MAX as _CUT_CORR,
                        ALIGNED_MAX_AGE_FRAMES as _ALIGNED_MAX_AGE)
except Exception:
    _CUT_ON, _CUT_MAD, _CUT_CORR, _ALIGNED_MAX_AGE = True, 1.00, 0.70, 48

_CUT_STATS = {"cuts": 0, "frames": 0, "disabled": False}

# A real edit does not cut every few frames. If the detector claims it does,
# it is misfiring on this material, and every false cut resets the tracker and
# clips the geometry timeline - which shows up as exactly the intermittent
# revert this build is fixing. Past this density the barrier switches itself
# off for the rest of the job and says so, rather than quietly shredding the
# timeline. 1 cut per 12 frames sustained is already far faster than any real
# edit; this only trips on a detector that has lost its mind.
_CUT_MAX_DENSITY = 1.0 / 12.0
_CUT_DENSITY_MIN_FRAMES = 150


def _compute_blind_spans(marks, blind_after, reject_blind):
    """Spans of output frames over which the grace window is shortened.

    ``marks`` is a list of ``(frame, verdict)`` written once per DETECTOR CALL:
    True  - a real face was found and painted (any person),
    False - faces were found but none was usable,
    None  - the detector returned nothing at all.

    Two kinds of run demote the grace window, and they are weighed separately:
      * a run of None (absence) once it outlasts ``blind_after``;
      * a run of False (rejection) once it outlasts ``reject_blind``.
    A True mark ends either kind. THAT LAST SENTENCE IS THE POINT: a run is only
    closed by a mark that says the face is back, so if no such mark is ever
    written a single None run stays open for the rest of the job and the whole
    remainder of the video is treated as blind. See SDOS-077.
    """
    spans, run, quiet = [], [], []
    run_absent = False

    def _blind(r):
        return len(r) >= 2 and (float(r[-1]) - float(r[0])) >= float(reject_blind)

    for mg, ok in marks:
        if ok is False:
            run.append(mg)
            quiet = []
            continue
        if ok is None:
            quiet.append(mg)
            if quiet[-1] - quiet[0] > blind_after:
                run.append(quiet[0] + int(blind_after))
                run_absent = True
            continue
        if run and (run_absent or _blind(run)):
            spans.append((run[0], mg))
        run, quiet, run_absent = [], [], False
    if run and (run_absent or _blind(run)):
        spans.append((run[0], float("inf")))
    return spans


def _cut_signature(frm, small=64):
    """(normalised small greyscale, coarse BGR histogram) for one frame."""
    try:
        h, w = frm.shape[:2]
        sh = max(2, int(round(small * float(h) / max(1.0, float(w)))))
        s = cv2.resize(frm, (small, sh), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = (g - float(g.mean())) / (float(g.std()) + 1e-3)
        hist = cv2.calcHist([s], [0, 1, 2], None, [8, 8, 8],
                            [0, 256, 0, 256, 0, 256])
        cv2.normalize(hist, hist)
        return g, hist.flatten()
    except Exception:
        return None


def _shot_cuts(frames, prev_sig=None):
    """Per-frame hard-cut flags for one chunk. Returns (flags, last_signature).

    `prev_sig` is the signature of the frame before this chunk, so a cut that
    lands exactly on a chunk boundary is still seen. Without it every chunk
    boundary would be a blind spot - and chunk boundaries are frequent.
    """
    n = len(frames)
    flags = [False] * n
    if not _CUT_ON or n == 0:
        return flags, prev_sig
    prev = prev_sig
    for i, f in enumerate(frames):
        sig = _cut_signature(f)
        if sig is None:
            prev = None
            continue
        if prev is not None:
            try:
                mad = float(np.abs(sig[0] - prev[0]).mean())
                corr = float(cv2.compareHist(sig[1], prev[1], cv2.HISTCMP_CORREL))
                if mad > float(_CUT_MAD) and corr < float(_CUT_CORR):
                    flags[i] = True
            except Exception:
                pass
        prev = sig
    return flags, prev


def _upright_refine(img, f, det, models):
    """v11.2.215 (SDOS-215): a face lying on its side is found again on a picture cut around it and turned upright, where the
    detector and the 106-point model work as on an upright face; its 5 points, outline and attributes are taken from there and
    turned back. On the picture as it is, the 5 points of such a face were 0.1-3.5 eye distances off (upright: 0.03-0.2) and the
    outline covered 12-63 % of the face (upright 63-81 %) - the swap's alignment jumped from detection to detection (flicker) and the
    paint missed the face. Looked for when the 5 points say the face is turned 40 deg or more in the picture (then that turn is
    tried, and +-90 deg), or when the face's box is wider than tall (+-90 deg are tried, and taken only when the face found there
    scores higher than on the picture as it is). True when the face was refined."""
    try:
        if not bool(int(_E._P.get("upright", 1))):
            return False
        from insightface.app.common import Face as _IFace
        b = np.asarray(f.bbox, np.float32).reshape(-1)[:4]
        bw, bh = float(b[2] - b[0]), float(b[3] - b[1])
        r0 = _E.face_roll(f.kps)
        lying = r0 is not None and abs(r0) >= float(_E._P.get("upright_roll", 40.0))
        wide = bh > 1.0 and bw / bh >= float(_E._P.get("upright_wide", 1.10))
        if not (lying or wide):
            return False
        _E.UPRIGHT_STATS["looked"] += 1
        cands = []
        if lying:
            cands.append(_E.upright_affine(f.kps, f.bbox))
        for rr in (90.0, -90.0):
            if not lying or abs(((rr - r0 + 180.0) % 360.0) - 180.0) > 30.0:
                cands.append(_E.upright_affine(f.kps, f.bbox, force=True, roll=rr))
        best = None
        # the turn is chosen on a small picture (the face fills about 40 % of it: ~130 px at 320), the face read on the full one
        _qs = int(_E._P.get("upright_probe_px", 320))

        def _det(im, small):
            if small and _qs > 0:
                try:
                    return det.detect(im, input_size=(_qs, _qs), max_num=0, metric="default")
                except TypeError:
                    pass
            return det.detect(im, max_num=0, metric="default")
        for A in cands:
            if A is None:
                continue
            M, S = A
            roi = cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            bb, kk = _det(roi, True)
            if bb is None or len(bb) == 0 or kk is None:
                continue
            ctr = np.array([S / 2.0, S / 2.0], np.float32)
            j = int(np.argmin([float(np.linalg.norm(np.asarray(kk[i]).mean(0) - ctr)) for i in range(len(bb))]))
            if float(np.linalg.norm(np.asarray(kk[j]).mean(0) - ctr)) > 0.25 * S:
                continue
            sc = float(bb[j, 4])
            if best is None or sc > best[0]:
                best = (sc, M, S, roi, bb[j], np.asarray(kk[j], np.float32))
        if best is None or best[0] < float(_E._P.get("upright_score", 0.30)):
            return False
        if not lying and best[0] < float(getattr(f, "det_score", 0.0) or 0.0) + 0.05:
            return False                                   # (a wide box, but the face reads better as it is: an upright face)
        sc, M, S, roi, bbj, kkj = best
        IM = cv2.invertAffineTransform(M)
        kps = (kkj @ IM[:, :2].T + IM[:, 2]).astype(np.float32)
        # once more, centred and turned by the face found (the first guess of its turn came from 5 points that may be far off), on
        # the full-size picture: these are the 5 points the swap is aligned by
        A2 = _E.upright_affine(kps, f.bbox, force=True)
        _full = False
        if A2 is not None:
            M2, S2 = A2
            roi2 = cv2.warpAffine(img, M2, (S2, S2), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            bb2, kk2 = _det(roi2, False)
            if bb2 is not None and len(bb2) and kk2 is not None:
                ctr2 = np.array([S2 / 2.0, S2 / 2.0], np.float32)
                j2 = int(np.argmin([float(np.linalg.norm(np.asarray(kk2[i]).mean(0) - ctr2)) for i in range(len(bb2))]))
                if float(np.linalg.norm(np.asarray(kk2[j2]).mean(0) - ctr2)) <= 0.25 * S2 and float(bb2[j2, 4]) >= sc - 0.05:
                    M, S, roi, bbj, kkj = M2, S2, roi2, bb2[j2], np.asarray(kk2[j2], np.float32)
                    IM = cv2.invertAffineTransform(M)
                    kps = (kkj @ IM[:, :2].T + IM[:, 2]).astype(np.float32)
                    _full = True
        if not _full and _qs > 0:
            # (not found again there: the chosen picture, read at full size)
            bb3, kk3 = _det(roi, False)
            if bb3 is None or not len(bb3) or kk3 is None:
                return False
            ctr3 = np.array([S / 2.0, S / 2.0], np.float32)
            j3 = int(np.argmin([float(np.linalg.norm(np.asarray(kk3[i]).mean(0) - ctr3)) for i in range(len(bb3))]))
            if float(np.linalg.norm(np.asarray(kk3[j3]).mean(0) - ctr3)) > 0.25 * S:
                return False
            bbj, kkj = bb3[j3], np.asarray(kk3[j3], np.float32)
            kps = (kkj @ IM[:, :2].T + IM[:, 2]).astype(np.float32)
        g = _IFace(bbox=bbj[0:4], kps=kkj, det_score=bbj[4])
        for _name, _model in models.items():
            if _name in ("detection", "recognition"):
                continue
            try:
                _model.get(roi, g)
            except Exception as e:
                logging.debug("aux model %s failed (upright): %s", _name, e)
        lm = g.get("landmark_2d_106")
        if lm is None:
            return False
        f.kps = kps
        f.landmark_2d_106 = (np.asarray(lm, np.float32) @ IM[:, :2].T + IM[:, 2]).astype(np.float32)
        for _k in ("gender", "age", "sex"):
            if g.get(_k) is not None:
                f[_k] = g.get(_k)
        f._upright = True
        _E.UPRIGHT_STATS["refined"] += 1
        return True
    except Exception as e:
        logging.debug("upright refine skipped: %s", e)
        return False


def _fa_get(img, max_num=0, defer_embedding=False):
    """Detect faces. With defer_embedding, skip recognition for now.

    max_num now defaults to 0 (unlimited) rather than 20. SCRFD's own top-N
    selection scores a face as `area - 2 * offset_from_centre^2`, which does
    not merely prefer central faces, it overwhelms area: a face 300 px off
    centre loses 180,000 units against a typical face area of ~10,000. That is
    precisely the "second character entering from the side is dropped" failure
    mode, so the cap is removed rather than tuned - the cost of an extra
    detection is now ~6 ms, not ~91 ms, which is what made the cap worth
    having in the first place.
    """
    if img is None or _fa is None:
        return []
    try:
        det = getattr(_fa, "det_model", None)
        models = getattr(_fa, "models", None)
        if det is None or not models:
            raise AttributeError("no staged models")
        from insightface.app.common import Face as _IFace
        bboxes, kpss = det.detect(img, max_num=max_num, metric="default")
        _DET_COUNTERS["passes"] += 1
        if bboxes is None or len(bboxes) == 0:
            return []
        _DET_COUNTERS["raw_faces"] += int(len(bboxes))
        out = []
        for i in range(len(bboxes)):
            kps = None if kpss is None else kpss[i]
            f = _IFace(bbox=bboxes[i, 0:4], kps=kps, det_score=bboxes[i, 4])
            # v11.2.215: a face lying on its side: 5 points, outline and attributes from a picture turned upright
            _up = kps is not None and _upright_refine(img, f, det, models)
            # Everything except recognition: cheap, and the dedupe and
            # reliability gates downstream are entitled to see it.
            for _name, _model in ({} if _up else models).items():
                if _name in ("detection", "recognition"):
                    continue
                try:
                    _model.get(img, f)
                except Exception as e:
                    logging.debug("aux model %s failed: %s", _name, e)
            if defer_embedding and _DEFER_EMB_ON:
                f._emb_img = img
                f._emb_kps = (None if f.kps is None
                              else np.array(f.kps, np.float32, copy=True))
            else:
                _rec = models.get("recognition")
                if _rec is not None:
                    try:
                        _rec.get(img, f)
                        _DET_COUNTERS["embeds"] += 1
                    except Exception as e:
                        logging.debug("recognition failed: %s", e)
            out.append(f)
    except Exception as e:
        # Any surprise in the staged path falls back to stock FaceAnalysis,
        # which is slower but is the behaviour this build shipped with.
        # Said ONCE at warning level, not debug: a silent fall back to the slow
        # path is a job that takes four times as long for no stated reason,
        # which is indistinguishable from "the optimisation does not work".
        if not _DET_COUNTERS.get("fallback_logged"):
            _DET_COUNTERS["fallback_logged"] = True
            logging.warning(
                "staged detect unavailable (%s: %s) - falling back to "
                "FaceAnalysis.get for the whole job; lazy recognition is OFF",
                type(e).__name__, e)
        else:
            logging.debug("staged detect unavailable (%s) - using FaceAnalysis.get", e)
        try:
            out = _fa.get(img, max_num=max_num)
        except TypeError:
            try:
                out = _fa.get(img)
            except Exception:
                return []
        except Exception:
            return []
    if out is None:
        return []
    try:
        # Before recognition has run there are no embeddings, so this pass can
        # only use geometry - and geometry alone cannot tell a duplicate box
        # from a second person leaning in. Be conservative here (a duplicate
        # kept costs one extra embedding, a person merged away is gone for
        # good); the full embedding-based dedupe runs again once embeddings
        # exist, in _keep_n_faces and _persistent_track_pairs.
        _cf = 0.20 if (defer_embedding and _DEFER_EMB_ON) else 0.35
        return _dedupe_faces(list(out), centre_frac=_cf)
    except Exception:
        try:
            return list(out)
        except Exception:
            return []


def _map_faces(faces, IM):
    """v11.2.255: faces found on a turned (or cut out and turned) picture, moved back to the picture it was made from (``IM``: 2x3, turned -> original)."""
    A, t = np.asarray(IM, np.float32)[:, :2], np.asarray(IM, np.float32)[:, 2]
    c, sn = abs(float(A[0, 0])), abs(float(A[0, 1]))
    for f in faces or []:
        b = np.asarray(f.bbox, np.float32).reshape(-1)[:4]
        m = A @ np.array([(b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5], np.float32) + t
        w, h = float(b[2] - b[0]), float(b[3] - b[1])
        hw, hh = 0.5 * float(np.hypot(w * c, h * sn)), 0.5 * float(np.hypot(w * sn, h * c))       # (a face is an oval: the box round the turned oval)
        f.bbox = np.array([m[0] - hw, m[1] - hh, m[0] + hw, m[1] + hh], np.float32)
        if getattr(f, "kps", None) is not None:
            f.kps = (np.asarray(f.kps, np.float32).reshape(-1, 2) @ A.T + t).astype(np.float32)
        l = getattr(f, "landmark_2d_106", None)
        if l is not None and len(l):
            f.landmark_2d_106 = (np.asarray(l, np.float32).reshape(-1, 2) @ A.T + t).astype(np.float32)
    return faces


def _turned_picture(img, q):
    """The picture turned by q quarter turns (counter-clockwise), and the matrix back."""
    h, w = img.shape[:2]
    back = {1: [[0, -1, w - 1], [1, 0, 0]], 2: [[-1, 0, w - 1], [0, -1, h - 1]], 3: [[0, 1, 0], [-1, 0, h - 1]]}[int(q)]
    return np.ascontiguousarray(np.rot90(img, int(q))), np.array(back, np.float32)


def _quarter_for(roll):
    """The quarter turns (counter-clockwise, 0-3) that bring a face lying at ``roll`` degrees nearest to upright."""
    return int(-round(float(roll) / 90.0)) % 4


def _tilt_left(f):
    """How far from upright the face was on the picture it was read from (deg)."""
    v = getattr(f, "_tilt_left", None)
    if v is not None:
        return float(v)
    if getattr(f, "_upright", False):
        return 10.0
    r = _E.face_roll(getattr(f, "kps", None))
    return 90.0 if r is None else abs(float(r))


def _join_angles(base, extra):
    """Faces of the same head found on differently turned pictures: the one read nearest to upright (and surest) is kept."""
    out = list(base or [])
    worth = lambda f: float(getattr(f, "det_score", 0.0) or 0.0) - 0.006 * _tilt_left(f)
    for e in extra or []:
        same = None
        for i, f in enumerate(out):
            d = float(np.hypot(*(np.asarray(e.kps, np.float32).mean(0) - np.asarray(f.kps, np.float32).mean(0)))) if (
                getattr(f, "kps", None) is not None and getattr(e, "kps", None) is not None) else 1e9
            s_ = 0.5 * (np.sqrt(max(1.0, _area(e))) + np.sqrt(max(1.0, _area(f))))
            if _bbox_iou(e.bbox, f.bbox) >= 0.45 or (_bbox_iou(e.bbox, f.bbox) >= 0.20 and d < 0.35 * s_):
                same = i
                break
        if same is None:
            out.append(e)
        elif worth(e) > worth(out[same]):
            out[same] = e
    return out


class _AngleSearch:
    """v11.2.255 (SDOS-255): the detector looks at the picture turned, too.

    It was trained on upright faces. Measured (roll.py, rendered heads): a side view is found on 10 of 10 frames upright, 3 of 10 lying at 60 deg, 0 of 10
    from 105 deg; two people kissing 19 of 22 upright, 15 at 90 deg, none from 120 deg - and the points it does give are up to ten times further off. So with
    people lying down a face was lost for seconds, or a dark corner of the background was taken for it, and the original came and went while the log said
    "painted on 100 % of frames". The same pass on a picture turned a quarter (FaceFusion does this as an option) sees them as well as standing ones.

    Which turns are looked at: every one that found somebody in the last hf seconds, the one a missing person last lay at, and - while somebody is still
    missing - the others one after another, seldom once that has found nothing for a while. Upright footage costs nothing extra while everybody is found."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.hit, self.calls, self.fruitless, self.stats = {}, 0, 0, {"passes": 0, "faces": 0, "only": 0, "crops": 0, "crop_faces": 0}

    @staticmethod
    def enabled():
        return bool(int(_E._P.get("angles", 1)))

    def seed(self, q, g):
        self.hit[int(q)] = int(g)

    def fresh(self, g, hold):
        return [q for q, gg in self.hit.items() if q and int(g) - gg <= hold]

    def _pass(self, img, q, boxes):
        r, back = _turned_picture(img, q)
        fs = _fa_get(r, defer_embedding=True)
        self.stats["passes"] += 1
        good = []
        for f in fs or []:
            roll = _E.face_roll(f.kps)
            near = any(_bbox_iou(_map_box(f.bbox, back), b) >= 0.20 for b in boxes)
            left = 90.0 if roll is None else abs(roll)
            if left > 60.0 or float(getattr(f, "det_score", 0.0) or 0.0) < float(_E._P.get("angles_score_near" if near else "angles_score", 0.45)):
                continue                                         # (upright on the turned picture, and sure: a corner of the background is neither)
            f._tilt_left = 10.0 if getattr(f, "_upright", False) else left
            good.append(f)
        return _map_faces(good, back)

    def look(self, img, base, want, g, fps, tracks, scale):
        """More faces for ``base`` (found on ``img`` as it is). ``tracks``: (last box, last 5 points) of the people known, in the full frame; ``scale`` full -> img."""
        self.calls += 1
        sx, sy = scale
        boxes = [np.asarray(b, np.float32).reshape(-1)[:4] * np.array([sx, sy, sx, sy], np.float32) for b, _ in tracks if b is not None]
        hold = int(float(_E._P.get("angles_hold", 2.0)) * float(fps))
        todo = self.fresh(g, hold)
        faces = list(base or [])
        for f in faces:                                          # somebody seen lying: read them upright
            r = _E.face_roll(f.kps)
            if r is not None and abs(r) >= 45.0 and _quarter_for(r):
                todo.append(_quarter_for(r))
        for (b, k), bx in zip([t for t in tracks if t[0] is not None], boxes):      # somebody missing: as they last lay
            if k is not None and not any(_bbox_iou(bx, f.bbox) >= 0.20 for f in faces):
                r = _E.face_roll(k)
                if r is not None and abs(r) >= 35.0:
                    todo.append(_quarter_for(r if abs(r) >= 45.0 else np.sign(r) * 90.0))
        done = []
        for q in todo:
            if q and q not in done:
                done.append(q)
                faces = self._add(faces, self._pass(img, q, boxes), q, g)
        if len(faces) < want:
            order = [q for q in (3, 1, 2) if q not in done]
            first = self.calls <= 2
            if first or self.fruitless < 24 or self.calls % 5 == 0:
                turn = order if first else order[(self.calls + (self.calls // 5)) % len(order):][:1] if order else []
                before = len(faces)
                for q in turn:
                    faces = self._add(faces, self._pass(img, q, boxes), q, g)
                self.fruitless = 0 if len(faces) > before else self.fruitless + 1
        return faces

    def _add(self, faces, extra, q, g):
        if not extra:
            return faces
        n = len(faces)
        out = _join_angles(faces, extra)
        kept = sum(1 for e in extra if any(e is f for f in out))
        if kept:
            self.hit[int(q)] = int(g)
        self.stats["faces"] += kept
        self.stats["only"] += len(out) - n
        return out

    def crop(self, frm, box, kps):
        """A person the whole-picture passes did not find, looked for where they were, cut out and turned exactly upright."""
        r = _E.face_roll(kps)
        if r is None or abs(r) < 25.0:
            return []
        A = _E.upright_affine(kps, box, force=True, grow=2.9)
        if A is None:
            return []
        M, S = A
        self.stats["crops"] += 1
        roi = cv2.warpAffine(frm, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        fs = [f for f in (_fa_get(roi, defer_embedding=True) or []) if (_E.face_roll(f.kps) is not None and abs(_E.face_roll(f.kps)) <= 60.0)]
        for f in fs:
            f._tilt_left = abs(_E.face_roll(f.kps))
        self.stats["crop_faces"] += len(fs)
        return _map_faces(fs, cv2.invertAffineTransform(M))


def _map_box(b, IM):
    A = np.asarray(IM, np.float32)
    p = np.asarray(b, np.float32).reshape(-1)[[0, 1, 2, 3]].reshape(2, 2) @ A[:, :2].T + A[:, 2]
    return np.array([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()], np.float32)


_AS = _AngleSearch()


def _fa_get_all(img, defer_embedding=False, seed=None):
    """v11.2.255: faces on the picture as it is and turned to all four sides (Detect, the look over the whole video, a still image)."""
    faces = list(_fa_get(img, defer_embedding=defer_embedding) or [])
    if not _AngleSearch.enabled() or img is None:
        return faces
    for q in (3, 1, 2):
        r, back = _turned_picture(img, q)
        good = []
        for f in _fa_get(r, defer_embedding=defer_embedding) or []:
            a = _E.face_roll(f.kps)
            if a is not None and abs(a) <= 50.0 and float(getattr(f, "det_score", 0.0) or 0.0) >= float(_E._P.get("angles_score", 0.45)):
                f._tilt_left = abs(a)
                good.append(f)
        out = _join_angles(faces, _map_faces(good, back))
        if seed is not None:
            seed[q] = seed.get(q, 0) + sum(1 for e in good if any(e is f for f in out))
        faces = out
    return faces


def _embed_faces(faces):
    """Fill in any deferred embeddings, then forget the stashed frame.

    Holding `_emb_img` keeps a reference to a whole detection frame alive, so
    it is cleared as soon as the embedding exists - otherwise a face carried
    by the tracker for a few dozen frames would pin a megabyte of pixels each.
    """
    if not faces or _fa is None:
        return faces
    rec = None
    try:
        rec = (getattr(_fa, "models", None) or {}).get("recognition")
    except Exception:
        rec = None
    for f in faces:
        try:
            if getattr(f, "normed_embedding", None) is not None:
                continue
            img = getattr(f, "_emb_img", None)
            kps = getattr(f, "_emb_kps", None)
            if img is None or kps is None or rec is None:
                continue
            saved = getattr(f, "kps", None)
            try:
                # The ArcFace crop is cut from the DETECTION-space keypoints on
                # the DETECTION-space image. By now f.kps has been rescaled and
                # shifted into full-frame coordinates, so handing those to the
                # recogniser would crop the wrong region of the wrong picture.
                f.kps = kps
                rec.get(img, f)
                _DET_COUNTERS["embeds"] += 1
            finally:
                f.kps = saved
                f._emb_img = None
                f._emb_kps = None
        except Exception as e:
            logging.debug("deferred embedding failed: %s", e)
    return faces


_DUP_IOU = 0.55
_DUP_SIM = 0.55


def _dedupe_faces(faces, iou_thr=_DUP_IOU, sim_thr=_DUP_SIM, centre_frac=0.35, apart=None):
    """One person → one box. Duplicate woman-boxes were occupying the man's slot.

    ``centre_frac`` is the centre-distance fallback used ONLY for a pair where
    an embedding is missing, as a fraction of the larger box diagonal. At 0.35
    it merges two DIFFERENT people whose faces overlap - a kiss, a hug, one
    leaning past the other - which an embedding comparison would have kept
    apart (measured: two distinct people at centre distance 55px with 100x130
    boxes, IoU 0.29, collapsed to one). _fa_get runs this BEFORE deferred
    recognition has produced embeddings, so there it passes a much tighter
    value that only catches boxes sitting on top of each other."""
    faces = _as_face_list(faces)
    if len(faces) < 2:
        return faces

    def _rank(f):
        try:
            ok = 1 if _kps_reliable(f) else 0
        except Exception:
            ok = 0
        try:
            return (ok, float(getattr(f, "det_score", 0.0) or 0.0), float(_area(f)))
        except Exception:
            return (ok, 0.0, 0.0)

    def _emb(f):
        e = getattr(f, "normed_embedding", None)
        if e is None:
            e = getattr(f, "embedding", None)
        if e is None:
            return None
        try:
            v = np.asarray(e, np.float32).reshape(-1)
            return v if v.size >= 8 else None
        except Exception:
            return None

    kept = []
    dropped = 0
    for f in sorted(faces, key=_rank, reverse=True):
        dup = False
        ef = _emb(f)
        for g in kept:
            try:
                if _bbox_iou(f.bbox, g.bbox) >= iou_thr:
                    dup = True
                    break
            except Exception:
                pass
            if apart and (id(f), id(g)) in apart:
                continue          # v11.2.176: two people in contact (_contact_apart) - only the box-overlap test applies
            eg = _emb(g)
            if ef is not None and eg is not None:
                try:
                    k = min(ef.size, eg.size)
                    if float(np.dot(ef[:k], eg[:k])) >= sim_thr:
                        dup = True
                        break
                except Exception:
                    pass
            elif not dup:
                try:
                    b1 = np.asarray(f.bbox, np.float32).reshape(-1)[:4]
                    b2 = np.asarray(g.bbox, np.float32).reshape(-1)[:4]
                    c1x = 0.5 * (float(b1[0]) + float(b1[2]))
                    c1y = 0.5 * (float(b1[1]) + float(b1[3]))
                    c2x = 0.5 * (float(b2[0]) + float(b2[2]))
                    c2y = 0.5 * (float(b2[1]) + float(b2[3]))
                    dist = float(np.hypot(c1x - c2x, c1y - c2y))
                    d1 = float(np.hypot(float(b1[2]) - float(b1[0]), float(b1[3]) - float(b1[1])))
                    d2 = float(np.hypot(float(b2[2]) - float(b2[0]), float(b2[3]) - float(b2[1])))
                    if dist < float(centre_frac) * max(d1, d2, 1.0):
                        dup = True
                        break
                except Exception:
                    pass
        if dup:
            dropped += 1
        else:
            kept.append(f)
    if dropped:
        logging.debug("dedupe: dropped %d duplicate detection(s) of %d",
                      dropped, len(faces))
    return kept


def _as_face_list(x):
    if x is None:
        return []
    if isinstance(x, np.ndarray):
        try:
            return list(x)
        except Exception:
            return []
    try:
        return list(x)
    except Exception:
        return []


def _empty(x):
    if x is None:
        return True
    if isinstance(x, np.ndarray):
        return x.size == 0
    try:
        return len(x) == 0
    except TypeError:
        return False


def _fnum(x, default=0.5):
    if x is None:
        return float(default)
    try:
        if isinstance(x, np.ndarray):
            if x.size == 0:
                return float(default)
            x = x.reshape(-1)[0]
        return float(x)
    except Exception:
        return float(default)


def _detect_want(img, want=2, defer_embedding=True):
    """Find up to `want` faces. If pass 1 only returns one person, black out
    that box and detect again so the 2nd character is not dropped by NMS.

    Both passes defer recognition by default. The second pass is the expensive
    one to get wrong: it exists precisely for the frames where someone is
    missing, so it runs on exactly the frames that were already slowest, and
    it used to double the embedding bill for a frame that ends up handing the
    tracker the same one or two people.
    """
    faces = _fa_get(img, defer_embedding=defer_embedding)
    if want <= 1 or len(faces) >= want:
        return faces
    work = img.copy()
    mean = int(np.clip(np.mean(work), 0, 255))
    for f in faces:
        try:
            x1, y1, x2, y2 = [int(v) for v in f.bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(work.shape[1], x2), min(work.shape[0], y2)
            if x2 - x1 > 8 and y2 - y1 > 8:
                work[y1:y2, x1:x2] = mean
        except Exception:
            pass
    for e in _fa_get(work, defer_embedding=defer_embedding):
        try:
            if all(_bbox_iou(e.bbox, f.bbox) < 0.35 for f in faces):
                faces.append(e)
        except Exception:
            faces.append(e)
        if len(faces) >= want + 2:
            break
    return faces


def _detect_second(img, faces):
    """The second look of _detect_want alone: the faces found are blacked out and the picture is looked at again."""
    if not faces:
        return []
    work = img.copy()
    mean = int(np.clip(np.mean(work), 0, 255))
    for f in faces:
        x1, y1, x2, y2 = [int(v) for v in f.bbox]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(work.shape[1], x2), min(work.shape[0], y2)
        if x2 - x1 > 8 and y2 - y1 > 8:
            work[y1:y2, x1:x2] = mean
    return [e for e in (_fa_get(work, defer_embedding=True) or []) if all(_bbox_iou(e.bbox, f.bbox) < 0.35 for f in faces)][:2]


def _shift_faces(faces, ox, oy):
    """Move detections from a crop back into the full frame."""
    if not faces:
        return []
    d = np.array([float(ox), float(oy)], np.float32)
    db = np.array([float(ox), float(oy), float(ox), float(oy)], np.float32)
    for f in faces:
        try:
            f.bbox = np.asarray(f.bbox, np.float32).reshape(4) + db
            kps = getattr(f, "kps", None)
            if kps is not None:
                f.kps = np.asarray(kps, np.float32) + d
            lmk = getattr(f, "landmark_2d_106", None)
            if lmk is not None and len(lmk):
                f.landmark_2d_106 = np.asarray(lmk, np.float32) + d
        except Exception:
            pass
    return faces


def _zoom_detect(frm, box, pad=1.15, force=False):
    """Re-detect inside an expanded head box so a small or turned face fills 640.

    v11.2.176: ``force`` (a tracked person the detector did not find on this frame) searches a face of any size - the 220 px
    limit made this rescue dead at 1080p, where most faces are larger, exactly when a fast move or a turn lost the face - with
    the crop's lower threshold (0.18)."""
    if frm is None or box is None or _fa is None:
        return []
    try:
        h, w = frm.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in np.asarray(box, np.float32).reshape(-1)[:4]]
    except Exception:
        return []
    bw, bh = max(12.0, x2 - x1), max(12.0, y2 - y1)
    if min(bw, bh) > 220 and not force:
        return []
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    side = max(96.0, min(max(bw, bh) * (1.0 + float(pad)), float(min(h, w))))
    rx1 = int(max(0, round(cx - side * 0.5)))
    ry1 = int(max(0, round(cy - side * 0.55)))
    rx2 = int(min(w, round(cx + side * 0.5)))
    ry2 = int(min(h, round(cy + side * 0.45)))
    if rx2 - rx1 < 48 or ry2 - ry1 < 48:
        return []
    crop = frm[ry1:ry2, rx1:rx2]
    prev = None
    try:
        det = getattr(_fa, "det_model", None)
        if det is not None and hasattr(det, "det_thresh"):
            prev = float(det.det_thresh)
            det.det_thresh = min(prev, 0.18)
        raw = _fa_get(crop, defer_embedding=True)
    except Exception:
        raw = []
    finally:
        try:
            if prev is not None:
                _fa.det_model.det_thresh = prev
        except Exception:
            pass
    return _shift_faces(raw or [], rx1, ry1)


def _merge_detected(base, extra, iou_thr=0.25):
    merged = list(base or [])
    for f2 in extra or []:
        overlaps = []
        for i, f1 in enumerate(merged):
            try:
                overlaps.append((_bbox_iou(f2.bbox, f1.bbox), i))
            except Exception:
                continue
        best_iou, best_i = max(overlaps, default=(0.0, -1))
        if best_i >= 0 and best_iou >= iou_thr:
            f1 = merged[best_i]
            score1 = float(getattr(f1, "det_score", 0.0) or 0.0)
            score2 = float(getattr(f2, "det_score", 0.0) or 0.0)
            if score2 > score1 + 0.02 or _area(f2) > _area(f1) * 1.08:
                merged[best_i] = f2
        else:
            merged.append(f2)
    return merged


def _bbox_iou(a, b):
    if a is None or b is None:
        return 0.0
    try:
        aa = np.asarray(a, dtype=np.float32).reshape(-1)
        bb = np.asarray(b, dtype=np.float32).reshape(-1)
        if aa.size < 4 or bb.size < 4:
            return 0.0
        ax1, ay1, ax2, ay2 = [float(v) for v in aa[:4]]
        bx1, by1, bx2, by2 = [float(v) for v in bb[:4]]
    except Exception:
        return 0.0
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _same_extent(cand, anchor, h_lo=0.60, h_hi=2.60, w_lo=0.35, w_hi=2.60):
    """Is ``cand`` still about the same SIZE as ``anchor``?

    Position overlap alone cannot tell "the same head, talking or motion
    blurred" from "the same head, but most of it is now behind a hand" -
    covering the lower face barely moves the box's position while collapsing
    its extent. v11.2.4 HoldThrough rescued a geometrically-implausible
    detection on overlap alone, which is why a sustained occlusion went from
    fully suppressed to painted through on every frame: the swap was being
    pasted onto the occluder.

    Internal self-consistency cannot substitute for this. Keypoints derived
    from a collapsed box are still mutually consistent, so landmark_fit_error
    stays inside its (twice-loosened, 0.15 -> 0.20 -> 0.32) budget and
    _kps_reliable accepts the read - verified directly: a box cut to 30% of
    its height still returns True.

    HEIGHT is the discriminator, deliberately, and width is left very
    permissive. A profile turn narrows the box's width while its height holds
    (that asymmetry is what made an over-tight fit threshold reject profiles
    in v11.2.2), whereas occluding the lower face collapses height. Both
    bounds are ratios against the identity's own last good box rather than
    tuned pixel sizes, so they travel across resolutions and face sizes.
    """
    try:
        if cand is None or anchor is None:
            return False
        cw = max(1.0, float(cand[2]) - float(cand[0]))
        ch = max(1.0, float(cand[3]) - float(cand[1]))
        aw = max(1.0, float(anchor[2]) - float(anchor[0]))
        ah = max(1.0, float(anchor[3]) - float(anchor[1]))
        rw, rh = cw / aw, ch / ah
        return (h_lo <= rh <= h_hi) and (w_lo <= rw <= w_hi)
    except Exception:
        return False


def _box_center_dist_norm(b1, b2):
    """Normalized distance between two bounding box centers."""
    if b1 is None or b2 is None: return 999.0
    c1 = np.array([(float(b1[0])+float(b1[2]))*0.5, (float(b1[1])+float(b1[3]))*0.5])
    c2 = np.array([(float(b2[0])+float(b2[2]))*0.5, (float(b2[1])+float(b2[3]))*0.5])
    diag = max(1.0, float((float(b1[2])-float(b1[0]) + float(b1[3])-float(b1[1]))*0.5))
    return float(np.linalg.norm(c1 - c2) / diag)


def _motion_class(motion_val):
    if motion_val < 2.5: return "STATIC"
    if motion_val < 6.0: return "LOW"
    if motion_val < 14.0: return "MEDIUM"
    return "HIGH"

_FACE_STATIC_THR = 2.5
_FACE_ROI_PAD = 0.22
_FACE_FEATHER = 0.32
_FACE_EMA_ALPHA = 0.40

def _smooth_faces(faces, ema_state):
    """Deliberately a pass-through in v11.

    The old implementation kept an EMA list keyed by *sorted position*, so when
    a face entered or left the shot every subsequent face inherited a different
    face's history. It also never wrote the smoothed value back onto the face
    object, so the smoothing had no visual effect at all — only the identity
    cross-contamination was real.

    Geometry smoothing now lives in ``swap_engine.TrackState``, keyed by
    identity slot rather than by position, which is where it belongs.
    """
    if not faces:
        return faces, []
    return sorted(_as_face_list(faces), key=lambda f: _xyxy(f)[0]), []


def _pad_bbox(bbox, h, w, pad=_FACE_ROI_PAD):
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw, bh = x2 - x1, y2 - y1
    px, py = bw * pad, bh * pad
    x1 = int(max(0, np.floor(x1 - px)))
    y1 = int(max(0, np.floor(y1 - py)))
    x2 = int(min(w, np.ceil(x2 + px)))
    y2 = int(min(h, np.ceil(y2 + py)))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


# ---------------------------------------------------------------------------
# Per-output-frame geometry.
#
# Detection and the swap network run on key frames; the frames in between used
# to be filled by copying a face ROI out of a NEIGHBOURING frame and stamping
# it onto the current one. That is the origin of most of the visible defects:
#
#   * the stamped ROI carries the neighbour's head position, so during fast
#     movement the face lags the body and snaps forward on the next key frame;
#   * it also carries the neighbour's background inside the ellipse, and its
#     own exposure, so every transition between a real swap frame and a filled
#     one is a brightness step;
#   * two of the fill branches cross-faded whole FRAMES, which ghosts the
#     entire image whenever the camera or the subject moves;
#   * and several branches simply returned the untouched original frame, which
#     is the real face appearing for one to four frames.
#
# Instead, geometry is interpolated between key frames per identity slot, and
# every output frame is composited for real from the cached aligned swap - see
# swap_engine.AlignedCompositor.reuse(). Interpolating five keypoints is
# essentially free; it is the ONNX forward pass that is expensive, and that is
# the only thing still restricted to key frames.
# ---------------------------------------------------------------------------
def _touches_frame_edge(bbox, shape, margin_frac: float = 0.012) -> bool:
    """True if the box is in contact with a frame border.

    Containment alone does not catch someone walking out of shot: the detector
    reports the visible SLIVER of the face, which is a small box sitting
    entirely inside the frame, so it scores ~1.0 containment right up until the
    person is gone. Contact with the border is the signal that actually tracks
    "this face is on its way out".
    """
    if bbox is None or shape is None:
        return False
    try:
        H, W = int(shape[0]), int(shape[1])
        m = max(1.0, margin_frac * min(W, H))
        x1, y1, x2, y2 = [float(v) for v in bbox]
        return bool(x1 <= m or y1 <= m or x2 >= W - m or y2 >= H - m)
    except Exception:
        return False


def _frame_containment(bbox, shape) -> float:
    """Fraction of ``bbox`` that lies inside the frame, 0..1."""
    if bbox is None or shape is None:
        return 1.0
    try:
        H, W = int(shape[0]), int(shape[1])
        x1, y1, x2, y2 = [float(v) for v in bbox]
        area = max(1.0, (x2 - x1) * (y2 - y1))
        ix = max(0.0, min(x2, W) - max(x1, 0.0))
        iy = max(0.0, min(y2, H) - max(y1, 0.0))
        return float(max(0.0, min(1.0, (ix * iy) / area)))
    except Exception:
        return 1.0


def _geom_record(face, track, alpha, guard, src, lmk=None):
    """Freeze the geometry a face will be RENDERED with, at detection time.

    Reading ``track.bbox`` / ``track.kps`` at swap time instead - which is what
    the pipeline used to do - reads shared, mutable tracker state that the
    detection loop has already advanced to the END of the chunk, because the
    whole chunk is detected before any swap runs. Every swapped frame in a
    chunk therefore rendered at the last key frame's head position. Snapshotting
    here binds the geometry to the frame it belongs to.
    """
    kps = getattr(track, "kps", None) if track is not None else None
    if kps is None:
        kps = getattr(face, "kps", None)
    bbox = getattr(track, "bbox", None) if track is not None else None
    if bbox is None:
        bbox = getattr(face, "bbox", None)
    if lmk is None:
        lmk = getattr(track, "lmk", None) if track is not None else None
        if lmk is None:
            lmk = getattr(face, "landmark_2d_106", None)
    if kps is None or bbox is None:
        return None
    return {
        "kps": np.asarray(kps, np.float32).copy(),
        "bbox": np.asarray(bbox, np.float32).reshape(4).copy(),
        "lmk": None if lmk is None else np.asarray(lmk, np.float32).copy(),
        "alpha": float(np.clip(alpha, 0.0, 1.0)),
        "guard": float(np.clip(guard, 0.0, 1.0)),
        "src": src,
        "track": track,
        # v11.2.213 (SDOS-213): how much of the replacement this head's turn allows (1 = all; 0 = turned beyond what the swap
        # can draw: the person's own face). Applied on top of the paint's own fade, at paint time.
        "turn_w": _turn_w_of(face, track),
        "turn_yaw": _turn_yaw_of(face, track),      # v11.2.229: the turn itself, for the swapped face's re-projection
        "eye_none": bool(getattr(face, "_eye_none", False)),
        "eye_gap": getattr(face, "_eye_gap", None),  # v11.2.259: the eyes' gap of this detection in a far side view, or None
        # The last box the detector actually reported for this identity. The
        # smoothed/predicted bbox lags and stalls, so it is useless for asking
        # "was this face on its way out of frame?" - this is not.
        "hit_bbox": (None if track is None or getattr(track, "last_hit_bbox", None) is None
                     else np.asarray(track.last_hit_bbox, np.float32).copy()),
        # True when this came from a real detection rather than from the
        # tracker predicting forward. _geom_for_frame() prefers to interpolate
        # between two real observations: between them, interpolation is exact
        # for any motion the tracker can model, whereas extrapolation trails
        # the subject and then snaps at the next detection.
        "det": not bool(getattr(face, "predicted", False)),
        # v11.2.176: how much this detection's crop reads as ANOTHER person (_mark_cross_identity); None when unknown
        "xid": (None if bool(getattr(face, "predicted", False)) or getattr(face, "_xid", None) is None
                else float(getattr(face, "_xid"))),
    }


def _turn_yaw_of(face, track):
    """v11.2.229: the head's turn (deg, smoothed on the track, else this detection's own) for a record, or None."""
    try:
        y = getattr(track, "turn_yaw", None) if track is not None else None
        if y is None:
            y = getattr(face, "_turn_yaw", None)
        return None if y is None else float(y)
    except Exception:
        return None


def _turn_w_of(face, track):
    """v11.2.213: the turn weight for a record - the track's smoothed reading, else this detection's own."""
    try:
        y = getattr(track, "turn_yaw", None) if track is not None else None
        if y is None:
            y = getattr(face, "_turn_yaw", None)
        return float(_E.turn_weight(y))
    except Exception:
        return 1.0


def _geom_lerp(a, b, t):
    """Blend two geometry records. ``t`` in [0,1], 0 = a, 1 = b."""
    t = float(np.clip(t, 0.0, 1.0))
    out = dict(a)
    out["kps"] = (a["kps"] * (1.0 - t) + b["kps"] * t).astype(np.float32)
    out["bbox"] = (a["bbox"] * (1.0 - t) + b["bbox"] * t).astype(np.float32)
    if a["lmk"] is not None and b["lmk"] is not None and a["lmk"].shape == b["lmk"].shape:
        out["lmk"] = (a["lmk"] * (1.0 - t) + b["lmk"] * t).astype(np.float32)
    else:
        out["lmk"] = b["lmk"] if t >= 0.5 else a["lmk"]
    out["alpha"] = float(a["alpha"] * (1.0 - t) + b["alpha"] * t)
    out["guard"] = float(a["guard"] * (1.0 - t) + b["guard"] * t)
    out["turn_w"] = float(a.get("turn_w", 1.0) * (1.0 - t) + b.get("turn_w", 1.0) * t)      # v11.2.213
    _ya, _yb = a.get("turn_yaw"), b.get("turn_yaw")                                           # v11.2.229
    out["turn_yaw"] = (float(_ya * (1.0 - t) + _yb * t) if (_ya is not None and _yb is not None) else (_yb if t >= 0.5 else _ya))
    out["src"] = b["src"] if t >= 0.5 else a["src"]
    out["track"] = b["track"] if t >= 0.5 else a["track"]
    out["det"] = bool(a.get("det")) and bool(b.get("det"))
    out["hit_bbox"] = b.get("hit_bbox") if t >= 0.5 else a.get("hit_bbox")
    return out


def _hold_fade(dist, taper):
    """Opacity for a held face `dist` frames past its last real sighting.

    Plain 1 - (dist/taper)^2, which is what this was before v11.2.7 tried to
    improve on it. Two alternatives were measured and both were worse, for the
    same reason, so the reason is recorded here rather than rediscovered:

    alpha modulates how much of the pasted face clears the visibility
    threshold, so the frame-to-frame AREA change tracks the per-frame SLOPE of
    this curve, and what matters is that slope's maximum, not its shape. Total
    travel from 1 to 0 is fixed, so any curve that stays flat somewhere has to
    be steeper elsewhere. Holding at 1.0 for the first half and then fading
    over the second took t_rapid_fixed's area step from 0.0%/0.3% (mean/max)
    to 13.7%/547%; replacing that fade with a smoothstep, which concentrates
    the change even harder in the middle, made it 41.2%/1624%.

    The quadratic's maximum slope is 2/taper, at the very end where the face
    is already nearly gone. Linear would be 1/taper but has a corner at each
    end; a quartic is 4/taper. This is the right curve, and the way to make a
    gap dim less is to lengthen `taper`, not to reshape it.
    """
    t = float(taper)
    if t <= 0.0:
        return 1.0
    return max(0.0, 1.0 - (float(dist) / t) ** 2)


def _geom_for_frame(timeline, g, taper, max_bracket=None, end_gap=None,
                    hold_after=None):
    """Geometry for output frame ``g`` from a slot's key-frame timeline.

    ``timeline`` is an ordered list of ``(global_frame_index, record)``. A slot
    that is only anchored on one side (the face has just entered, or has just
    been lost) holds its last known geometry and fades out over ``taper``
    frames rather than disappearing between one frame and the next.

    ``end_gap``, when not None, is how many more output frames the ENTIRE
    job will ever produce after this one (0 == this is the last frame). Pass
    it only once the source is truly exhausted - no future chunk can ever
    supply a fresh real detection here. It exists for one narrow case: the
    one-sided hold below cuts off ``taper`` frames after the last real
    sighting because a long-silent identity might really have left the shot.
    At the true end of the clip that ambiguity does not matter - there is no
    "rest of the video" left for a wrong guess to keep drifting through - so
    when the entire remaining clip is itself no longer than the normal grace
    window, the fade is stretched to land exactly on the last frame instead
    of hard-cutting a few frames early purely because of where the detector
    cadence happened to place the last real hit. A disappearance with real
    video left afterward is untouched: end_gap would then exceed taper and
    this never fires.

    Staleness (how long ago this identity was actually seen, which drives
    both the ``taper`` cutoff and the fade) is always measured against the
    last REAL detection, never against however recently the tracker merely
    EXTRAPOLATED one. That distinction is the fix for a reported "ghost face"
    defect: while a subject is turned away for longer than a brief occlusion,
    _carry_pairs() keeps producing a fresh-looking predicted entry on almost
    every detector call, for as long as its own, much larger miss budget
    (trk_max_missed) allows. Each of those entries is a NAIVE CONSTANT-
    VELOCITY extrapolation, which has no way to know it is wrong and simply
    keeps compounding once the subject's real motion stops being a straight
    line (a head turn, rolling over). An earlier version of this function
    measured staleness against the newest entry in the timeline regardless of
    whether it was real or extrapolated - so every fresh (but by then
    thoroughly wrong) predicted entry reset the fade to full alpha, and the
    face was rendered with high confidence at a position that had long since
    parted ways with the subject: a face floating in empty space, disconnected
    from any body. Reproduced directly: with that version, a synthetic 100
    frame "turned away" gap rendered at alpha=1.00 throughout with position
    error growing UNBOUNDED (350px+ and climbing). Anchoring staleness to the
    last real sighting instead caps both the exposure time and the drift.

    ``max_bracket`` bounds a DIFFERENT case: two real detections bracketing a
    gap (obs_lo and obs_hi both present). Interpolating between two real,
    confirmed points is normally safe regardless of gap length - both ends
    are true. It stops being safe once the gap is long enough that the
    subject's real path in between is no longer well approximated by a
    straight line - a turn, a roll, a round trip back to nearly the starting
    position. There is no way to detect that from the two endpoints alone: a
    round trip's average velocity looks identical to "barely moved" (measured
    directly - a 130-frame turn-and-back scored the same near-zero velocity
    mismatch as an 18-frame linear dropout). Frame count is therefore the
    only signal available, but it cannot be a fixed number of frames: under a
    sparse detection cadence (e.g. the Optimized preset's ~10-frame keyframe
    spacing) a routine one-second occlusion and a several-second deliberate
    turn-away can produce the SAME raw span - measured directly, an 18-frame
    real dropout produced brackets up to 30 frames wide purely from cadence
    spacing. `max_bracket` is therefore expressed in OUTPUT FRAMES already
    converted from a fixed TIME budget (seconds) at the call site, so it
    scales with fps/quality instead of being tuned against one preset's
    cadence and breaking on another. Beyond it, this falls back to the same
    near-edge hold and fade as the one-sided case, rather than a confident
    full-span interpolation.
    """
    if not timeline:
        return None

    def _bracket(entries):
        lo = hi = None
        for gi, rec in entries:
            if gi <= g:
                lo = (gi, rec)
            elif hi is None:
                hi = (gi, rec)
                break
        return lo, hi

    # Prefer a bracket made of real detections. A predicted anchor sitting
    # between two real ones only drags the interpolation toward the tracker's
    # lag; the real pair on either side describes the motion better.
    observed = [e for e in timeline if e[1].get("det")]
    obs_lo, obs_hi = _bracket(observed)

    if obs_lo is not None and obs_hi is not None:
        span = float(obs_hi[0] - obs_lo[0])
        # A short dip between two real detections is safe to interpolate
        # across in full: the two endpoints anchor it, and real motion over a
        # fraction of a second is well approximated by a straight line - this
        # is what keeps a brief detector dropout smooth. A LONG dip is not:
        # nothing constrains the subject's actual path in between, and once a
        # real detection eventually resumes, this branch previously bridged
        # however long that gap was with a confident, full-alpha straight
        # line - which is the reported "ghost" defect from a THIRD angle:
        # rather than drifting via extrapolation (the one-sided case above)
        # or lingering past a chunk boundary (the trim above), it glides in a
        # straight line between two real sightings while the subject's actual
        # motion in between - a turn, a roll - is anything but straight.
        #
        # Bounded the same way the one-sided case is bounded: render only
        # within `taper` frames of EITHER real endpoint, using a hold near
        # whichever endpoint is closer (not a blend across the unconstrained
        # middle) with the same quadratic fade. The deep middle of a long
        # gap renders nothing - the original frame - rather than a guess.
        budget = float(max_bracket) if max_bracket else float("inf")
        if span > budget:
            dist_lo = g - obs_lo[0]
            dist_hi = obs_hi[0] - g
            if dist_lo <= dist_hi:
                edge, side = dist_lo, obs_lo
            else:
                edge, side = dist_hi, obs_hi
            if taper > 0 and edge > taper:
                return None
            rec = dict(side[1])
            rec["det"] = False
            if taper > 0:
                rec["alpha"] = float(rec["alpha"] * _hold_fade(edge, taper))
            return rec if rec["alpha"] > 0.02 else None
        t = 0.0 if span <= 0 else (g - obs_lo[0]) / span
        return _geom_lerp(obs_lo[1], obs_hi[1], t)

    if obs_lo is not None:
        # obs_hi is None: this identity has not been seen for REAL since
        # obs_lo, and has not been confirmed again yet (an ongoing gap, not a
        # bracketed dip). taper/fade are computed from obs_lo - the last real
        # sighting - not from whatever the tracker most recently guessed.
        real_dist = g - obs_lo[0]
        eff_taper = taper
        if end_gap is not None and taper > 0 and end_gap <= taper:
            eff_taper = max(taper, real_dist + end_gap)
        if eff_taper > 0 and real_dist > eff_taper:
            return None
        # Still inside the grace window: use the MOST RECENT entry (which may
        # be an extrapolated one, and is typically a better position estimate
        # for these few frames than the stale real observation alone) for
        # placement, but drive alpha from real_dist, not from that entry's own
        # recency - so a fresh extrapolation cannot look "just seen" and stay
        # at full opacity indefinitely.
        #
        # SDOS-075: bounded. The extrapolation is naive constant velocity, so
        # it is a good estimate for a few frames and an increasingly wrong one
        # after that - a face drifting away from the head it belongs to is
        # exactly the reported ghost. Past `hold_after` frames without a real
        # sighting, placement falls back to the LAST CONFIRMED position and
        # stays there while the alpha continues to fade. A face that holds
        # still in the right place reads as a brief freeze; one that slides
        # off the head reads as a ghost. This matters more now that a
        # transient rejection run no longer collapses the grace window
        # (SDOS-075): the face is held for longer, so how it is PLACED while
        # held has to be right.
        lo, _hi_all = _bracket(timeline)
        side = lo if lo is not None else obs_lo
        if (hold_after is not None and hold_after > 0
                and real_dist > float(hold_after)):
            side = obs_lo
        rec = dict(side[1])
        rec["det"] = False
        rec["alpha"] = float(rec["alpha"] * _hold_fade(real_dist, eff_taper))
        return rec if rec["alpha"] > 0.02 else None

    # No real detection anywhere in this timeline yet - never established, or
    # history was trimmed past it. Fall back to whatever is available; this
    # is the pre-existing cold-start path and is unchanged.
    lo, hi = _bracket(timeline)
    if lo is not None and hi is not None:
        span = float(hi[0] - lo[0])
        t = 0.0 if span <= 0 else (g - lo[0]) / span
        return _geom_lerp(lo[1], hi[1], t)
    side = lo if lo is not None else hi
    if side is None:
        return None
    dist = abs(g - side[0])
    if taper > 0 and dist > taper:
        return None
    rec = dict(side[1])
    if dist > 0:
        rec["det"] = False
        rec["alpha"] = float(rec["alpha"] * _hold_fade(dist, taper))
    return rec if rec["alpha"] > 0.02 else None


def _rival_landmarks(records, slot):
    """Landmarks of the faces painted AFTER ``slot`` (i.e. nearer the camera).

    During a kiss or a hug the nearer person's cheek lands inside this face's
    aligned crop. Their chroma is essentially identical, so the skin-confidence
    guard cannot separate them - but their own landmarks can, and they project
    into this crop through the same affine.
    """
    out = []
    me = records.get(slot)
    if me is None:
        return out
    my_area = float(max(1.0, (me["bbox"][2] - me["bbox"][0]) * (me["bbox"][3] - me["bbox"][1])))
    for s2, r2 in records.items():
        if s2 == slot or r2 is None or r2.get("lmk") is None:
            continue
        area2 = float(max(1.0, (r2["bbox"][2] - r2["bbox"][0]) * (r2["bbox"][3] - r2["bbox"][1])))
        _k = (min(slot, s2), max(slot, s2))
        if _k in _FRONT_NOW:              # v11.2.176: the steady front / behind decision of this frame (_front_relations)
            if (not _FRONT_NOW[_k]) if _k[0] == s2 else _FRONT_NOW[_k]:
                continue                  # (this face is the one in front)
        elif area2 <= my_area:
            continue                      # painted before us; not an occluder
        if _bbox_iou(me["bbox"], r2["bbox"]) < 0.06:
            continue
        out.append(r2["lmk"])
    return out


def _session_probe(session):
    feed = {}
    for inp in session.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
        feed[inp.name] = np.zeros(shape, dtype=np.float32)
    session.run(None, feed)

def _warmup(fa, sw):
    for _m in fa.models.values():
        _session_probe(_m.session)
    _session_probe(sw.session)

def _ort_session_options():
    """SessionOptions for every CPU model, or None to leave ORT at its stock defaults.

    This is what _ort_cpu_load_context() below was meant to do and never did: it
    swaps out onnxruntime.InferenceSession, but insightface builds its sessions
    from its own subclass of the ORIGINAL class, so the swap is never reached and
    every model ran on ORT's stock defaults - intra_op_num_threads=0 ("every core
    the machine has") with spin-waiting on. Measured on the real inswapper_128
    under a 2-vCPU quota, one swap call: 2 threads 1.4 s, 4 threads 2.1 s,
    16 threads 3.3 s, 32 threads 5.3 s. These options reach the sessions through
    insightface's own **kwargs (FaceAnalysis(...) and model_zoo.get_model(...)).
    PHOENIX_ORT_TUNE=0 restores the stock behaviour.
    """
    if os.environ.get("PHOENIX_ORT_TUNE", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    try:
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        o.intra_op_num_threads = int(_native_threads)
        o.inter_op_num_threads = 1
        o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        o.enable_mem_pattern = True
        o.enable_cpu_mem_arena = True
        # Idle pool threads sleep instead of spinning, so a stage that is
        # waiting does not burn the CPU quota the running stage needs.
        o.add_session_config_entry("session.intra_op.allow_spinning", "0")
        return o
    except Exception as e:
        logging.warning("ORT session options unavailable (%s) - models use ORT defaults", e)
        return None


def _ort_cpu_load_context():
    """Temporarily tune ORT session construction for CPU-only loading.

    InsightFace constructs its own InferenceSession objects, so the usual
    SessionOptions knob is otherwise inaccessible. We deliberately use
    ORT_ENABLE_EXTENDED during model construction to avoid the very expensive
    full graph-optimization pass observed on CPU Spaces; inference remains
    fully CPU-backed. The patch is restored immediately after model loading.

    NEW (opt-in, off by default): if PHOENIX_ORT_OPTIMIZED_CACHE_DIR is set,
    the graph-optimized model is persisted there on first load, and loaded
    directly from that cached file on subsequent loads - skipping the
    EXTENDED-level optimization pass entirely on cache hits.

    CAVEAT - verify this actually helps on your Space before relying on it:
    a plain HF Space's /tmp (and most of its filesystem) is ephemeral and
    does NOT survive a full Space restart/rebuild - it only persists for
    the lifetime of the running container. This caching only pays off if
    _load() can be triggered more than once within the SAME container
    lifetime (uncommon here, since _fa/_sw are already cached in-process),
    or if PHOENIX_ORT_OPTIMIZED_CACHE_DIR points at your Space's Persistent
    Storage mount (a paid HF feature) rather than /tmp. If neither applies,
    this will build the cache once and never hit it again before the
    container recycles - i.e. no measurable benefit. Test with your actual
    restart pattern before assuming this helps.
    """
    try:
        import onnxruntime as ort
        original = ort.InferenceSession
        level = os.environ.get("PHOENIX_ORT_GRAPH_LEVEL", "extended").strip().lower()
        if level in ("all", "enable_all"):
            return ort, original, False

        cache_dir = os.environ.get("PHOENIX_ORT_OPTIMIZED_CACHE_DIR", "").strip()
        if not cache_dir:
            for _cand in ("/data/phoenix_ort_cache", "/tmp/phoenix_ort_cache"):
                try:
                    os.makedirs(_cand, exist_ok=True)
                    cache_dir = _cand
                    break
                except Exception:
                    continue

        def _make_opts():
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
            opts.intra_op_num_threads = int(_native_threads)
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.enable_mem_pattern = True
            opts.enable_cpu_mem_arena = True
            try:
                opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            except Exception:
                pass
            return opts

        so = _make_opts()

        def _tuned_session(path_or_bytes, sess_options=None, providers=None, provider_options=None, **kwargs):
            opts = sess_options or so
            load_path = path_or_bytes
            cached_path = None

            if cache_dir and isinstance(path_or_bytes, str):
                os.makedirs(cache_dir, exist_ok=True)
                base = os.path.basename(path_or_bytes)
                cached_path = os.path.join(cache_dir, f"optimized_{base}")
                if os.path.isfile(cached_path):
                    # Cache hit: load the already-optimized graph directly,
                    # skip re-running EXTENDED optimization on it.
                    load_path = cached_path
                    opts = ort.SessionOptions()
                    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                    opts.intra_op_num_threads = int(_native_threads)
                    opts.inter_op_num_threads = 1
                    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                    opts.enable_mem_pattern = True
                    opts.enable_cpu_mem_arena = True
                elif sess_options is None:
                    # Cache miss: run the normal optimization pass, but also
                    # write the result out for next time.
                    opts = _make_opts()
                    opts.optimized_model_filepath = cached_path

            return original(load_path, opts, providers=providers, provider_options=provider_options, **kwargs)

        ort.InferenceSession = _tuned_session
        return ort, original, True
    except Exception as e:
        logging.debug("ORT CPU session tuning unavailable: %s", e)
        return None, None, False

def _load(prefer_gpu=None):
    global _fa, _sw, _ov_active
    if prefer_gpu is None:
        prefer_gpu = (_device_pref[0] == "gpu")
    use_gpu = bool(prefer_gpu) and _cuda_available()
    target = "gpu" if use_gpu else "cpu"
    if _fa is not None and _loaded_device[0] == target:
        return

    from insightface.app import FaceAnalysis
    import insightface
    from huggingface_hub import hf_hub_download
    try:
        from config import FACE_MODEL_NAME, DET_SIZE, DET_SIZE_BALANCED, DET_SIZE_BEST
    except Exception:
        FACE_MODEL_NAME, DET_SIZE, DET_SIZE_BALANCED, DET_SIZE_BEST = "buffalo_l", (640,640), (512,512), (640,640)
    _ort_mod, _ort_original, _ort_patched = _ort_cpu_load_context() if not use_gpu else (None, None, False)
    _load_t0 = time.perf_counter()

    _fa = None
    _sw = None
    _loaded_device[0] = None

    prov = _get_providers(prefer_gpu=use_gpu)
    ctx_id = 0 if use_gpu else -1

    def _mk_fa(p, ctx, modules=None):
        mods = modules or ["detection", "recognition", "landmark_2d_106", "genderage"]
        _kw = {}
        if not use_gpu:
            _so = _ort_session_options()
            if _so is not None:
                _kw["sess_options"] = _so
        fa = FaceAnalysis(
            name=FACE_MODEL_NAME,
            providers=p,
            allowed_modules=mods,
            **_kw,
        )
        # v11: lower the detector acceptance threshold. Profile and distant
        # faces routinely score 0.3-0.5 with RetinaFace; at the 0.5 default they
        # are simply not returned, and "no detection" was the trigger for every
        # revert-to-original path. Accepting them and letting the tracker's
        # identity gating decide is strictly better -- a weak detection that the
        # tracker rejects costs nothing, a missed detection costs a visible
        # flash of the original face.
        try:
            det_size = DET_SIZE
            try:
                # CPU speed path: use the configured compact detector input.
                if not use_gpu and os.environ.get("PHOENIX_DET_SIZE", "").strip():
                    n = int(os.environ["PHOENIX_DET_SIZE"].split(",")[0])
                    det_size = (n, n)
            except Exception:
                pass
            fa.prepare(ctx_id=ctx, det_size=det_size, det_thresh=DET_THRESH)
            # Worth stating in the log: this is the resolution the detector
            # ACTUALLY sees, and it is the lever that decides whether a small
            # or distant face is findable at all. PHOENIX_DET_SIZE overrides it.
            logging.info("detector input %dx%d · det_thresh=%.2f%s",
                         det_size[0], det_size[1], float(DET_THRESH),
                         " (PHOENIX_DET_SIZE override)"
                         if os.environ.get("PHOENIX_DET_SIZE", "").strip() else "")
        except TypeError:
            fa.prepare(ctx_id=ctx, det_size=DET_SIZE)
            try:
                fa.det_model.det_thresh = float(DET_THRESH)
            except Exception:
                pass
        return fa

    try:
        _fa = _mk_fa(prov, ctx_id)
    except Exception as e:
        logging.warning("FaceAnalysis with genderage failed: %s — retrying without it", e)
        try:
            _fa = _mk_fa(prov, ctx_id, ["detection", "recognition", "landmark_2d_106"])
        except Exception as e2:
            if FACE_MODEL_NAME != "buffalo_l":
                logging.warning("%s load failed: %s — retrying buffalo_l", FACE_MODEL_NAME, e2)
                FACE_MODEL_NAME = "buffalo_l"
                _fa = _mk_fa(prov, ctx_id)
            else:
                logging.warning(f"FaceAnalysis load failed ({prov}): {e2} — falling back to CPU")
                prov = ["CPUExecutionProvider"]
                use_gpu = False
                target = "cpu"
                _fa = _mk_fa(prov, -1)
    # v11.2.212 (SDOS-212): keep the gender model's own score on each face (the gender gate reads how sure it is)
    try:
        if _E._install_gender_score(_fa):
            logging.info("gender model: its score kept on each face (gender gate, SDOS-212)")
    except Exception as _ge:
        logging.debug("gender score not installed: %s", _ge)
    # v11.2.213 (SDOS-213): the head's turn (3D-landmark model of the same pack): a head turned beyond what the swap can draw
    try:
        if _E.turn_model_load(_fa):
            logging.info("turn model loaded: a head turned beyond what the swap can draw gives way to its own face (SDOS-213)")
        else:
            logging.warning("turn model (1k3d68.onnx) not found in the face model pack - heads turned far away are painted as in 11.2.212")
    except Exception as _te:
        logging.debug("turn model not loaded: %s", _te)

    # THE weights are not a pinned dependency. Everything else this build runs
    # on is frozen in requirements.txt; inswapper_128.onnx is fetched from
    # community mirrors at RUNTIME, and those get removed, gated or
    # rate-limited without notice. That makes this the one part of the stack
    # that can change underneath byte-identical code - which is the exact
    # shape of "the same version worked last week and returns the original
    # face today". Treat it accordingly: cache it somewhere that survives, and
    # never let a failure here pass quietly.
    _fp32 = [
        ("deepinsight/inswapper", "inswapper_128.onnx"),
        ("ezioruan/inswapper_128.onnx", "inswapper_128.onnx"),
        ("Devia/inswapper_128", "inswapper_128.onnx"),
        ("hexgrad/inswapper", "inswapper_128.onnx"),
        ("netrunner-exe/Insight-Swap-models", "inswapper_128.onnx"),
    ]
    # /tmp is wiped on every Space restart, so the old cache_dir re-downloaded
    # the weights on every cold start and re-rolled the dice against whichever
    # mirrors still exist that morning. /data persists. One successful download
    # then survives the mirrors themselves disappearing.
    _cache_dir = "/tmp/models"
    for _cand in (os.environ.get("PHOENIX_MODEL_CACHE", "").strip(),
                  "/data/models"):
        if not _cand:
            continue
        try:
            os.makedirs(_cand, exist_ok=True)
            if os.access(_cand, os.W_OK):
                _cache_dir = _cand
                break
        except Exception:
            pass
    mp_ = None
    _dl_errors = []
    # v11.2.228 (SDOS-228): three rounds over the mirrors, 20 s apart. A restarted Space (an update restarts it) downloads these weights at its
    # first job; several Spaces doing it together, or a mirror rate-limiting or briefly down, made every mirror fail at once and the job was
    # refused ("Model load failed") although a minute later the same download works.
    for _round in range(3):
        for repo, fn in _fp32:
            try:
                mp_ = hf_hub_download(repo, fn, cache_dir=_cache_dir)
                break
            except Exception as _e:
                _dl_errors.append(f"round {_round + 1} {repo}: {type(_e).__name__}: {_e}")
        if mp_ is not None:
            break
        if _round < 2:
            logging.warning("inswapper_128.onnx: no mirror answered (round %d of 3) - trying again in 20 s", _round + 1)
            time.sleep(20)
    if mp_ is None:
        raise RuntimeError(
            "Could not download inswapper_128.onnx from any mirror (3 rounds) - the face "
            "swapper cannot run. Tried:\n  " + "\n  ".join(_dl_errors[-10:]))
    # A truncated download is worse than a failed one: it leaves a file that
    # get_model() may accept and then produce nothing from. The real weights
    # are ~529 MB; anything under 100 MB is not them.
    try:
        _sz = os.path.getsize(mp_)
        if _sz < 100 * 1024 * 1024:
            raise RuntimeError(
                f"inswapper_128.onnx at {mp_} is only {_sz/1048576:.1f} MB - "
                "the download is truncated or the mirror served an error page. "
                "Delete that cache directory and restart to re-fetch it.")
    except OSError:
        pass

    try:
        _sw_kw = {}
        if not use_gpu:
            _so = _ort_session_options()
            if _so is not None:
                _sw_kw["sess_options"] = _so
        _sw = insightface.model_zoo.get_model(mp_, providers=prov, **_sw_kw)
        if use_gpu:
            try:
                _warmup(_fa, _sw)
            except Exception:
                pass
    except Exception as e:
        logging.warning(f"Swapper GPU load failed: {e} — CPU fallback")
        prov = ["CPUExecutionProvider"]
        use_gpu = False
        target = "cpu"
        _fa = _mk_fa(prov, -1)
        _so2 = _ort_session_options()
        _sw = insightface.model_zoo.get_model(mp_, providers=prov, **({"sess_options": _so2} if _so2 is not None else {}))

    # insightface.model_zoo.get_model() returns None for a file it cannot
    # route, rather than raising. Without this check that None was carried all
    # the way to the compositor, which quietly became None too, and every
    # frame then fell through the swap loop untouched - a whole video of the
    # original face, reported as "Done". Never again: no swapper, no job.
    if _sw is None:
        raise RuntimeError(
            f"insightface could not load the swapper from {mp_} - get_model() "
            "returned None. The file is present but is not a usable "
            "inswapper_128.onnx (wrong file, corrupt download, or an "
            "insightface version that no longer recognises it).")

    if _ort_patched and _ort_mod is not None:
        try:
            _ort_mod.InferenceSession = _ort_original
        except Exception:
            pass
    try:
        _live = _sw.session.get_providers()
        _ov_active = "OpenVINOExecutionProvider" in str(_live)
        logging.info(f"Models ready on {target} · providers={_live}")
    except Exception:
        _ov_active = False
    if target == "cpu":
        # What the sessions REALLY run with, read back from ORT itself, so the
        # log can be checked against the Space's CPU allowance at a glance.
        try:
            _real = []
            for _nm, _m in (("swap", _sw), ("detect", _fa.models.get("detection"))):
                _o = _m.session.get_session_options()
                _real.append("%s intra=%s inter=%s" % (_nm, _o.intra_op_num_threads, _o.inter_op_num_threads))
            _real = " · ".join(_real)
        except Exception:
            _real = "session options not readable"
        logging.info("CPU budget: allowed=%d of %d visible cores · model threads=%d · ORT tuning %s · %s · load %.1fs",
                     _cpu_n, os.cpu_count() or 0, _native_threads,
                     "off (PHOENIX_ORT_TUNE=0)" if _ort_session_options() is None else "on", _real,
                     time.perf_counter() - _load_t0)

    try:
        _occ_net_prepare()
    except Exception as e:
        logging.warning("occlusion net not prepared: %s", e)
    _loaded_device[0] = target


def _occ_net_prepare():
    """Download (once) and load the occlusion net (SDOS-091). Never raises; without it the job runs as v11.2.90."""
    if _E._OCCNET.get("sess") is not None or float(_E._P.get("occ_net", 0.0) or 0.0) <= 0.0:
        return
    import hashlib, urllib.request
    try:
        import config as _cfg
        url = getattr(_cfg, "OCC_NET_URL", "")
        want = getattr(_cfg, "OCC_NET_SHA256", "")
        nbytes = int(getattr(_cfg, "OCC_NET_BYTES", 0) or 0)
    except Exception:
        url, want, nbytes = "", "", 0
    if not url:
        logging.warning("occlusion net: no URL configured - mouth/chin occlusion off")
        return
    dirs = [os.environ.get("PHOENIX_MODEL_DIR", ""), "/data/phoenix_models", os.path.expanduser("~/.phoenix_models"), "/tmp/phoenix_models"]
    path = None
    for d in [x for x in dirs if x]:
        try:
            os.makedirs(d, exist_ok=True)
            if os.access(d, os.W_OK):
                path = os.path.join(d, os.path.basename(url))
                break
        except Exception:
            continue
    if path is None:
        logging.warning("occlusion net: no writable model folder - mouth/chin occlusion off")
        return

    def _ok(fp):
        try:
            if nbytes and os.path.getsize(fp) != nbytes:
                return False
            h = hashlib.sha256()
            with open(fp, "rb") as f:
                for blk in iter(lambda: f.read(1 << 20), b""):
                    h.update(blk)
            return (not want) or h.hexdigest() == want
        except Exception:
            return False
    t0 = time.perf_counter()
    if not (os.path.isfile(path) and _ok(path)):
        tmp = path + ".part"
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            if not _ok(tmp):
                raise RuntimeError("downloaded file failed its size/sha256 check")
            os.replace(tmp, path)
        except Exception as e:
            try:
                os.remove(tmp)
            except Exception:
                pass
            logging.warning("occlusion net download failed (%s) - mouth/chin occlusion off for this run", e)
            return
    if _E.occ_net_load(path, threads=_native_threads):
        logging.info("occlusion net ready: %s (%.0f MB) · %.1fs", os.path.basename(path), os.path.getsize(path) / 1e6, time.perf_counter() - t0)
    else:
        logging.warning("occlusion net could not be loaded (%s) - mouth/chin occlusion off", _E._OCCNET.get("error"))


# "GPEN (fast restore)" (SDOS-092): GPEN-BFR-256, a face restorer about 10x cheaper than GFPGAN on CPU.
# It takes the arcface-128 layout the swapper already produces (FaceFusion runs it on the same template), so the
# swapped crop goes in directly at 256: no second face detector, no parsing net, no paste of its own.
_GPEN = {"sess": None, "failed": False, "error": None, "calls": 0, "ms": 0.0, "fallback_logged": False}
_GPEN_LOCK = threading.Lock()


def _is_gpen(name):
    """GPEN, and CodeFormer (which never loaded: GFPGANer has no CodeFormer arch) now runs GPEN."""
    s = str(name or "").strip().lower()
    return s.startswith("gpen") or s == "codeformer"


def _gpen_session():
    """Download (once, at the first job that asks for it) and load GPEN-BFR-256. Never raises; None = unavailable."""
    if _GPEN["sess"] is not None or _GPEN["failed"]:
        return _GPEN["sess"]
    with _GPEN_LOCK:
        if _GPEN["sess"] is not None or _GPEN["failed"]:
            return _GPEN["sess"]
        import urllib.request
        t0 = time.perf_counter()
        try:
            import config as _cfg
            url = getattr(_cfg, "GPEN_URL", "")
            want = getattr(_cfg, "GPEN_SHA256", "")
            nbytes = int(getattr(_cfg, "GPEN_BYTES", 0) or 0)
            if not url:
                raise RuntimeError("no GPEN_URL in config.py")
            path = None
            for d in [x for x in (os.environ.get("PHOENIX_MODEL_DIR", ""), "/data/phoenix_models",
                                  os.path.expanduser("~/.phoenix_models"), "/tmp/phoenix_models") if x]:
                try:
                    os.makedirs(d, exist_ok=True)
                    if os.access(d, os.W_OK):
                        path = os.path.join(d, os.path.basename(url))
                        break
                except Exception:
                    continue
            if path is None:
                raise RuntimeError("no writable model folder")

            def _ok(fp):
                try:
                    if nbytes and os.path.getsize(fp) != nbytes:
                        return False
                    h = hashlib.sha256()
                    with open(fp, "rb") as f:
                        for blk in iter(lambda: f.read(1 << 20), b""):
                            h.update(blk)
                    return (not want) or h.hexdigest() == want
                except Exception:
                    return False
            if not (os.path.isfile(path) and _ok(path)):
                tmp = path + ".part"
                try:
                    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                        shutil.copyfileobj(r, f, 1 << 20)
                    if not _ok(tmp):
                        raise RuntimeError("downloaded file failed its size/sha256 check")
                    os.replace(tmp, path)
                finally:
                    if os.path.exists(tmp):
                        try:
                            os.remove(tmp)
                        except Exception:
                            pass
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, int(_native_threads))
            so.inter_op_num_threads = 1
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
            so.log_severity_level = 3    # this export prints a few hundred harmless "initializer in graph inputs" warnings
            sess = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
            shp = sess.get_inputs()[0].shape
            if len(shp) != 4 or int(shp[1]) != 3 or int(shp[2]) != 256 or int(shp[3]) != 256:
                raise RuntimeError("unexpected input shape %s" % (shp,))
            _GPEN["sess"] = sess
            logging.info("GPEN restorer ready: %s (%.0f MB) · %.1fs", os.path.basename(path),
                         os.path.getsize(path) / 1e6, time.perf_counter() - t0)
        except Exception as e:
            _GPEN["failed"] = True
            _GPEN["error"] = "%s: %s" % (type(e).__name__, e)
            logging.warning("GPEN restorer unavailable (%s) - faces get Cinematic instead", _GPEN["error"])
        return _GPEN["sess"]


def _lap_energy(gray):
    """Mean squared Laplacian of the central face (the part of a 256 crop that is face in every pose)."""
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    n = gray.shape[0]
    a, b = int(n * 0.22), int(n * 0.80)
    return float((lap[a:b, a:b] ** 2).mean())


def _gpen_restore(crop, target=None, prev_detail=None, prev_blend=None):
    """Restore one swapped arcface-128 crop. Returns (256x256 BGR crop, detail layer), (the crop itself, None) when
    the footage leaves nothing to restore, or (None, None) when GPEN is unavailable.

    Three things keep it from looking pasted on:
      * mixed with the plain 2x upscale (ENHANCE_GPEN["blend"]) - a GAN restorer at full strength looks plastic;
      * no sharper than the footage: with the face as filmed (``target``, same crop) the mix is lowered until the
        face's fine detail is at most ENHANCE_GPEN["sharp_cap"] x the footage's (a soft or motion-blurred shot gets
        little restoration, a sharp one the full blend);
      * steady detail: the restorer invents pores and lashes anew on every swap, so the detail layer (restored minus
        upscale) is mixed with the previous swap's of the same face (``prev_detail``, ENHANCE_GPEN["steady"]).
    """
    sess = _gpen_session()
    if sess is None or crop is None or getattr(crop, "ndim", 0) != 3:
        return None, None, None
    try:
        import config as _cfg
        _ge = getattr(_cfg, "ENHANCE_GPEN", {}) or {}
    except Exception:
        _ge = {}
    blend = min(1.0, max(0.0, float(_ge.get("blend", 0.6))))
    cap = float(_ge.get("sharp_cap", 2.0))
    steady = min(0.9, max(0.0, float(_ge.get("steady", 0.5))))
    t0 = time.perf_counter()
    up = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_CUBIC)
    tg_e = None
    if target is not None and cap > 0.0 and getattr(target, "ndim", 0) == 3:
        try:
            tg_e = _lap_energy(cv2.cvtColor(cv2.resize(target, (256, 256), interpolation=cv2.INTER_CUBIC),
                                            cv2.COLOR_BGR2GRAY).astype(np.float32))
            up_e = _lap_energy(cv2.cvtColor(up, cv2.COLOR_BGR2GRAY).astype(np.float32))
            if tg_e * cap <= up_e * 1.05:
                # the footage is no sharper than the swap already is: nothing to restore, skip the network.
                # v11.2.240 (SDOS-240): the 256 upscale, not the 128 crop - a skipped frame used to come back at half
                # the size of its neighbours, so the paste's sharpness stepped down and up again on single frames.
                with _GPEN_LOCK:
                    _GPEN["skipped"] = _GPEN.get("skipped", 0) + 1
                    # v11.2.247: a skipped frame belongs in the record too, as -1. Without it the
                    # sequence held only the frames that WERE restored, so a face alternating
                    # between restored and not restored read as perfectly steady.
                    _GPEN.setdefault("seq", []).append(-1.0)
                # v11.2.242 (SDOS-242): give back the strength this face HAD, not 0.0. 11.2.240 returned 0.0 here, the
                # caller stored it (0.0 is not None), and the next frames then eased up from zero instead of carrying on
                # - so each skipped frame dragged a run of frames after it down. That is the opposite of what the skip
                # was meant to do, and it lowers how much every face is restored, which is softness, not steadiness.
                return (up if bool(int(os.environ.get("PHOENIX_GPEN_SKIP_UP", "1"))) else crop.copy()), None, prev_blend
        except Exception:
            tg_e = None
    x = up[:, :, ::-1].astype(np.float32) * (2.0 / 255.0) - 1.0
    x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
    y = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]
    y = (np.clip(y, -1.0, 1.0).transpose(1, 2, 0)[:, :, ::-1] + 1.0) * 127.5
    upf = up.astype(np.float32)
    detail = y - upf
    if prev_detail is not None and getattr(prev_detail, "shape", None) == detail.shape and steady > 0.0:
        detail = detail * (1.0 - steady) + prev_detail * steady
    if tg_e is not None:
        try:
            allow = max(tg_e * cap, _lap_energy(cv2.cvtColor(up, cv2.COLOR_BGR2GRAY).astype(np.float32)))
            b = blend
            for _ in range(6):
                cand = np.clip(upf + detail * b, 0, 255)
                if _lap_energy(cv2.cvtColor(cand.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)) <= allow:
                    break
                b *= 0.7
            else:
                b = 0.0
            blend = b
        except Exception:
            pass
    # v11.2.240 (SDOS-240): the search above re-runs every frame and lands on one of its geometric steps (0.6, 0.42,
    # 0.294, 0.206, ...). Measured on an open-mouth clip, it ALTERNATED between two steps on consecutive frames
    # (0.294, 0.42, 0.294, 0.42, ... mean jump 0.028, worst 0.126 of a 0.6 scale) - the amount of invented skin detail
    # stepping up and down with no change in the footage. The detail layer was already carried between frames; the
    # amount of it was not. Eased from the frame before, the footage can still take it down, only not in one frame.
    _bw = float(_ge.get("blend_ema", 0.6))
    if prev_blend is not None and 0.0 < _bw < 1.0:
        try:
            blend = float(prev_blend) * _bw + float(blend) * (1.0 - _bw)
        except Exception:
            pass
    out = upf + detail * blend
    with _GPEN_LOCK:
        if os.environ.get("BENCH_GPEN"):          # a record of the per-frame amount, for the measurement only
            _GPEN.setdefault("seq", []).append(round(float(blend), 4))
        _GPEN["blend_sum"] = _GPEN.get("blend_sum", 0.0) + blend
        _GPEN["calls"] += 1
        _GPEN["ms"] += (time.perf_counter() - t0) * 1000.0
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), detail, float(blend)

# Face Enhancers
_enhancers = {}
_enh_failed = set()

def _ensure_tv_shim():
    import sys
    if 'torchvision.transforms.functional_tensor' not in sys.modules:
        try:
            import torchvision.transforms.functional as _tvf
            import types
            _shim = types.ModuleType('torchvision.transforms.functional_tensor')
            _shim.rgb_to_grayscale = _tvf.rgb_to_grayscale
            sys.modules['torchvision.transforms.functional_tensor'] = _shim
        except Exception:
            pass



class ModelRegistry:
    """Thread-safe model holder (audit NSDOS-004)."""
    def __init__(self):
        self._lock = threading.RLock()
        self.face_analysis = None
        self.swapper = None
        self.device = None  # "gpu" | "cpu"

    def get(self, prefer_gpu=False):
        global _fa, _sw, _loaded_device, _ov_active
        with self._lock:
            target = "gpu" if (prefer_gpu and _cuda_available()) else "cpu"
            if (
                self.face_analysis is not None
                and self.swapper is not None
                and self.device == target
            ):
                _fa, _sw = self.face_analysis, self.swapper
                _loaded_device[0] = self.device
                return self.face_analysis, self.swapper
            # Load via existing _load path under registry lock
            _load(prefer_gpu=(target == "gpu"))
            # Caching a None swapper here is how a single bad load became a
            # permanent one: the cache test above only asks whether the fields
            # are set, so a null swapper stored once was handed out for the
            # life of the container without ever retrying the download.
            if _fa is None or _sw is None:
                self.face_analysis = self.swapper = self.device = None
                raise RuntimeError(
                    "Face models did not load (analysis=%s, swapper=%s)"
                    % ("ok" if _fa is not None else "MISSING",
                       "ok" if _sw is not None else "MISSING"))
            self.face_analysis, self.swapper = _fa, _sw
            self.device = _loaded_device[0] or target
            return self.face_analysis, self.swapper


MODELS = ModelRegistry()


def _load_gfpgan():
    if "GFPGAN" in _enhancers: return _enhancers["GFPGAN"]
    if "GFPGAN" in _enh_failed: return None
    try:
        _ensure_tv_shim()
        from gfpgan import GFPGANer
        from huggingface_hub import hf_hub_download
        wp = None
        for repo, fn in [("leonelhs/gfpgan","GFPGANv1.4.pth"), ("gmk123/GFPGAN","GFPGANv1.4.pth")]:
            try:
                wp = hf_hub_download(repo, fn, cache_dir="/tmp/models")
                break
            except Exception:
                pass
        if not wp:
            _enh_failed.add("GFPGAN")
            return None
        model = GFPGANer(model_path=wp, upscale=1, arch='clean', channel_multiplier=2, bg_upsampler=None)
        _enhancers["GFPGAN"] = model
        logging.info("GFPGAN loaded")
        return model
    except Exception as e:
        logging.warning(f"GFPGAN load failed: {e}")
        _enh_failed.add("GFPGAN")
        return None

def _load_realesrgan():
    if "Real-ESRGAN (face)" in _enhancers: return _enhancers["Real-ESRGAN (face)"]
    if "Real-ESRGAN (face)" in _enh_failed: return None
    try:
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer
        from huggingface_hub import hf_hub_download
        wp = None
        for repo, fn in [
            ("ai-forever/Real-ESRGAN", "RealESRGAN_x2.pth"),
            ("ai-forever/Real-ESRGAN", "RealESRGAN_x4.pth"),
        ]:
            try:
                wp = hf_hub_download(repo, fn, cache_dir="/tmp/models")
                break
            except Exception:
                pass
        if not wp:
            _enh_failed.add("Real-ESRGAN (face)")
            return None
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2)
        upsampler = RealESRGANer(scale=2, model_path=wp, model=model, tile=0, tile_pad=10, pre_pad=0, half=False)
        _enhancers["Real-ESRGAN (face)"] = upsampler
        logging.info("Real-ESRGAN loaded")
        return upsampler
    except Exception as e:
        logging.warning(f"Real-ESRGAN load failed: {e}")
        _enh_failed.add("Real-ESRGAN (face)")
        return None

def _load_codeformer():
    if "CodeFormer" in _enhancers: return _enhancers["CodeFormer"]
    if "CodeFormer" in _enh_failed: return None
    try:
        from gfpgan import GFPGANer
        from huggingface_hub import hf_hub_download
        wp = None
        for repo, fn in [
            ("sczhou/CodeFormer", "codeformer.pth"),
            ("leonelhs/codeformer", "codeformer.pth"),
            ("gmk123/CodeFormer", "codeformer.pth"),
        ]:
            try:
                wp = hf_hub_download(repo_id=repo, filename=fn)
                if wp: break
            except Exception: continue
        if not wp:
            _enh_failed.add("CodeFormer")
            return None
        try:
            model = GFPGANer(model_path=wp, upscale=1, arch="CodeFormer", channel_multiplier=2, bg_upsampler=None)
        except TypeError:
            model = GFPGANer(model_path=wp, upscale=1, arch="clean", channel_multiplier=2, bg_upsampler=None)
        _enhancers["CodeFormer"] = model
        logging.info("CodeFormer loaded from %s", wp)
        return model
    except Exception as e:
        logging.warning("CodeFormer load failed: %s", e)
        _enh_failed.add("CodeFormer")
        return None


def _get_enhancer(name):
    if not name or name == "None": return None
    if name == "GFPGAN": return _load_gfpgan()
    if name == "Real-ESRGAN (face)": return _load_realesrgan()
    if name == "CodeFormer": return _load_codeformer()
    return None


def _is_soft_polish(name):
    if not name: return False
    s = str(name).lower()
    return ("soft polish" in s or "cinematic" in s
            or s in ("bilateral smooth", "mild sharpen", "detail boost")
            or s.startswith("soft"))


def _unsharp_luma(bgr, amount=0.55, radius=1.4, threshold=2):
    """Unsharp mask applied to luma only.

    Sharpening all three BGR channels independently amplifies chroma noise and
    produces coloured fringes on skin. Working in YCrCb and touching only Y
    keeps edge crispness without shifting skin tone.
    """
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y = ycc[:, :, 0].astype(np.float32)
    blur = cv2.GaussianBlur(y, (0, 0), radius)
    diff = y - blur
    # Soft noise gate, not a hard cutoff. A binary "abs(diff) < threshold ->
    # 0" step is discontinuous: a pixel whose true edge strength sits near
    # that boundary gets fully toggled on/off as ordinary frame-to-frame
    # compression noise nudges it across the line - each frame independently,
    # since this runs per-frame with no memory of the previous one. Measured
    # that toggling amplifying realistic frame-to-frame noise by ~1.6x on real
    # footage - visible as shimmer on skin texture even with the enhancer
    # itself fully brightness-neutral. Ramping gain from 0 at `threshold` to 1
    # at `2*threshold` keeps the same noise-suppression intent (small diffs
    # still end up near-zero) without a hard edge for noise to straddle.
    mag = np.abs(diff)
    gate = np.clip((mag - threshold) / max(threshold, 1e-6), 0.0, 1.0)
    diff = diff * gate
    ycc[:, :, 0] = np.clip(y + amount * diff, 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def _fixed_contrast_lut(strength=0.07):
    """Deterministic S-curve LUT for the 'clarity' lift.

    Deliberately not CLAHE: CLAHE rebuilds a histogram per tile per frame, so
    near-identical consecutive frames get slightly different mappings, which
    reads as brightness pulsing on video. A fixed LUT always maps a given
    input value to the same output.

    Strength is kept low on purpose — see _local_contrast for why large
    luminance shifts are dangerous here.
    """
    x = np.arange(256, dtype=np.float32) / 255.0
    s = x - strength * np.sin(2.0 * np.pi * x)
    return np.clip(s * 255.0, 0, 255).astype(np.uint8)


_CONTRAST_LUT = None


def _local_contrast(bgr, clip=None, grid=None):
    """Brightness-preserving midtone contrast on L only.

    Critical for video: the enhancer runs only on frames where a swap actually
    happened, so with any frame-skip > 1 enhanced and unenhanced frames
    alternate. If enhancement changes mean luminance, that alternation shows up
    as the face pulsing brighter/darker several times a second. Rescaling L
    back to its original mean makes an enhanced frame photometrically
    interchangeable with an unenhanced one — contrast is redistributed, overall
    exposure is not touched.

    `clip`/`grid` are accepted and ignored (retained so existing CLAHE-era call
    sites keep working).
    """
    global _CONTRAST_LUT
    if _CONTRAST_LUT is None:
        _CONTRAST_LUT = _fixed_contrast_lut()
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l = lab[:, :, 0]
    before = float(l.mean())
    curved = cv2.LUT(l, _CONTRAST_LUT).astype(np.float32)
    after = float(curved.mean())
    if after > 1.0:
        curved *= (before / after)          # restore original mean luminance
    lab[:, :, 0] = np.clip(curved, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _cinematic_subtle(frame):
    """"Cinematic" since v11.2.91 (SDOS-091): three light touches, no smoothing filter, no sharpening.

      1. a soft glow on the lit parts of the skin: a screen blend with a blurred copy, weighted by how
         bright each pixel already is, so highlights get a gentle sheen and shadows are untouched;
      2. a gentle HDR: the large-scale light is compressed by 12 % toward its mean and the fine detail is
         lifted by 12 %, so shadows open a little and highlights calm a little without halos;
      3. vibrance: colour is lifted where it is muted and left alone where it is already strong
         (+12 % at most), so lips and eyes gain a little life and skin does not turn orange.
    The old version (bilateral filter + CLAHE + unsharp mask) is what made faces look waxy and over-crisp,
    and the bilateral filter was its slowest part. Strengths: ENHANCE_CINEMATIC in config.py."""
    try:
        cfg = __import__("config")
        k = dict(getattr(cfg, "ENHANCE_CINEMATIC", {}) or {})
    except Exception:
        k = {}
    glow = float(k.get("glow", 0.18)); hdr = float(k.get("hdr", 0.12)); vib = float(k.get("vibrance", 0.12))
    h, w = frame.shape[:2]
    n = float(min(h, w))
    sw, sh = max(8, w // 4), max(8, h // 4)            # the wide blurs are computed at quarter size (they are smooth anyway)

    def wide_blur(img, sigma):
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), max(0.6, sigma / 4.0))
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)       # 8-bit: L 0..255, a/b centred on 128
    L = lab[:, :, 0].astype(np.float32)
    if glow > 0:
        # screen blend of the luminance with a blurred copy, weighted by brightness: a sheen on lit skin only
        Lb = wide_blur(L, n * 0.025)
        screen = 255.0 - (255.0 - L) * (255.0 - Lb) * (1.0 / 255.0)
        L = L + (screen - L) * (glow * np.clip((L * (1.0 / 255.0) - 0.35) * 2.0, 0.0, 1.0))
    if hdr > 0:
        base = wide_blur(L, n * 0.08)
        m = float(base.mean())
        L = m + (base - m) * (1.0 - hdr) + (L - base) * (1.0 + hdr)
    lab[:, :, 0] = np.clip(L + 0.5, 0, 255).astype(np.uint8)
    if vib > 0:
        a = lab[:, :, 1].astype(np.float32) - 128.0
        b = lab[:, :, 2].astype(np.float32) - 128.0
        gain = 1.0 + vib * np.clip(1.0 - np.sqrt(a * a + b * b) * (1.0 / 80.0), 0.0, 1.0)
        lab[:, :, 1] = np.clip(a * gain + 128.5, 0, 255).astype(np.uint8)
        lab[:, :, 2] = np.clip(b * gain + 128.5, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _soft_polish(frame, mode="Soft polish (fast)"):
    """CPU-local enhancement family.

    Previously this ignored `mode` entirely and always ran the same bilateral
    filter — meaning 'Mild sharpen' and 'Detail boost' actually SOFTENED the
    image, and every option in this family looked identical. Each mode now
    does what its label says.
    """
    if frame is None or frame.size < 100: return frame
    s = str(mode or "").lower()
    try:
        h, w = frame.shape[:2]
        small = min(h, w) < 220
        d = 5 if small else 7

        if "cinematic" in s:
            return _cinematic_subtle(frame)

        if "mild sharpen" in s:
            return _unsharp_luma(frame, amount=0.45, radius=1.2, threshold=3)

        if "detail boost" in s:
            out = _unsharp_luma(frame, amount=0.75, radius=1.6, threshold=2)
            return _local_contrast(out, clip=1.2, grid=8)

        # "Bilateral smooth" and "Soft polish (fast)" — original behaviour.
        return cv2.bilateralFilter(frame, d=d, sigmaColor=22, sigmaSpace=22)
    except Exception:
        return frame


def _enhance(frame, enhancer_name="GFPGAN"):
    if not enhancer_name or enhancer_name == "None": return frame
    if _is_soft_polish(enhancer_name): return _soft_polish(frame, enhancer_name)
    model = _get_enhancer(enhancer_name)
    if model is None: return _soft_polish(frame, "Soft polish (fast)")
    try:
        if enhancer_name in ("GFPGAN", "CodeFormer"):
            try:
                _, _, out = model.enhance(frame, has_aligned=False, only_center_face=False, paste_back=True, weight=0.7)
            except TypeError:
                _, _, out = model.enhance(frame, has_aligned=False, only_center_face=False, paste_back=True, weight=0.5)
            return out if out is not None else frame
        if enhancer_name == "Real-ESRGAN (face)":
            out, _ = model.enhance(frame, outscale=1)
            if out is None: return frame
            if out.shape[:2] != frame.shape[:2]:
                out = cv2.resize(out, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_AREA)
            return out
        return frame
    except Exception:
        return _soft_polish(frame, "Soft polish (fast)")


def _color_match_fast(swapped, original, bbox):
    x1,y1,x2,y2 = [max(0,int(v)) for v in bbox]
    x2,y2 = min(swapped.shape[1],x2), min(swapped.shape[0],y2)
    if x2<=x1 or y2<=y1: return swapped
    sw, og = swapped[y1:y2,x1:x2], original[y1:y2,x1:x2]
    if sw.size < 100 or og.size < 100: return swapped
    ms, mo = cv2.mean(sw), cv2.mean(og)
    if max(abs(ms[0]-mo[0]), abs(ms[1]-mo[1]), abs(ms[2]-mo[2])) < 3.0:
        return swapped
    s = cv2.cvtColor(sw, cv2.COLOR_BGR2LAB).astype(np.float32)
    o = cv2.cvtColor(og, cv2.COLOR_BGR2LAB)
    sm, ss = cv2.meanStdDev(s)
    om, osd = cv2.meanStdDev(o)
    # v11 FIX. This line used to read ``* 0.20``, which multiplied every pixel's
    # DEVIATION FROM THE MEAN by 0.2 — i.e. it crushed face contrast to a fifth
    # and pulled the whole crop to the bbox mean. On a side turn the bbox mean is
    # mostly hair/neck/background, so the face collapsed into a flat brown slab.
    # Measured on a synthetic crop: L std 19.8 -> 8.2, L mean 169 -> 121.
    # A true Reinhard transfer keeps the ratio; we only clamp it and blend.
    scale = np.clip((osd / (ss + 1e-6)).reshape(1, 1, 3), 0.72, 1.45).astype(np.float32)
    matched = (s - sm.reshape(1, 1, 3)) * scale + om.reshape(1, 1, 3)
    w = 0.55  # lerp toward the match instead of replacing outright
    s = s * (1.0 - w) + matched * w
    np.clip(s, 0, 255, out=s)
    swapped[y1:y2,x1:x2] = cv2.cvtColor(s.astype(np.uint8), cv2.COLOR_LAB2BGR)
    return swapped

class _CancelledJob(Exception): pass


def _profile_safe_composite(res, orig, face, alpha=1.0):
    """Composite the swap through a face-shaped mask without fading back to original.

    The v10.9.3 mask deliberately reduced alpha to ~0.20 on side poses. That avoided
    rectangular paste-back artifacts, but it also created the exact symptom users see
    as "original face returning" or an original/replacement mix. The new compositor
    keeps replacement opacity high and changes the *mask shape*, not the identity
    strength, as pose changes. When 106-point landmarks are available, their convex
    hull follows an asymmetric/profile face much better than a centered ellipse.
    """
    if res is None or orig is None or face is None:
        return res
    if res.shape[:2] != orig.shape[:2]:
        return orig.copy()
    try:
        H, W = orig.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in face.bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        bw, bh = x2 - x1, y2 - y1
        if bw < 12 or bh < 12:
            return orig.copy()

        # A tight ROI prevents hair/background from being replaced.
        rx1 = max(0, int(x1 - bw * 0.10))
        ry1 = max(0, int(y1 - bh * 0.08))
        rx2 = min(W, int(x2 + bw * 0.10))
        ry2 = min(H, int(y2 + bh * 0.10))
        rw, rh = rx2 - rx1, ry2 - ry1
        if rw < 10 or rh < 10:
            return orig.copy()

        mask = np.zeros((rh, rw), np.uint8)
        lmk = getattr(face, "landmark_2d_106", None)
        used_landmarks = False
        if lmk is not None:
            try:
                pts = np.asarray(lmk, dtype=np.float32).reshape(-1, 2)
                pts[:, 0] -= rx1
                pts[:, 1] -= ry1
                valid = (pts[:, 0] >= -2) & (pts[:, 0] <= rw + 2) & (pts[:, 1] >= -2) & (pts[:, 1] <= rh + 2)
                pts = pts[valid]
                if len(pts) >= 8:
                    hull = cv2.convexHull(np.round(pts).astype(np.int32))
                    cv2.fillConvexPoly(mask, hull, 255)
                    used_landmarks = True
            except Exception:
                used_landmarks = False

        if not used_landmarks:
            cx, cy = rw // 2, rh // 2
            ax = max(5, int(rw * 0.40))
            ay = max(7, int(rh * 0.45))
            cv2.ellipse(mask, (cx, cy), (ax, ay), 0, 0, 360, 255, -1)

        # A very small dilation closes tiny gaps around profile contours without
        # bringing the old rectangular paste-back edge back.
        dk = max(1, int(min(rw, rh) * 0.018))
        if dk > 0:
            kernel = np.ones((dk * 2 + 1, dk * 2 + 1), np.uint8)
            mask = cv2.dilate(mask, kernel, iterations=1)

        fk = max(5, (int(min(rw, rh) * 0.07) | 1))
        if fk % 2 == 0:
            fk += 1
        mask = cv2.GaussianBlur(mask, (fk, fk), 0).astype(np.float32) / 255.0

        # v11.2.1 SolidFace: pose changes mask geometry only — replacement stays
        # fully opaque when gates say YES (no 0.94 soft pose fade).
        final_alpha = float(np.clip(alpha, 0.0, 1.0))
        m = (mask * final_alpha)[..., None]

        a = res[ry1:ry2, rx1:rx2].astype(np.float32)
        b = orig[ry1:ry2, rx1:rx2].astype(np.float32)
        out = orig.copy()
        out[ry1:ry2, rx1:rx2] = (a * m + b * (1.0 - m)).astype(np.uint8)
        return out
    except Exception:
        return orig.copy()

_CM_STRENGTH = {"Fast": 0.70, "Balanced": 0.85, "Optimized": 0.90, "Best": 1.00, "Ultra": 1.00}


# v11.2.214 (SDOS-214): the tiers that take an object at the mouth out of the swap network's input (and keep the paste off it): the swap
# looks for one on every face it swaps (Optimized swaps every 2nd frame when faces are apart, so it pays for half as many looks). Fast and
# Balanced are as in 11.2.213.
_ERASE_TIERS = ("Ultra", "Best", "Optimized")


def _swap_one(work, orig, face, src_face, quality, alpha=1.0, *,
              rivals=None, frame_ord=0, post=None):
    """Swap and composite in ArcFace-aligned space. Returns (image, cached).

    ``cached`` reports whether the aligned crop was stored on the track, i.e.
    whether later frames can reuse it instead of falling back to the original.


    Everything — the mask, the colour statistics, the temporal EMAs — is built
    inside the 128x128 aligned crop that inswapper produces internally. That
    crop is pose-normalised by construction, so the mask has identical geometry
    whether the head is frontal or rolled 40 degrees, and colour statistics can
    never see hair, neck or background.

    That single change removes the two defects that image-space compositing
    kept reintroducing: the brown patch (bbox-wide colour stats contaminated by
    the background on a profile turn) and the shiny/rectangular patch (an
    axis-aligned or upright-elliptical mask over a rolled head).

    If the installed inswapper build will not return its affine matrix, we fall
    back to the legacy image-space path so the app still works.
    """
    if face is None or src_face is None:
        return work, False

    comp = _compositor()
    track = getattr(face, "_track", None)
    guard = float(getattr(face, "_occlusion_guard", 0.0) or 0.0)
    strength = _CM_STRENGTH.get(str(quality), 1.0)
    face._erase_on = str(quality) in _ERASE_TIERS          # v11.2.214: the mask's cut for the erased object follows the tier

    if comp is not None:
        try:
            out, ok = comp.run(
                work, orig, face, src_face,
                track=track, alpha=float(alpha),
                colour_strength=strength, occlusion_guard=guard,
                rivals=rivals, frame_ord=int(frame_ord), post=post,
                erase_always=(str(quality) in _ERASE_TIERS),              # v11.2.214 (SDOS-214)
            )
            if ok:
                return out, True
        except Exception as e:
            logging.debug("aligned compositor failed, falling back: %s", e)

    return _swap_one_legacy(work, orig, face, src_face, quality, alpha=alpha), False


def _reuse_one(work, orig, rec, quality, *, rivals=None, cached=None, partners=None,
               scene_faces=None):
    """Composite an already-computed aligned swap onto THIS frame.

    Called for every output frame the swap network did not run on. Geometry,
    mask, background and colour match all come from the current frame; only
    the (expensive) aligned swap texture is reused.
    """
    comp = _compositor()
    if comp is None or rec is None:
        return work, False
    track = rec.get("track")
    if track is None:
        return work, False
    if cached is not None:
        track.fake, track.fake_corr, track.fake_size = cached[0], cached[1], int(cached[0].shape[0])
    if track.fake is None:
        return work, False
    face = _E.PredictedFace(rec["bbox"], rec["kps"], rec["lmk"], None, 0.5)
    face._track = track
    face._partners = partners            # v11.2.210: the faces touching this one, for the side-view rule of the mask
    face._scene_faces = scene_faces      # v11.2.246: how many faces the frame holds at all (see mask_ema_free)
    face._hid = bool(rec.get("hid"))     # ...and whether its position is the carried one (_HiddenHold)
    face._erase_on = str(quality) in _ERASE_TIERS          # v11.2.214: the mask's cut for an object taken out of the network's input
    try:
        face._turn_yaw_now = rec.get("turn_yaw")         # v11.2.229: this frame's own turn, for the face's re-projection at the paste
    except Exception:
        pass
    try:
        return comp.reuse(
            work, orig, rec["kps"], face,
            track=track, alpha=float(rec["alpha"]),
            colour_strength=_CM_STRENGTH.get(str(quality), 1.0),
            occlusion_guard=float(rec.get("guard", 0.0) or 0.0),
            rivals=rivals,
        )
    except Exception as e:
        logging.debug("aligned reuse failed: %s", e)
        return work, False


def _swap_one_legacy(work, orig, face, src_face, quality, alpha=1.0):
    """Image-space fallback for inswapper builds without an exposed affine."""
    if _sw is None:
        raise RuntimeError("the swapper model is not loaded")
    try:
        raw = _sw.get(work, face, src_face, paste_back=True)
    except Exception as e:
        # Returning the untouched frame on a bare except is what let a broken
        # model look like a working one for a whole video.
        logging.error("legacy swap failed: %s", e)
        return work
    if raw is None:
        logging.error("legacy swap returned nothing for this face")
        return work

    res = raw
    try:
        x1, y1, x2, y2 = [max(0, int(v)) for v in face.bbox]
        x2, y2 = min(orig.shape[1], x2), min(orig.shape[0], y2)
        if x2 > x1 and y2 > y1:
            roi0 = orig[y1:y2, x1:x2]
            if float(np.mean(roi0)) >= 55 and float(np.std(roi0)) >= 12:
                res = _color_match_fast(res, orig, face.bbox)
    except Exception:
        pass

    # v11.2.1 SolidFace: full-strength paste for all qualities (was Fast 0.92…).
    quality_alpha = {
        "Fast": 1.00, "Balanced": 1.00, "Optimized": 1.00, "Best": 1.00, "Ultra": 1.00,
    }.get(str(quality), 1.0)
    return _profile_safe_composite(res, orig, face,
                                   alpha=quality_alpha * float(alpha))

def _xyxy(face):
    b = np.asarray(getattr(face, "bbox", [0, 0, 1, 1]), dtype=np.float32).reshape(-1)
    if b.size < 4:
        return 0.0, 0.0, 1.0, 1.0
    return float(b[0]), float(b[1]), float(b[2]), float(b[3])


def _to_bgr(img):
    got = _as_bgr_image(img)
    if got is not None:
        return got
    arr = np.asarray(img)
    return cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)


def _sort_faces_left(faces):
    return sorted(_as_face_list(faces), key=lambda f: _xyxy(f)[0])


_TURN_GATE = {}         # v11.2.231: slot -> [away?, opacity 0..1, last frame]


def _turned_away(rec):
    """v11.2.231 (SDOS-231): True / False: this detection shows a head turned PAST profile (True) or a face still in view (False); None = nothing to judge by.
    The 3D model's reading alone cannot tell: it says 83-85 deg for every true turn from 72 to 110 deg (turn_features.py). Past profile two more things hold:
    the eyes fall together (the nose's offset from their middle, in eye distances, goes over 3; in profile it is 0.5-2.3) and the face box gets narrow (its
    width over its height 0.61 at 60 deg, 0.55 at 80, 0.50 at 90, 0.46 from 100). All three are asked for."""
    P = _E._P
    y, k, b = rec.get("turn_yaw"), rec.get("kps"), rec.get("bbox")
    if y is None or k is None or b is None or not rec.get("det"):
        return None
    gap = rec.get("eye_gap") if bool(int(P.get("turn_gap", 1))) else None
    if gap is not None:
        # v11.2.259 (SDOS-259): the eyes themselves say it, at any tilt
        if float(gap) <= float(P.get("turn_gap_away", -0.01)):
            return True
        return False if float(gap) >= float(P.get("turn_gap_back", 0.05)) else None     # (between the two nothing is changed: no coming and going at the limit)
    if rec.get("eye_none") and bool(int(P.get("turn_gap", 1))):
        return None                                               # v11.2.260
    off = _E._yaw_offset(k)
    if off is None or off < float(P.get("turn_away_off", 2.6)) or float(y) < 40.0:
        return False
    read = float(y) >= float(P.get("turn_away", 82.0))
    k = np.asarray(k, np.float32).reshape(-1, 2)
    up = 0.5 * (k[0] + k[1]) - 0.5 * (k[3] + k[4])                       # mouth to eyes: the face's up direction (the eye line means nothing in profile)
    if abs(float(np.degrees(np.arctan2(float(up[0]), -float(up[1]))))) > 28.0:
        # (a tilted face: its box says nothing about its width.) v11.2.255 (SDOS-255): the model's reading alone decided here, and it says 83-85 deg for every true
        # side view: people lying down got their own face back in plain profile (user job A1644119: 44 frames, 53 more in part). The eyes must have fallen together
        # far beyond profile as well (measured: up to 3.7 eye distances at 94 deg, 6-18 from 100 deg on)
        return read and off >= float(P.get("turn_away_off_tilted", 5.0))
    box = float(b[2] - b[0]) / max(1.0, float(b[3] - b[1]))
    if read:
        return box <= float(P.get("turn_away_box", 0.53))
    # from about 100 deg on the model's reading falls back to 50-60 deg (it takes the back of the cheek for a face turned less): there the two others decide alone,
    # when both are clear
    return off >= 3.0 and box <= float(P.get("turn_away_box_sure", 0.51))


def _turn_gate(slot, g, timeline, fps, stay=False):
    """v11.2.231 (SDOS-231): the opacity the turn rule of 11.2.213 gives a face on frame g, decided once per turn-away. The old rule's opacity followed the 3D
    model's reading between 78 and 86 deg; that reading swings by 5-10 deg on a moving side view, so the person's own face came through and went, again and
    again. Here the detections around the frame (before AND after it - the job has them) vote: most of them must show the head turned past profile
    (_turned_away) before the own face is given back, and most must show the face in view before the replacement returns; each change is one even cross-fade.
    stay: the face touches another one (11.2.215: the reading is too high there), so the replacement stays on - or comes back, by the same cross-fade."""
    P = _E._P
    try:
        w = max(2, int(round(float(fps) * float(P.get("turn_win", 0.30)))))
        v = [q for q in (_turned_away(r) for gg, r in timeline if abs(int(gg) - int(g)) <= w) if q is not None]
        share = (sum(v) / float(len(v))) if v else None
        if stay and bool(int(P.get("turn_gap", 1))):
            # v11.2.259 (SDOS-259): beside another person the rule stood aside altogether, and an eye was painted on the cheek of a head turned away. The eyes' gap
            # can be trusted there, when it is clear; nothing else is asked
            e = [float(r["eye_gap"]) for gg, r in timeline if abs(int(gg) - int(g)) <= w and r.get("det") and r.get("eye_gap") is not None]
            share = (sum(1 for q in e if q <= float(P.get("turn_gap_contact", -0.06))) / float(len(e))) if e else None
            st = _TURN_GATE.get(slot)
            if share is not None and (share >= float(P.get("turn_vote_away", 0.65)) or (st is not None and st[0] and sum(1 for q in e if q >= float(P.get("turn_gap_back", 0.05))) < 2)):
                stay = False                                          # (back only on two readings that say so)
                v, share = [True], 1.0
            elif share is None and st is not None and st[0] and len(st) > 3 and int(g) - st[3] <= int(round(1.5 * float(fps))):
                stay = False                                          # (turned away and out of the detector's sight: as it was, for a while)
        st = _TURN_GATE.get(slot)
        if st is None or int(g) - st[2] > int(round(float(fps))):
            away = bool(v) and not stay and share >= 0.6
            st = _TURN_GATE[slot] = [away, 0.0 if away else 1.0, int(g)]
        if stay:
            st[0] = False
        elif share is not None:
            if not st[0] and share >= float(P.get("turn_vote_away", 0.65)):
                st[0] = True
            elif st[0] and share <= float(P.get("turn_vote_back", 0.35)) and (v.count(False) >= 2 or not bool(int(P.get("turn_gap", 1)))):    # v11.2.259: two, not one
                st[0] = False
        step = max(1, int(g) - st[2]) / max(1.0, float(fps) * float(P.get("turn_xfade", 0.27) if st[0] else P.get("turn_xfade_back", 0.17)))
        st[1] = max(0.0, st[1] - step) if st[0] else min(1.0, st[1] + step)
        st[2] = int(g)
        if share is not None:                                         # v11.2.259: the last frame with a reading
            del st[3:]
            st.append(int(g))
        return float(st[1] * st[1] * (3.0 - 2.0 * st[1]))
    except Exception as e:
        logging.debug("turn gate skipped: %s", e)
        return 1.0


_TURN_STATS = {"read": 0, "frames_given_back": 0, "frames_partly": 0, "past": 0, "contact_kept": 0}


def _turn_read(img, f, tr):
    """v11.2.213 (SDOS-213): read the head's turn on a detection - before the landmark gate, so a detection the gate drops (the
    5 points of a head turned far away are not trusted) still tells the track how far the head has turned - and keep it,
    smoothed, on the track. Asked of the 3D-landmark model only for a face whose 5 points look turned (or whose track was turned):
    a front or three-quarter face costs nothing."""
    try:
        if img is None or f is None or not bool(int(_E._P.get("turn_fade", 1))):
            return
        h = _E._yaw_offset(getattr(f, "kps", None))
        if h is None:
            return
        prev = getattr(tr, "turn_yaw", None) if tr is not None else None
        if h >= float(_E._P.get("turn_check", 0.40)) or (prev is not None and prev >= 45.0):
            r = _E.turn_pose(img, f)
            if r is None:
                return
            y, nod, tilt = r
            _TURN_STATS["read"] += 1
            # past profile: a head already turned past turn_lo whose nod and tilt now both read wild has turned on, away from
            # the camera - the model shows it as a 62-75 deg turn, which would bring the replacement back (SDOS-213 §1.3)
            pp = float(_E._P.get("turn_past_pr", 40.0))
            if (prev is not None and prev >= float(_E._P.get("turn_lo", 78.0)) and y >= 55.0 and nod >= pp and tilt >= pp):
                y = 90.0
                _TURN_STATS["past"] = int(_TURN_STATS.get("past", 0)) + 1
        else:
            y = 0.0
        try:
            f._turn_yaw = float(y)
            last = getattr(tr, "eye_gap", None) if tr is not None else None
            if bool(int(_E._P.get("turn_gap", 1))) and (y >= float(_E._P.get("turn_gap_read", 65.0)) or last is not None):
                gap = _E.eye_gap(img, f, getattr(_fa, "det_model", None))          # v11.2.259 (SDOS-259)
                f._eye_gap = gap
                f._eye_none = gap is None                                          # (v11.2.260: looked for, not found: no vote either way)
                if tr is not None and gap is not None:
                    tr.eye_gap = float(gap) if gap < float(_E._P.get("turn_gap_keep", 0.20)) else None
        except Exception:
            pass
        if tr is not None:
            if prev is None:
                tr.turn_yaw = float(y)
            else:
                a = float(_E._P.get("turn_ema_up", 0.70)) if y > prev else float(_E._P.get("turn_ema_down", 0.50))
                tr.turn_yaw = float(prev + a * (float(y) - prev))
    except Exception as e:
        logging.debug("turn read skipped: %s", e)


def _parse_person_gender(v):
    """settings.person_gender (the app sends one entry per slot: 0 = woman, 1 = man, null = not known - the letter shown under each
    Detect face, which the user can tap to correct) -> [0 / 1 / None] x 4. v11.2.141 used it; it was lost when the engine was
    rebuilt on 11.2.92, and v11.2.212 uses it again (SDOS-212)."""
    try:
        import json
        if isinstance(v, str):
            v = json.loads(v) if v.strip() else []
        out = []
        for x in list(v or [])[:4]:
            out.append(int(x) if (x in (0, 1) and not isinstance(x, bool)) or str(x) in ("0", "1") else None)
        return out + [None] * (4 - len(out))
    except Exception:
        return [None] * 4


def _keep_n_faces(faces, tracker, n, refs=None):
    """Keep N faces: picked identities first, then overlap, then area."""
    faces = _as_face_list(faces)
    n = int(n or 0)
    if n <= 0 or len(faces) <= n:
        return faces
    tracks = list(getattr(tracker, "tracks", {}).values()) if tracker is not None else []
    ref_list = []
    try:
        for r in (refs.values() if isinstance(refs, dict) else (refs or [])):
            if r is not None:
                ref_list.append(np.asarray(r, np.float32).reshape(-1))
    except Exception:
        ref_list = []
    # SDOS-077. This picker ranks faces by identity ("picked = 1 if idsim >=
    # 0.32") so that when more people are in frame than are being swapped, the
    # ones the user chose in the Detect frame win over bystanders. It runs
    # BEFORE the tracker, and since v11.2.73 defers recognition the faces it was
    # handed had no embedding at all: every idsim was -1, nobody counted as
    # "picked", and the choice fell through to overlap-with-tracker then face
    # AREA. That was masked while the tracker held anchors, and exposed by
    # v11.2.74's cut reset, which clears them - after any shot cut every face
    # had zero overlap and the largest two faces won. A bystander nearer the
    # camera than the smaller of the two chosen people took her slot, and since
    # a slot that never binds never acquires an anchor, the same ranking then
    # kept excluding her: original face for most of the video, with the
    # replacement appearing only on frames where she happened to be among the
    # two largest. Embeddings are filled here, only when this function has a
    # real choice to make (more faces than slots), so ordinary frames stay cheap.
    if refs and len(faces) > int(n):
        try:
            _embed_faces(faces)
            # The cheap pre-embedding dedupe is deliberately conservative (see
            # _fa_get); the cosine test that finishes the job needs embeddings.
            faces = _dedupe_faces(faces)
        except Exception as _e:
            logging.debug("picker embedding stage skipped: %s", _e)
    scored = []
    for f in faces:
        ov = 0.0
        for t in tracks:
            anc = getattr(t, "last_hit_bbox", None)
            if anc is None:
                anc = getattr(t, "match_bbox", None)
            if anc is None:
                continue
            try:
                ov = max(ov, _bbox_iou(f.bbox, anc))
            except Exception:
                pass
        idsim = -1.0
        emb = getattr(f, "normed_embedding", None)
        if emb is not None and ref_list:
            try:
                ev = np.asarray(emb, np.float32).reshape(-1)
                for rv in ref_list:
                    kk = min(ev.size, rv.size)
                    if kk >= 8:
                        idsim = max(idsim, float(np.dot(ev[:kk], rv[:kk])))
            except Exception:
                idsim = -1.0
        picked = 1 if idsim >= 0.32 else 0
        scored.append((picked, idsim, ov, _area(f), f))
    scored.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
    try:
        # A dropped face that DOES match a reference is a person the user asked
        # for being discarded in favour of someone else. That should be rare to
        # never; counting it turns "she was not swapped" from a mystery into a
        # number in the summary line.
        _PICK_STATS["calls"] += 1
        for _row in scored[int(n):]:
            if _row[0]:
                _PICK_STATS["dropped_ref"] += 1
    except Exception:
        pass
    return [s[4] for s in scored[:n]]

def _as_bgr_image(im):
    """Accept numpy RGB, BGR, file path, Gradio FileData, or bytes."""
    if im is None:
        return None
    if isinstance(im, dict):
        p = im.get("path") or im.get("name") or im.get("orig_name")
        return _as_bgr_image(p) if p else None
    if isinstance(im, (list, tuple)):
        return _as_bgr_image(im[0]) if im else None
    if hasattr(im, "name") and not isinstance(im, (str, bytes, bytearray, np.ndarray)):
        return _as_bgr_image(getattr(im, "name", None))
    if isinstance(im, (bytes, bytearray)):
        arr = np.frombuffer(im, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if isinstance(im, str):
        return cv2.imread(im) if im and os.path.isfile(im) else None
    try:
        arr = np.asarray(im)
    except Exception:
        return None
    if arr.ndim != 3 or arr.shape[2] < 3:
        return None
    arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

def _area(f):
    x1, y1, x2, y2 = _xyxy(f)
    return max(0.0, (x2 - x1) * (y2 - y1))

def _build_sources(imgs):
    smap = {}
    for i,im in enumerate(imgs):
        if im is None: continue
        f = _cached_source_face(_to_bgr(im))
        if f is not None:
            smap[i] = f
    return smap

def _parse_face_mode(mode):
    if mode is None: return 99
    s = str(mode).lower()
    if s.startswith("1") or "1 face" in s: return 1
    if s.startswith("2") or "2 face" in s: return 2
    return 99


def _lone_slot_first(cfg, smap):
    """v11.2.254 (SDOS-254): a job with one replacement in slot k: the same job with it in slot 0 (picture, gender and skin tone moved along)."""
    k = next(iter(smap))
    cfg = dict(cfg)
    for name in ("refs", "person_gender", "skin_tone"):
        v = cfg.get(name)
        if isinstance(v, (list, tuple)) and len(v):
            v = list(v)
            cfg[name] = [v[k] if k < len(v) else None] + [None] * (len(v) - 1)
    if isinstance(cfg.get("skin_tone"), (str, dict)):
        try:
            import skin_tone as _STN
            cfg["skin_tone"] = [_STN.parse_amounts(cfg["skin_tone"]).get(k, 0.0)]
        except Exception:
            pass
    logging.info("one replacement, sent as person %d: handled as the only person, with that person's Detect picture (%s) (SDOS-254)",
                 k + 1, "yes" if (cfg.get("refs") and cfg["refs"][0] is not None) else "none")
    return cfg, {0: smap[k]}


def _side_sign(kps):
    """v11.2.254: which way a face looks: the nose's offset from the middle of the eyes, in eye distances (signed, along the eye line)."""
    k = np.asarray(kps, np.float32).reshape(-1, 2)
    e = k[1] - k[0]
    n = float(np.linalg.norm(e)) + 1e-6
    return float(np.dot(k[2] - (k[0] + k[1]) * 0.5, e / n)) / n


def _limit_smap(smap, max_faces):
    if not smap or max_faces >= 99: return smap
    out = {}
    for i in range(4):
        if i in smap and len(out) < max_faces:
            out[i] = smap[i]
    if len(out) < max_faces:
        for k, v in smap.items():
            if k not in out and len(out) < max_faces:
                out[k] = v
    return out


def _frontal_score(face):
    kps = getattr(face, "kps", None)
    if kps is None or len(kps) < 5:
        return 0.5
    try:
        le, re, nose = kps[0], kps[1], kps[2]
        eye_dist = float(np.linalg.norm(le - re)) + 1e-6
        mid = (le + re) * 0.5
        offset = abs(float(nose[0] - mid[0])) / eye_dist
        return float(np.clip(1.0 - offset * 1.8, 0.0, 1.0))
    except Exception:
        return 0.5


def _pitch_score(face):
    """0..1. Low when the head is pitched down / away so the detector box
    is hair or skull, not a paintable face. Horizontal-only frontal_score
    cannot see this — that was the looking-down failure mode."""
    kps = getattr(face, "kps", None)
    if kps is None or len(kps) < 3:
        return 0.4
    try:
        le, re, nose = np.asarray(kps[0], np.float32), np.asarray(kps[1], np.float32), np.asarray(kps[2], np.float32)
        eye_dist = float(np.linalg.norm(le - re)) + 1e-6
        mid = (le + re) * 0.5
        vert = float(nose[1] - mid[1]) / eye_dist
        # Typical frontal: nose sits ~0.25-0.85 eye-distances below the eyes.
        # Looking down / back-of-head: nose collapses toward or above the eyes.
        if vert < 0.10:
            return 0.08
        if vert < 0.18:
            return 0.28
        if vert > 1.55:
            return 0.30
        return 1.0
    except Exception:
        return 0.4


def _bbox_drift_too_far(curr_bb, anchor_bb, limit=0.58) -> bool:
    """True when the predicted box has slid off the last real face
    (shoulder / arm / torso). Lying-down faces that stay on the head
    keep a small drift and must still swap."""
    if curr_bb is None or anchor_bb is None:
        return False
    try:
        c = np.asarray(curr_bb, np.float32)
        a = np.asarray(anchor_bb, np.float32)
        ch = max(8.0, float(a[3] - a[1]))
        cw = max(8.0, float(a[2] - a[0]))
        dx = abs(((c[0] + c[2]) * 0.5) - ((a[0] + a[2]) * 0.5)) / cw
        dy = abs(((c[1] + c[3]) * 0.5) - ((a[1] + a[3]) * 0.5)) / ch
        return (dx * dx + dy * dy) ** 0.5 > limit
    except Exception:
        return False


def _predicted_miss_budget() -> int:
    """Paste budget for predicted faces.

    v11.1.9 ReentrySafe capped this at a flat 10 frames regardless of
    detector cadence, reasoning "prefer skip over arm/body paste after
    exit." Measured against real footage (v11.2.2): that budget is spent
    in well under one detector cycle on Fast/Optimized cadence (SKIP_N of
    5-6 frames between detector calls, and ``missed`` advances by the
    frames actually elapsed, not by calls) - two ordinary, non-exit
    detector misses in a row exhausts it, dropping the paste to the
    original face for the rest of the clip until the next clean hit. That
    is what "arm/body paste after exit" degenerated into: not a rare edge
    case, ordinary cadence gaps.
    The genuine "face actually left the frame" case this budget was meant
    to guard is now caught directly by TrackState._paste_frozen (geometric
    containment against the real frame bounds, set in predict()) - that
    check runs BEFORE this budget is ever consulted (_face_swap_allowed
    returns False immediately while frozen), independent of frame count.
    So this can trust trk_max_missed again without reopening the arm-paste
    bug the flat cap was reacting to.
    """
    try:
        return int(_E._P.get("trk_max_missed", 24) or 24)
    except Exception:
        try:
            from config import ENGINE_TUNABLES as _ET
            return int((_ET or {}).get("trk_max_missed", 24) or 24)
        except Exception:
            return 24


def _kps_registration(kps, bbox):
    """Where the eye/nose triangle sits INSIDE its own detection box, in
    units of that box's own width and height.

    This is the discriminator the motion veto was missing. Everything else
    the veto has to work with - position, displacement, velocity - moves when
    the subject moves, so genuine fast motion and a landmark misread look
    alike to it (recorded at the veto site, and the reason v11.2.4's IoU
    bypass was reached for instead). Registration does not: translating,
    tracking or zooming a real head moves the box and the landmarks TOGETHER,
    leaving this quantity unchanged, while a detector whose landmark
    regression has locked onto hair, an ear or the skull moves the landmarks
    WITHIN a box that stays on the head. So a jump here is evidence about the
    read itself rather than about the motion, and it stays valid at any
    speed.

    Deliberately relative, never absolute: it is compared against the same
    track's last accepted detection, not against an anatomical ideal. What
    counts as centred depends on the head pose (a hard yaw crowds the visible
    eye and nose toward the front of a box that still contains the back of
    the head) and on the detector's own box convention, neither of which this
    module should be asserting. A pose change moves it gradually; a misread
    jumps it.

    Eyes and nose only, for the same reason the veto's own deviation term
    uses them - the mouth corners move on every talking frame.
    """
    try:
        k = np.asarray(kps, np.float32)
        b = np.asarray(bbox, np.float32).reshape(4)
        if k.shape[0] < 3:
            return None
        bw = max(1.0, float(b[2]) - float(b[0]))
        bh = max(1.0, float(b[3]) - float(b[1]))
        c = k[:3].mean(axis=0)
        return np.asarray([
            (float(c[0]) - 0.5 * (float(b[0]) + float(b[2]))) / bw,
            (float(c[1]) - 0.5 * (float(b[1]) + float(b[3]))) / bh,
        ], np.float32)
    except Exception:
        return None


# How far the registration above may jump between two accepted detections of
# the same identity before the read is treated as a landmark misread rather
# than as motion. In box-widths, so it is resolution- and zoom-independent.
# t_hair_confusion's injected read scores 0.47. A wide-open mouth
# lengthens the box downward and shifts the eye/nose centre by about
# 0.25 of the box, which 0.22 was rejecting as "not the same face".
_REG_JUMP_TOL = 0.34

# v11.2.252: a person is only worth flagging when they were really there (this many frames the
# tracker recorded them on) and were left unpainted on more than a fraction of those.
_LOPSIDED_MIN_SEEN = 30
_LOPSIDED_MIN_HIT = 70.0


def _face_chroma(frame_bgr, kps, bbox):
    """Median chroma of the pixels the detector says the FACE is at.

    Samples small patches centred on the five landmarks rather than averaging
    the whole detection box. The box always contains background, hair and
    neck, and their proportions swing with pose and framing, so a box-wide
    average mostly measures the shot. The landmarks are by definition the
    places the detector believes the eyes, nose and mouth to be - so if a
    hand, the back of the head or a shoulder is actually there instead, that
    is precisely what gets sampled. That is the whole point.

    YCrCb, chroma only: luma carries the lighting, which legitimately swings
    frame to frame; Cr/Cb carry the colour, which does not.
    """
    try:
        if frame_bgr is None or kps is None:
            return None
        k = np.asarray(kps, np.float32)
        if k.ndim != 2 or k.shape[0] < 3:
            return None
        b = np.asarray(bbox, np.float32).reshape(4)
        bw = max(1.0, float(b[2]) - float(b[0]))
        bh = max(1.0, float(b[3]) - float(b[1]))
        r = max(1, int(round(0.06 * min(bw, bh))))
        ycc = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        fh, fw = frame_bgr.shape[:2]
        crs, cbs = [], []
        for (px, py) in k[:5]:
            x0, x1 = max(0, int(px) - r), min(fw, int(px) + r + 1)
            y0, y1 = max(0, int(py) - r), min(fh, int(py) + r + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            patch = ycc[y0:y1, x0:x1]
            crs.append(float(np.median(patch[:, :, 1])))
            cbs.append(float(np.median(patch[:, :, 2])))
        if len(crs) < 3:
            return None
        return np.asarray([float(np.median(crs)), float(np.median(cbs))], np.float32)
    except Exception:
        return None


# How far the sampled chroma may sit from the identity's remembered face
# chroma before the content is judged to be something other than that face.
# Measured on t_occlusion, whose occluder separates from the face by 98.4
# chroma units and holds that separation exactly across the whole occluded
# window. Ordinary lighting drift on real skin moves Cr/Cb by roughly 10-20,
# so 30 sits with margin on both sides rather than between two numbers that
# nearly touch.
_CHROMA_TOL = 30.0
# Consecutive rejections tolerated before the gate starts widening, and how
# fast it widens per rejection after that.
#
# Without this the gate is a one-way door. It learns its reference only from
# frames it ACCEPTED, so once it starts rejecting, the reference freezes while
# the face keeps moving away from it - and nothing can ever be accepted again.
# Measured: a step change in lighting at the half-way point (a scene cut, the
# subject stepping into shadow, auto-exposure re-adjusting) stopped the swap
# at frame 121 of 240 and it never came back, with the reference frozen and
# the distance pinned at 79 against a tolerance of 30.
#
# Patience is set above the longest run of rejections a genuine misread
# produces in these fixtures: the hair-confusion window is 60 frames, about 6
# detector calls at the Optimized cadence, so 8 leaves margin before any
# widening starts. Beyond that the tolerance grows until the gate can see the
# face again, because a mismatch that outlasts every plausible misread is a
# lighting change, not an impostor.
_CHROMA_PATIENCE = 8
_CHROMA_RELAX = 1.0
_CHROMA_TOL_MAX = 6.0
# Frames of agreeing evidence before the reference is trusted enough to
# suppress anything. Until then the gate passes everything and only learns.
_CHROMA_WARMUP = 3


def _content_visible(frame_bgr, f, tr):
    """Is this identity's actual face present where the detector says it is?

    Returns (verdict, distance). The verdict is True whenever the question
    cannot be answered - no frame, no landmarks, no reference learned yet.
    That is deliberate and is the opposite of _kps_reliable's fail-closed
    stance: _kps_reliable is handed everything it needs and a failure there
    means the read is degenerate, whereas this gate is frequently asked
    before it has any reference at all, and a missing reference is not
    evidence of an occluder. Suppressing on absence of evidence would blank
    the face at the start of every clip.

    This is the check the pipeline has never actually had. Every existing
    gate - det_score, _kps_reliable, _frontal_score, _pitch_score,
    _same_extent, _kps_registration, the motion budget - reasons about the
    detector's OUTPUT: the box, the landmarks, the score, where they sit and
    how they move. None of them look at the pixels underneath. A detector
    that reports a confident, well-posed, correctly-sized, correctly-placed,
    self-consistent box over the back of someone's head passes every one of
    them, which is exactly what "a face pasted on the hair when the subject's
    face is not visible" is.
    """
    try:
        if tr is None:
            return True, 0.0
        cur = _face_chroma(frame_bgr, getattr(f, "kps", None), f.bbox)
        if cur is None:
            return True, 0.0
        ref = getattr(tr, "skin_ref", None)
        if ref is None or int(getattr(tr, "skin_hits", 0) or 0) < _CHROMA_WARMUP:
            return True, 0.0
        _d = float(np.linalg.norm(cur - np.asarray(ref, np.float32)))
        # Widen once the gate has been rejecting for longer than any genuine
        # misread lasts. Uncertainty about our own reference has to relax this
        # gate, not tighten it - the same lesson as the motion veto's drift
        # term, arrived at the same way.
        _m = int(getattr(tr, "skin_miss", 0) or 0)
        _tol = _CHROMA_TOL * min(_CHROMA_TOL_MAX,
                                 1.0 + _CHROMA_RELAX * max(0, _m - _CHROMA_PATIENCE))
        return (_d <= _tol), _d
    except Exception:
        return True, 0.0


def _learn_face_chroma(frame_bgr, f, tr):
    """Fold an accepted, visible frame into the identity's chroma reference.

    Only ever called for a detection that passed the gate, so an occluder can
    never teach the reference to accept itself. The EMA is slow enough that a
    single wrong frame cannot move it far, and fast enough to follow a real
    lighting change across a few seconds.
    """
    try:
        if tr is None:
            return
        cur = _face_chroma(frame_bgr, getattr(f, "kps", None), f.bbox)
        if cur is None:
            return
        ref = getattr(tr, "skin_ref", None)
        tr.skin_ref = cur if ref is None else (
            np.asarray(ref, np.float32) * 0.88 + cur * 0.12).astype(np.float32)
        tr.skin_hits = int(getattr(tr, "skin_hits", 0) or 0) + 1
    except Exception:
        pass


# Raised-cosine ramp bounds for the four pose signals, each bracketing the
# hard threshold it replaces. Calibrated so the graded gate reproduces the
# hard one EXACTLY at the 0.5 accept level: swept over 5940 poses (vertical
# pitch -0.20..0.69 x jaw drop 0..0.50 x roll 0/+-30/+-45/+-60/+-90) the two
# disagree on zero of them. The ramps only change what happens BETWEEN the
# verdicts, which is the whole point.
#
# Each pair is (reject-end, accept-end); when the reject end is the larger
# number the ramp falls instead of rising, so the same helper serves signals
# in both directions.
_POSE_VERT = (0.06, 0.18)   # roll-corrected nose-below-eyes, hard veto at 0.12
_POSE_EYE = (0.09, 0.15)    # eye spacing vs box, hard veto at 0.12
_POSE_T = (0.72, 0.58)      # eye line down the box, hard veto at 0.65
_POSE_FIT = (0.44, 0.20)    # landmark fit error, hard veto at 0.32/0.20
# Accept a pose at 0.5 - by construction the old boundary. Once a pose HAS
# been accepted, keep it down to 0.10.
#
# 0.10 is not a guess: it is what a head at vert=0.085 scores, and 0.085 is
# about two standard deviations of ordinary detector landmark noise below the
# 0.12 veto. The band therefore covers the noise without reaching anywhere
# near the thing the gate exists to reject - the hair/skull confusion
# signature scores 0.000, not 0.09, because its nose sits AT or ABOVE the eye
# line rather than just above the threshold.
_KPS_ACCEPT = 0.50
_KPS_KEEP = 0.10


def _pose_ramp(x, lo, hi):
    """Raised cosine from 0 at `lo` to 1 at `hi`, in either direction.

    Continuous in value AND slope at both ends, which a linear ramp is not.
    That matters here: the slope discontinuity of a linear ramp is a smaller
    version of the same knife edge this replaces, and it lands at exactly the
    pose where reads cluster.
    """
    if hi > lo:
        if x <= lo:
            return 0.0
        if x >= hi:
            return 1.0
        t = (x - lo) / (hi - lo)
    else:
        if x >= lo:
            return 0.0
        if x <= hi:
            return 1.0
        t = (lo - x) / (lo - hi)
    return 0.5 - 0.5 * float(np.cos(np.pi * t))


def _pose_confidence(f) -> float:
    """How much this read looks like a paintable face, 0..1.

    _kps_reliable's four checks were four independent HARD vetoes, and a head
    that merely dwells near one of them - a mild chin-down pose, which is
    common and entirely legitimate - has its verdict decided by detector
    noise. Measured on a 240-frame clip holding such a pose: the verdict
    flipped 48 times at 1.2px of landmark noise, and 66 times at 2.5px. A
    rejected read is DISCARDED rather than downweighted, so the geometry it
    would have carried is lost with it.

    Be clear about what that is worth today: it is NOT currently visible.
    Driven through the whole pipeline, every one of those clips still paints
    240/240 frames with 0 presence transitions and 1.8px of placement error,
    because the "keep the candidate that still overlaps the live track"
    fallback downstream already catches every rejection before it reaches the
    screen. This is a gate that flickers into a net. What changes here is the
    gate, not the picture.

    Grading the same four signals says the SAME thing about every case that
    matters - verified, not asserted: over 5940 swept poses (pitch x jaw drop
    x roll) and over all 1800 live gate calls in the two-face contact
    fixture, the graded verdict at 0.5 and the four hard vetoes disagree on
    zero. A legitimate pose scores 1.000, the hair/skull confusion signature
    scores 0.000, and only the genuinely marginal band gets an answer that
    moves as the pose moves instead of jumping as the noise jumps.

    Returns 0.0 for a read that cannot be assessed at all: missing landmarks
    or a fit that could not be attempted. That preserves _kps_reliable's
    fail-CLOSED stance, which is deliberate and is explained there.
    """
    kps = getattr(f, "kps", None)
    if kps is None or len(kps) < 5:
        return 0.0
    try:
        le, re = np.asarray(kps[0], np.float32), np.asarray(kps[1], np.float32)
        nose = np.asarray(kps[2], np.float32)
        eye_vec = re - le
        eye_dist = float(np.linalg.norm(eye_vec)) + 1e-6

        # Roll-corrected vertical pitch signal. See _kps_reliable's docstring
        # for why the image y-axis will not do - at a genuine lying-down pose
        # the face's own vertical axis IS the image's horizontal axis.
        roll = float(np.arctan2(eye_vec[1], eye_vec[0]))
        mid = (le + re) * 0.5
        rel = nose - mid
        c, sn = float(np.cos(-roll)), float(np.sin(-roll))
        vert = (rel[0] * sn + rel[1] * c) / eye_dist
        score = _pose_ramp(vert, *_POSE_VERT)
        if score <= 0.0:
            return 0.0

        bb = getattr(f, "bbox", None)
        if bb is not None:
            x1, y1, x2, y2 = [float(v) for v in np.asarray(bb, np.float32).reshape(4)]
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)
            # Features tiny vs box -> hair clump / oversized scalp box.
            score *= _pose_ramp(eye_dist / min(bw, bh), *_POSE_EYE)
            if score <= 0.0:
                return 0.0
            # Face-down unit vector in image coords (nose direction from eyes),
            # so the eye line's position down the box is measured along the
            # FACE's axis rather than the image's.
            down = np.asarray([sn, c], np.float32)
            down = down / (float(np.linalg.norm(down)) + 1e-6)
            corners = np.asarray(
                [[x1, y1], [x2, y1], [x1, y2], [x2, y2]], np.float32
            )
            projs = corners @ down
            p_min, p_max = float(np.min(projs)), float(np.max(projs))
            # t=0 at face-top (forehead end of box), t=1 at face-bottom (chin).
            t = (float(np.dot(mid, down)) - p_min) / (p_max - p_min + 1e-6)
            score *= _pose_ramp(t, *_POSE_T)
            if score <= 0.0:
                return 0.0

        fit = _E.landmark_fit_error(kps, 128)
        # None means the fit could not even be attempted (a degenerate point
        # set) - itself evidence of an unreliable read, not a reason to pass.
        if fit is None:
            return 0.0
        # Multiplying rather than vetoing separately is what recovers the old
        # rule's COUPLING between fit error and pitch ("fit above 0.20 needs
        # vert at least 0.16") without its step: a read that is marginal on
        # both axes now fails on the product, and one that is marginal on only
        # one still clears 0.5.
        return float(score * _pose_ramp(float(fit), *_POSE_FIT))
    except Exception:
        return 0.0


def _kps_reliable(f, tr=None) -> bool:
    """False when the 5 landmarks do not describe a paintable face.

    v11.1.10 HairGate: FAIL CLOSED when kps is missing (was fail-open
    ``return True`` — that let hair/skull detections with no usable landmarks
    sail into paste). Also rejects classic InsightFace motion-blur hair blobs:
    eye midline too low in the bbox along the face up-axis, or eye spacing
    tiny vs the box.

    This is the gate _pitch_score()'s own docstring promises ("not a
    paintable face") but that was never actually wired into a decision to
    skip painting - only into the occlusion-guard's mask trimming, which
    softens edges but cannot stop a misaligned paste. A live detection with
    det_score above the floor and 5 keypoints present sailed straight through
    _face_swap_allowed() regardless of what those keypoints described.

    Two independent signals, because either alone can be dodged:

      * _pitch_score()'s lowest bucket (<=0.10) is its own documented
        "looking down/away, box is hair or skull" case;
      * landmark_fit_error() is a direct geometric consistency check (do the
        5 points admit ANY single rigid pose), not a heuristic on where
        individual points sit, so it also catches configurations that do not
        trip the pitch/frontal thresholds.

    Thresholds were set with margin below the legitimate ceiling: swept over
    profile turns to yaw 0.9 and lying-down poses to +-95 degrees roll (every
    roll tested, since the vertical check below is roll-corrected), the
    worst legitimate case measured roll-corrected-vert=0.357 and
    fit_error=0.103. A synthetic "looking down" detector-confusion signature -
    the nose collapsed to/above the eye line, which is the actual failure
    reported: a rotated, misplaced patch specifically when the subject looks
    away - scored roll-corrected-vert<=0 and fit_error 0.47-0.59 at every
    severity and every roll tested, comfortably on the reject side of both
    thresholds (0.12 and 0.20 respectively).

    Fails toward REJECT on error, not toward "trust it": unlike most gates in
    this module (which fail open, because their failure mode is an
    unnecessary hold), a computation error here has the opposite failure
    mode - risking the exact visible corruption this function exists to
    prevent. A spurious hold is the already-accepted, designed-for fallback
    everywhere else in this engine; a bad paste is not.
    

    v11.2.10: the four hard vetoes described above are now the 0.5 level of a
    graded score - see _pose_confidence, which documents why and carries the
    calibration showing the two agree on every one of 5940 swept poses. What
    is new is the second threshold. Given a track that was painting a good
    pose a moment ago, this keeps painting down to 0.10 instead of cutting at
    0.5, because "is this a face" and "was this a face one frame ago, and has
    it only drifted a little" are different questions and only the second one
    has an answer that noise cannot flip. Callers with no track get the plain
    0.5 test, which is exactly the behaviour above.
    """
    conf = _pose_confidence(f)
    if conf >= _KPS_ACCEPT:
        return True
    if tr is not None and bool(getattr(tr, "pose_ok", False)):
        return conf >= _KPS_KEEP
    return False


def _face_swap_allowed(f) -> bool:
    """Balanced gate.

    Live detections (including lying-down / 3-quarter) are trusted.
    Predicted / carried boxes are allowed through the engine miss budget so
    profile turns do not flash the original face. Prefer alpha fade in work()
    over hard reject until the miss budget is exhausted or geometry drifts
    far off the last real face (arm-paste failure).
    """
    if f is None or getattr(f, "bbox", None) is None:
        return False
    predicted = bool(getattr(f, "predicted", False))
    tr = getattr(f, "_track", None)
    missed = int(getattr(tr, "missed", 0) or 0) if tr is not None else (4 if predicted else 0)
    det = _fnum(getattr(f, "det_score", 0.5), 0.5)

    # v11.1.10 HairGate: while paste-frozen (exit OR reacquire confirmation),
    # disallow predicted paste. A LIVE detection that still overlaps the last
    # real head is the face coming back — paint it now, do not wait for a
    # second confirm hit (that wait is the "original face for a few seconds").
    if tr is not None and getattr(tr, "_paste_frozen", False):
        if predicted:
            return False
        try:
            anchor = getattr(tr, "last_hit_bbox", None)
            if anchor is None:
                anchor = getattr(tr, "obs_bbox", None)
            if anchor is not None and _bbox_iou(f.bbox, anchor) >= 0.15:
                return det >= 0.18
        except Exception:
            pass
        # Came back in a different place. A solid live face is painted.
        # A predicted box is not.
        if (not predicted) and det >= 0.32:
            return True
        return False

    if not predicted:
        # Real detector hit. Keep lying-down, talking, and soft-profile faces.
        if det < 0.18:
            return False
        # `tr` here is the bound track, so this site gets the second
        # threshold too: a head already being painted is not dropped for a
        # marginal pose.
        if not _kps_reliable(f, tr):
            # First lock of a 2nd person (often the man, weaker landmarks):
            # v11.2.18 painted this instead of waiting for a perfect pose.
            if tr is not None and not bool(getattr(tr, "established", False)) and det >= 0.22:
                return True
            #
            # Overlap alone is NOT enough to make that call. Covering the
            # lower face with a hand leaves the box in almost the same place
            # while collapsing its extent, so an overlap-only rescue paints
            # the swap straight onto the occluder - measured on this repo's
            # own t_occlusion fixture, a sustained occlusion went from 90/90
            # frames correctly suppressed to 0/90. Requiring the candidate to
            # still be about the same SIZE as the identity's last good box
            # separates the two: a talking or blurred face keeps its extent,
            # a mostly-covered one does not.
            try:
                anchor = None
                if tr is not None:
                    anchor = getattr(tr, "last_hit_bbox", None)
                    if anchor is None:
                        anchor = getattr(tr, "obs_bbox", None)
                if (anchor is not None and _bbox_iou(f.bbox, anchor) >= 0.22
                        and _same_extent(f.bbox, anchor)):
                    return True
            except Exception:
                pass
            return False
        # The read is self-consistent, but self-consistency is not visibility:
        # keypoints derived from a box collapsed by an occluder are perfectly
        # consistent with each other and still describe a face that is mostly
        # not there. If this identity has a healthy anchor and the box has
        # suddenly lost most of its height against it, hold the last good
        # geometry instead of painting onto whatever is covering the face.
        try:
            _anchor_ok = None
            if tr is not None:
                _anchor_ok = getattr(tr, "last_hit_bbox", None)
                if _anchor_ok is None:
                    _anchor_ok = getattr(tr, "obs_bbox", None)
            if _anchor_ok is not None and not _same_extent(f.bbox, _anchor_ok):
                return False
        except Exception:
            pass
        return True

    # Predicted (v11.1.9 ReentrySafe): hold briefly through a head turn, but
    # prefer skip over arm/body paste after exit / long miss. Soft alpha fade
    # in work() still tapers; hard-drop earlier than Continuum 1.1.8.
    miss_budget = _predicted_miss_budget()  # min(trk_max_missed, 10)
    if missed > miss_budget:
        return False
    anchor = None
    if tr is not None:
        anchor = getattr(tr, "last_hit_bbox", None)
        if anchor is None:
            anchor = getattr(tr, "obs_bbox", None)
    # 0.55 (was 0.72): prefer skip over arm-paste; user confirmed only this bug remains.
    if _bbox_drift_too_far(getattr(f, "bbox", None), anchor, limit=0.55):
        return False
    # A predicted box that has largely left the frame is not a face any more.
    # 0.45 (was 0.70): a fast move used to dip under 0.70 for one or two
    # frames and the original face flashed. Only a box that is mostly gone
    # stops the hold.
    shape = getattr(f, "_frame_shape", None)
    if shape is None and tr is not None:
        wh = getattr(tr, "_frame_wh", None)
        if wh is not None:
            shape = (int(wh[1]), int(wh[0]))  # (H, W)
    if shape is not None and _frame_containment(getattr(f, "bbox", None), shape) < 0.45:
        return False
    return True


def _render_alpha(f, track):
    """Composite opacity for one face, smoothed on the track.

    v11.2.1 SolidFace policy (binary paste):
      gates NO  → caller skips / shows original (unchanged HairGate/ReentrySafe)
      gates YES → composite at full strength (~1.0), never a soft mix with original
                  during stable tracking.
    """
    target = 1.0
    predicted = bool(getattr(f, "predicted", False))
    if predicted and track is not None:
        missed = int(getattr(track, "missed", 0) or 0)
        budget = max(8, _predicted_miss_budget())
        # Only fade in the last 2 frames of the miss budget; floor 0.94 (was 0.70).
        fade_start = max(0, budget - 2)
        denom = max(1.0, float(budget - fade_start))
        target = float(np.clip(1.0 - max(0, missed - fade_start) / denom, 0.94, 1.0))
    else:
        # Live detection already passed gates (det << 0.20 never reaches here).
        target = 1.0
    # v11.2.1: confirm soft ease / _first_confirm_soft caps removed — full strength.
    if track is not None:
        return float(track.smooth_alpha(target))
    return target


def _face_looks_marginal(f) -> bool:
    """True when a freshly detected face is small, low-confidence, or
    non-frontal enough that its detected region likely includes some
    non-face content - a hand or object over part of the face, hair at
    a steep turn-away angle, etc. Reuses the exact thresholds already
    tuned for the high-resolution detection probe above rather than
    inventing new ones, so this doesn't add a second, uncoordinated
    notion of "marginal" to the codebase.
    """
    try:
        return (
            _area(f) < 4500.0
            or min(float(f.bbox[2] - f.bbox[0]), float(f.bbox[3] - f.bbox[1])) < 58.0
            or _fnum(getattr(f, "det_score", 0.5), 0.5) < 0.28
            # 0.22 (was 0.38): moderate profile / 3-quarter (0.25–0.38) is
            # legitimate single-face content; treating it as marginal over-trimmed
            # via occlusion_guard and looked like flicker. Keep this for severe
            # edge-on / degenerate detections only.
            or _frontal_score(f) < 0.22
            or _pitch_score(f) < 0.28
        )
    except Exception:
        return False


def _mark_cross_identity(assigned, tracker):
    """v11.2.176 (SDOS-176, from v11.2.144): on each face given to a person, ``_xid`` = cosine to the OTHER person's identity
    lock minus cosine to its own. The face behind in a kiss has its middle covered by the partner, so its crop reads as the
    partner (+0.6 to +0.8); the face in front reads as itself (-0.9). Used only for front / behind (_front_relations)."""
    try:
        if not bool(_E._P.get("contact_follow", 1)) or not assigned or len(assigned) < 2:
            return
        locks = {}
        for s, tr in tracker.tracks.items():
            e = getattr(tr, "id_lock", None) if tr is not None else None
            if e is None and tr is not None:
                e = getattr(tr, "emb", None)
            if e is not None:
                v = np.asarray(e, np.float32).reshape(-1); n = float(np.linalg.norm(v))
                if v.size >= 8 and n > 1e-6:
                    locks[s] = v / n
        if len(locks) < 2:
            return
        for s, f in assigned.items():
            e = getattr(f, "normed_embedding", None)
            if e is None or s not in locks:
                continue
            v = np.asarray(e, np.float32).reshape(-1); n = float(np.linalg.norm(v))
            if v.size != locks[s].size or n < 1e-6:
                continue
            v = v / n
            f._xid = max(float(v @ l) for s2, l in locks.items() if s2 != s and l.size == v.size) - float(v @ locks[s])
    except Exception as _e:
        logging.debug("cross identity skipped: %s", _e)


_FRONT_MEM = {}      # v11.2.176: (slot_lo, slot_hi) -> [lo_in_front, frames_the_other_way, last_frame, last_identity_frame]
_FRONT_NOW = {}      # v11.2.176: the frame being painted: (slot_lo, slot_hi) -> lo is in front
# v11.2.207 switched a first near-tie front decision as soon as that face shrank on two frames in a row (5 % in all). It
# removed one wrong frame of a synthetic clip, whose boxes are noise-free. v11.2.209 (SDOS-209) turns it OFF: with a real
# detector's box jitter of 1-2 % it changed the face in front on noise alone in 37-98 % of long same-size contacts
# (front_jitter.py), against 0-27 % for the 11.2.176 rule, and a wrong face in front paints one person's replacement over
# the other where they overlap.
FRONT_TREND = False
_FRONT_STATS = {"identity": 0, "seen": 0, "size": 0, "changes": 0}


def _front_relations(records, g, mem=None, stt=None):
    """v11.2.176 (SDOS-176): who is in front, for every overlapping pair, decided ONCE per frame and kept steady. v11.2.92 took
    the bigger box as the one in front, afresh on every frame; in a side-view kiss the two boxes are the same size within a few
    per cent, so the face in front changed from frame to frame, each change cutting the other face out where they overlap -
    the shake, and the revert and back. Evidence, strongest first:
      1. identity: a face whose crop reads as the other person (by 0.25) while the other reads as itself (by 0.25) is BEHIND
         (its middle is covered by the other); held for 60 frames when there is no reading;
      2. sight: a face not seen within 2 frames (carried on a guess) is never in front of one that is;
      3. size: the bigger box, changed only when the other has been 10 % bigger for 4 frames in a row."""
    # v11.2.210: `mem` / `stt` - another memory and counters, for deciding ahead of the painting (_HiddenHold) without
    # touching the painting's own decision
    mem = _FRONT_MEM if mem is None else mem
    stt = _FRONT_STATS if stt is None else stt
    rel = {}
    items = [(s, r) for s, r in records.items() if r is not None and r.get("bbox") is not None]

    def _ar(r):
        b = r["bbox"]
        return float(max(1.0, (b[2] - b[0]) * (b[3] - b[1])))
    for i_ in range(len(items)):
        for j_ in range(i_ + 1, len(items)):
            (sa, ra), (sb, rb) = items[i_], items[j_]
            if _bbox_iou(ra["bbox"], rb["bbox"]) < 0.06:
                continue
            key = (min(sa, sb), max(sa, sb))
            rlo, rhi = (ra, rb) if key[0] == sa else (rb, ra)
            want, src = None, None
            xl, xh = rlo.get("xid_near"), rhi.get("xid_near")
            if xl is not None and xh is not None:
                if xl >= 0.25 and xh <= -0.25:
                    want, src = False, "identity"
                elif xh >= 0.25 and xl <= -0.25:
                    want, src = True, "identity"
            if want is None:
                sl = bool(rlo.get("seen_near", rlo.get("det"))); sh = bool(rhi.get("seen_near", rhi.get("det")))
                if sl != sh:
                    want, src = sl, "seen"
            st = mem.get(key)
            if want is not None:
                if st is None:
                    st = [want, 0, int(g), int(g) if src == "identity" else None, True]
                else:
                    if st[0] != want:
                        stt["changes"] += 1
                    st[0], st[1], st[2] = want, 0, int(g)
                    if src == "identity":
                        st[3] = int(g)
                    if len(st) < 5:
                        st.append(True)
                    st[4] = True
                stt[src] += 1
            else:
                r = _ar(rlo) / _ar(rhi)
                _clear = r >= 1.10 or r <= 1.0 / 1.10
                if st is None:
                    st = [r >= 1.0, 0, int(g), None, _clear, r, 0]
                elif st[3] is not None and 0 <= int(g) - st[3] <= 60:
                    st[2] = int(g)                       # an identity decision holds through frames without a reading
                elif len(st) >= 7 and not st[4] and st[2] != int(g):
                    # the first decision was a near tie (boxes within 10 %, as when two faces first touch). The face going
                    # behind loses box size as it is covered, so the first decision may switch ONCE, at once:
                    #  - on the first clear difference (10 %) - the frontal smooch: the face behind 6-8 % BIGGER on the first
                    #    touching frames, 12-15 % smaller from then on;
                    #  - or when the face put in front has lost 8 % of its size against the other since that decision and is
                    #    the smaller one, two frames in a row - the cross clip: 1.09 at first touch, then 1.07 ... 0.91, never
                    #    10 % apart before it was hidden (detector jitter of a side-view pair flips every frame, never twice)
                    if _clear:
                        if (r >= 1.10) != st[0]:
                            st[0] = r >= 1.10
                            stt["changes"] += 1
                        st[4] = True
                    else:
                        r0 = max(1e-6, float(st[5]))
                        losing = (r / r0 <= 0.92 and r < 1.0) if st[0] else (r / r0 >= 1.0 / 0.92 and r > 1.0)
                        st[6] = st[6] + 1 if losing else 0
                        # v11.2.207: ...or at once when it has lost 5 % AND shrunk on each of the last two frames: a face
                        # going behind shrinks steadily (the smooch: 1.04, 1.01, 0.93 - it stayed "in front" one frame too
                        # long and was painted over the other face, the other person's face for a frame). Detector jitter
                        # goes up and down and never shrinks twice in a row.
                        p1, p2 = (st[7], st[8]) if len(st) >= 10 else (None, None)
                        trend = (FRONT_TREND and p1 is not None and p2 is not None
                                 and ((r < p1 < p2) if st[0] else (r > p1 > p2)))
                        # with the steady shrink, 5 % lost is enough (the smooch's frame 34: 0.9201 of the first ratio)
                        losing_soft = (r / r0 <= 0.95 and r < 1.0) if st[0] else (r / r0 >= 1.0 / 0.95 and r > 1.0)
                        if st[6] >= 2 or (losing_soft and trend):
                            st[0] = not st[0]
                            st[4], st[6] = True, 0
                            stt["changes"] += 1
                    st[1], st[2] = 0, int(g)
                elif st[2] != int(g):
                    w = (r >= 1.10) if not st[0] else not (r <= 1.0 / 1.10)
                    if w != st[0]:
                        st[1] += 1
                        if st[1] >= 4:
                            st[0], st[1] = w, 0
                            stt["changes"] += 1
                    else:
                        st[1] = 0
                    st[2] = int(g)
                if len(st) >= 7:                         # v11.2.207: the last two size ratios (one per frame), for the trend
                    while len(st) < 10:
                        st.append(None)
                    if st[9] != int(g):
                        st[8], st[7], st[9] = st[7], r, int(g)
                stt["size"] += 1
            mem[key] = st
            rel[key] = bool(st[0])
    return rel


def _partner_info(records, slot):
    """v11.2.210 (SDOS-210): the other faces touching ``slot`` on this frame - their 5 points, their outline, and whether they
    are in front (the same test as _rival_landmarks). For the mask of two side-view faces in contact (a kiss in profile)."""
    out = []
    me = records.get(slot)
    if me is None:
        return out
    front = {id(l) for l in _rival_landmarks(records, slot)}
    for s2, r2 in records.items():
        if s2 == slot or r2 is None or r2.get("kps") is None:
            continue
        if _bbox_iou(me["bbox"], r2["bbox"]) < 0.06:
            # v11.2.231: two side views carried together (_SideHold) touch until they are apart: their boxes overlap by about this much all through a kiss, and
            # the side rule went on and off with it
            # v11.2.232: ... and, for the moment they part, while the other head is still in this face's crop (the object cut took it for something in front of the face)
            if not all(q.get("side_held") or q.get("side_near") for q in (me, r2)) or _SideHold._gap(me["bbox"], r2["bbox"]) >= float(_E._P.get("side_part_gap", 0.35)):
                continue
        out.append({"kps": r2["kps"], "lmk": r2.get("lmk"), "front": id(r2.get("lmk")) in front})
    return out


def _hh_head(lmk):
    """A face's 106-point outline with a forehead on top (the points of its upper third moved up): the outline ends at
    the brows, the head in front of another face does not."""
    l = np.asarray(lmk, np.float32).reshape(-1, 2)
    top = float(l[:, 1].min())
    h = float(l[:, 1].max()) - top
    fh = l[l[:, 1] < top + 0.35 * h].copy()
    fh[:, 1] -= 0.32 * h
    return np.vstack([l, fh])


def _hh_cover(lmk_x, lmk_y):
    """The share of face X's outline that lies inside face Y's outline (both 106-point sets, picture coordinates)."""
    try:
        hx = cv2.convexHull(np.asarray(lmk_x, np.float32).reshape(-1, 2))
        hy = cv2.convexHull(np.asarray(lmk_y, np.float32).reshape(-1, 2))
        ax = float(cv2.contourArea(hx))
        if ax < 1.0:
            return 0.0
        inter, _ = cv2.intersectConvexConvex(hx, hy)
        return float(np.clip(inter / ax, 0.0, 1.0))
    except Exception:
        return 0.0


def _hh_apply(A, pts):
    return (np.asarray(pts, np.float32).reshape(-1, 2) @ A[:, :2].T + A[:, 2]).astype(np.float32)


def _hh_flow(prev_bgr, cur_bgr, kps, lmk, excl_prev, excl_cur):
    """v11.2.210: how the visible part of a face moved from the previous frame to this one - a 2x3 similarity in picture
    coordinates, and how it was found ("flow": shift, turn and size from many points; "shift": the points agree on a shift
    only). None when too few points can be followed. The face's own area (its outline with a forehead) less the faces in
    front of it (``excl_*``: their outlines with a forehead, widened), corners followed with Lucas-Kanade both ways."""
    try:
        P = _hh_head(lmk) if lmk is not None else np.asarray(kps, np.float32).reshape(-1, 2)
        x0, y0 = P.min(0)
        x1, y1 = P.max(0)
        w = float(max(x1 - x0, y1 - y0))
        if w < 24.0:
            return None, None
        H, W = prev_bgr.shape[:2]
        pad = 0.18 * w
        rx0, ry0 = int(max(0, x0 - pad)), int(max(0, y0 - pad))
        rx1, ry1 = int(min(W, x1 + pad)), int(min(H, y1 + pad))
        if rx1 - rx0 < 24 or ry1 - ry0 < 24 or cur_bgr.shape[:2] != (H, W):
            return None, None
        s = float(min(1.0, 220.0 / w))
        a = cv2.cvtColor(prev_bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY)
        b = cv2.cvtColor(cur_bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY)
        if s < 1.0:
            a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            b = cv2.resize(b, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        off = np.float32([rx0, ry0])

        def _poly(pts):
            return cv2.convexHull(np.round((np.asarray(pts, np.float32) - off) * s).astype(np.int32))
        m = np.zeros(a.shape[:2], np.uint8)
        cv2.fillConvexPoly(m, _poly(P), 255)
        front_now = np.zeros(a.shape[:2], np.uint8)
        for group, tgt in ((excl_prev, m), (excl_cur, front_now)):
            for el in group or []:
                if el is None:
                    continue
                e = np.zeros(a.shape[:2], np.uint8)
                cv2.fillConvexPoly(e, _poly(_hh_head(el)), 255)
                d = int(max(2, round(0.06 * w * s)))
                e = cv2.dilate(e, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1)))
                if tgt is m:
                    m[e > 0] = 0
                else:
                    front_now[e > 0] = 255
        m = cv2.erode(m, np.ones((5, 5), np.uint8))
        if int((m > 0).sum()) < 150:
            return None, None
        p0 = cv2.goodFeaturesToTrack(a, maxCorners=160, qualityLevel=0.01, minDistance=5, mask=m, blockSize=5)
        if p0 is None or len(p0) < 10:
            return None, None
        lk = dict(winSize=(17, 17), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, **lk)
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, p1, None, **lk)
        q0, q1 = p0.reshape(-1, 2), p1.reshape(-1, 2)
        good = (st1.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(q0 - p0r.reshape(-1, 2), axis=1) < 1.0)
        xi = np.clip(np.round(q1[:, 0]).astype(np.int32), 0, a.shape[1] - 1)
        yi = np.clip(np.round(q1[:, 1]).astype(np.int32), 0, a.shape[0] - 1)
        good &= front_now[yi, xi] == 0                       # (now under the face in front: it moves with that face)
        if int(good.sum()) < 10:
            return None, None
        q0, q1 = q0[good], q1[good]
        A, inl = cv2.estimateAffinePartial2D(q0, q1, method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=400, confidence=0.99)
        if A is None or inl is None:
            return None, None
        inl = inl.ravel().astype(bool)
        if int(inl.sum()) < max(8, int(0.5 * len(q0))):
            return None, None
        kind = "flow"
        sc = float(np.hypot(A[0, 0], A[1, 0]))
        rot = float(np.degrees(np.arctan2(A[1, 0], A[0, 0])))
        spread = q0[inl].std(axis=0)
        if (float(spread.max()) < 0.08 * w * s or abs(sc - 1.0) > 0.04 or abs(rot) > 4.0):
            # points all in one small spot cannot tell a turn or a size change: take their common shift
            t = np.median(q1[inl] - q0[inl], axis=0)
            A = np.float32([[1, 0, t[0]], [0, 1, t[1]]])
            kind = "shift"
        # from the scaled crop back to the picture: x' = Al x - Al r0 + t / s + r0
        Al = np.asarray(A[:, :2], np.float32)
        t = np.asarray(A[:, 2], np.float32) / s + off - Al @ off
        return np.hstack([Al, t.reshape(2, 1)]).astype(np.float32), kind
    except Exception as _e:
        logging.debug("hidden-face flow skipped: %s", _e)
        return None, None


def _hh_sim_fit(src, dst):
    """Least-squares similarity (shift, turn, size) taking the points ``src`` onto ``dst``: a 2x3 matrix."""
    a = np.asarray(src, np.float64).reshape(-1, 2)
    b = np.asarray(dst, np.float64).reshape(-1, 2)
    ma, mb = a.mean(0), b.mean(0)
    a0, b0 = a - ma, b - mb
    den = float((a0 ** 2).sum())
    if den < 1e-9:
        return np.float32([[1, 0, mb[0] - ma[0]], [0, 1, mb[1] - ma[1]]])
    c = float((a0 * b0).sum()) / den
    s_ = float((a0[:, 0] * b0[:, 1] - a0[:, 1] * b0[:, 0]).sum()) / den
    L = np.array([[c, -s_], [s_, c]])
    t = mb - L @ ma
    return np.hstack([L, t.reshape(2, 1)]).astype(np.float32)


def _hh_compose(A, B):
    """The motion B, then the motion A (both 2x3)."""
    A3 = np.vstack([np.asarray(A, np.float64), [0, 0, 1]])
    B3 = np.vstack([np.asarray(B, np.float64), [0, 0, 1]])
    return (A3 @ B3)[:2].astype(np.float32)


def _hh_ref_make(bgr, kps, lmk, excl):
    """v11.2.210: the reference of a face that is about to go behind another - a grey crop around its head (about 220 px
    wide), and corners to follow inside its own area (its outline with a forehead, less the faces in front, ``excl``).
    None when there is too little to follow."""
    try:
        P = _hh_head(lmk)
        x0, y0 = P.min(0)
        x1, y1 = P.max(0)
        w = float(max(x1 - x0, y1 - y0))
        if w < 24.0:
            return None
        H, W = bgr.shape[:2]
        pad = 0.18 * w
        rx0, ry0 = int(max(0, x0 - pad)), int(max(0, y0 - pad))
        rx1, ry1 = int(min(W, x1 + pad)), int(min(H, y1 + pad))
        if rx1 - rx0 < 24 or ry1 - ry0 < 24:
            return None
        s = float(min(1.0, 220.0 / w))
        a = cv2.cvtColor(bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY)
        if s < 1.0:
            a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        off = np.float32([rx0, ry0])

        def _poly(pts):
            return cv2.convexHull(np.round((np.asarray(pts, np.float32) - off) * s).astype(np.int32))
        m = np.zeros(a.shape[:2], np.uint8)
        cv2.fillConvexPoly(m, _poly(P), 255)
        for el in excl or []:
            if el is None:
                continue
            e = np.zeros(a.shape[:2], np.uint8)
            cv2.fillConvexPoly(e, _poly(_hh_head(el)), 255)
            d = int(max(2, round(0.06 * w * s)))
            e = cv2.dilate(e, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1)))
            m[e > 0] = 0
        m = cv2.erode(m, np.ones((5, 5), np.uint8))
        if int((m > 0).sum()) < 200:
            return None
        p = cv2.goodFeaturesToTrack(a, maxCorners=220, qualityLevel=0.01, minDistance=5, mask=m, blockSize=5)
        if p is None or len(p) < 16:
            return None
        return {"img": a, "off": off, "s": s, "w": w, "p": p.reshape(-1, 2).astype(np.float32)}
    except Exception as _e:
        logging.debug("hidden-face reference skipped: %s", _e)
        return None


def _hh_ref_track(ref, cur_bgr, T, excl_cur):
    """v11.2.210: where the reference (_hh_ref_make) is on this frame. ``T`` (2x3) is the best guess of the motion from the
    reference frame to this one; the frame is turned back by it, so what is left to find is small, and the corners are
    followed from the reference itself - so nothing adds up from frame to frame. Returns the corrected motion, how it was
    found ("flow": shift, turn and size; "shift": a shift only, when the corners lie in a narrow strip) and the number of
    corners that agree; (None, None, 0) when too few do."""
    try:
        a, off, s, w = ref["img"], ref["off"], float(ref["s"]), float(ref["w"])
        h_, w_ = a.shape[:2]
        Tl = np.asarray(T[:, :2], np.float64)
        Tt = np.asarray(T[:, 2], np.float64)
        G = np.hstack([Tl / s, (Tl @ off.astype(np.float64) + Tt).reshape(2, 1)])     # reference crop -> this picture
        b = cv2.warpAffine(cur_bgr, G.astype(np.float32), (w_, h_), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
        b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        p0 = ref["p"].reshape(-1, 1, 2)
        lk = dict(winSize=(19, 19), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, **lk)
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, p1, None, **lk)
        q0, q1 = p0.reshape(-1, 2), p1.reshape(-1, 2)
        good = (st1.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(q0 - p0r.reshape(-1, 2), axis=1) < 1.0)
        # corners now under a face in front move with that face
        cur = (q1.astype(np.float64) @ G[:, :2].T + G[:, 2]).astype(np.float32)
        for el in excl_cur or []:
            if el is None:
                continue
            hull = cv2.convexHull(_hh_head(el).astype(np.float32))
            mg = 0.06 * float(max(np.ptp(hull[:, 0, 0]), np.ptp(hull[:, 0, 1])))
            for i_ in np.nonzero(good)[0]:
                if cv2.pointPolygonTest(hull, (float(cur[i_, 0]), float(cur[i_, 1])), True) > -mg:
                    good[i_] = False
        ng = int(good.sum())
        if ng < 10:
            return None, None, 0
        q0, q1 = q0[good], q1[good]
        R, inl = cv2.estimateAffinePartial2D(q0, q1, method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=400, confidence=0.99)
        if R is None or inl is None:
            return None, None, 0
        inl = inl.ravel().astype(bool)
        ni = int(inl.sum())
        if ni < max(8, int(0.4 * ng)):
            return None, None, 0
        R = _hh_sim_fit(q0[inl], q1[inl]).astype(np.float64)                      # all agreeing corners, least squares
        kind = "flow"
        sc = float(np.hypot(R[0, 0], R[1, 0]))
        rot = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
        spread = q0[inl].std(axis=0)
        if float(spread.max()) < 0.07 * w * s or abs(sc - 1.0) > 0.05 or abs(rot) > 5.0:
            # corners all in one small spot cannot tell a turn or a size change (a long thin strip can: its length does)
            t = np.median(q1[inl] - q0[inl], axis=0)
            R = np.array([[1.0, 0.0, t[0]], [0.0, 1.0, t[1]]])
            kind = "shift"
        if float(np.hypot(R[0, 2] + (R[0, 0] - 1) * w_ * 0.5, R[1, 2] + (R[1, 1] - 1) * h_ * 0.5)) > 0.20 * w * s:
            return None, None, 0                             # the guess was far off: not a small correction any more
        Rl, Rt = R[:, :2], R[:, 2]
        Nl = Tl @ Rl
        Nt = (Tl / s) @ (Rt - Rl @ (off.astype(np.float64) * s)) + Tl @ off.astype(np.float64) + Tt
        return np.hstack([Nl, Nt.reshape(2, 1)]).astype(np.float32), kind, ni
    except Exception as _e:
        logging.debug("hidden-face tracking skipped: %s", _e)
        return None, None, 0


class _HiddenHold:
    """v11.2.210 (SDOS-210): where a face is while another face covers part of it.

    Measured (det_err.py, the smooch / hide / cross clips): with a quarter of a face behind another one, the detector's 5
    points for it are 15-25 px off (of a 320-px face); with half of it hidden, 40-65 px - it draws a whole, narrower face
    into the part it can see. The job painted with those points: the replacement shrank and slid toward the visible side,
    about half of the visible face went unpainted, and it shifted from frame to frame.

    As soon as the face BEHIND (as _front_relations decides) begins to go under a front-view face in front of it (HID_LO of
    its outline inside the other's), a reference of it is taken: the picture around it and its position, both still good.
    From then on its position is where that reference is found in each frame (_hh_ref_track: the visible part's own
    corners, followed from the reference, so no error adds up), pulled toward the detector's reading only as far as the
    detector can still be trusted: fully while little is covered, not at all from HID_ENTER on. So the position passes
    from the detector to the visible part and back without a jump. When too little can be followed, the frame-to-frame
    motion of the visible part is used (_hh_flow), then the face's own last motion. A detection that shows the face
    clearly somewhere else (it came out on the other side) ends it at once. Side-view pairs are left to the side rule of
    the mask (their outlines are not trustworthy as covers)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.prev = None          # (g, picture) of the frame before
        self.prev_lmk = {}        # slot -> outline on that frame (the faces in front, for the flow)
        self.prev_kc = {}         # slot -> centre of its 5 points on that frame
        self.trust = {}           # slot -> (g, kps, lmk, bbox): the last position taken from the detector as it is
        self.act = {}             # slot -> the face being carried
        self.over = {}            # g -> {slot: (kps, bbox, lmk)}
        self.mem = {}             # front / behind memory of its own (see _front_relations)
        self.stt = {"identity": 0, "seen": 0, "size": 0, "changes": 0}
        self.last_g = None
        self.stats = {"frames": 0, "ref": 0, "flow": 0, "shift": 0, "coast": 0, "entered": 0, "handed": 0, "jumped": 0,
                      "hidden": 0, "lost": 0}

    @staticmethod
    def enabled():
        try:
            return bool(_E._P.get("hid_hold", 0)) and bool(_E._P.get("contact_follow", 1))
        except Exception:
            return False

    def cut(self):
        """A shot change: nothing is carried across it."""
        self.prev, self.prev_lmk, self.prev_kc, self.trust, self.act, self.mem = None, {}, {}, {}, {}, {}

    def apply(self, records, g):
        """The carried position of every face being carried on frame g, written into a copy of its record."""
        ov = self.over.get(int(g))
        if not ov:
            return records
        for slot, (kps, bbox, lmk) in ov.items():
            r = records.get(slot)
            if r is None:
                continue
            r = dict(r)
            r["kps"], r["bbox"] = kps.copy(), bbox.copy()
            if lmk is not None:
                r["lmk"] = lmk.copy()
            r["hid"] = True
            records[slot] = r
        return records

    @staticmethod
    def _smooth_T(st, P):
        """v11.2.211: the carried face's size, turn and centre, each measured anew from the reference every frame (so nothing adds
        up), filtered with a level and a trend each (Holt): steady motion - a face going behind another at a steady speed, turning
        steadily - passes without lag, and what does not fit the trend, the measurement's own noise, is smoothed. A measurement
        far from the trend (the face really did something) is followed at once. Measured: the raw measurement's size and turn
        jitter by 0.5-1 % and 0.2 deg, which a point near the ear shows as 1-3 px of waving. Returns the filtered 2x3 transform."""
        T = st["T"]
        c_ref = st["kps0"].mean(0)
        sc = float(np.hypot(T[0, 0], T[1, 0]))
        th = float(np.arctan2(T[1, 0], T[0, 0]))
        c = (T[:, :2] @ c_ref + T[:, 2]).astype(np.float64)
        z = np.array([sc, th, c[0], c[1]], np.float64)
        f = st.get("F")
        if f is None or float(P.get("hid_filter", 1.0)) <= 0.0:
            tr0 = np.zeros(4)
            tr0[2:4] = np.asarray(st.get("vel", np.zeros(2)), np.float64)         # (it was already moving when it went behind)
            st["F"] = (z.copy(), tr0)
            return T
        lv, tr = f
        pred = lv + tr
        fw = float(max(8.0, st["bbox0"][2] - st["bbox0"][0])) * max(0.5, lv[0])
        al = np.array([float(P.get("hid_f_scale", 0.25)), float(P.get("hid_f_turn", 0.25)),
                       float(P.get("hid_f_pos", 0.45)), float(P.get("hid_f_pos", 0.45))])
        be = max(float(P.get("hid_f_trend", 0.06)), 0.6 / (float(st.get("age", 0)) + 1.0))      # (the trend is learnt fast at first)
        ref = np.array([0.03, 0.05, 0.05 * fw, 0.05 * fw])          # a residual of this size is the face doing something: followed at once
        r = z - pred
        open_ = np.clip(np.abs(r) / ref - 1.0, 0.0, 1.0)
        al = al + (1.0 - al) * open_
        lv_new = pred + al * r
        # the trend learns a fraction of what the measurement showed, also when it was followed at once: taking one big jump for
        # the speed made the next prediction overshoot by the whole jump (a noisy reading of a hidden face, degraded footage:
        # placement 12 -> 30 px)
        tr_new = tr + be * r
        cap = 0.12 * fw                                           # (a face does not move more than this in a frame)
        tr_new[2:4] = np.clip(tr_new[2:4], -cap, cap)
        st["F"] = (lv_new, tr_new)
        sc, th, cx, cy = lv_new
        R = sc * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        c = np.array([cx, cy])
        return np.hstack([R, (c - R @ c_ref).reshape(2, 1)]).astype(np.float32)

    @staticmethod
    def _geom(st):
        T = st["T"]
        kps = _hh_apply(T, st["kps0"])
        lmk = _hh_apply(T, st["lmk0"])
        bb = st["bbox0"]
        cc = _hh_apply(T, [[(bb[0] + bb[2]) * 0.5, (bb[1] + bb[3]) * 0.5]])[0]
        sc = float(np.hypot(T[0, 0], T[1, 0]))
        hw, hh = (bb[2] - bb[0]) * 0.5 * sc, (bb[3] - bb[1]) * 0.5 * sc
        return kps, np.float32([cc[0] - hw, cc[1] - hh, cc[0] + hw, cc[1] + hh]), lmk

    def step(self, g, frame, records, is_cut=False):
        """Frames in order, once each. ``records``: the job's own geometry of frame g (never changed here)."""
        g = int(g)
        if self.last_g is not None and g <= self.last_g:
            return
        self.last_g = g
        if is_cut:
            self.cut()
        P = _E._P
        lo, enter = float(P.get("hid_lo", 0.03)), float(P.get("hid_enter", 0.15))
        pull_max = float(P.get("hid_pull", 0.5))
        yaw_max = float(P.get("hid_yaw", 0.45))
        try:
            rel = _front_relations(records, g, mem=self.mem, stt=self.stt) if len(records) >= 2 else {}
        except Exception:
            rel = {}
        behind = {}
        for (a_, b_), lo_front in rel.items():
            f_, h_ = (a_, b_) if lo_front else (b_, a_)
            rf = records.get(f_)
            if rf is None or rf.get("lmk") is None:
                continue
            yo = _E._yaw_offset(rf.get("kps"))
            if yo is None or yo >= yaw_max:
                continue                                    # a side view in front: its outline is not a cover
            behind.setdefault(h_, []).append(f_)
        prev = self.prev if (self.prev is not None and self.prev[0] == g - 1) else None
        out = {}
        for slot in list(self.act):
            if slot not in records:
                st = self.act[slot]
                st["gone"] = st.get("gone", 0) + 1
                if st["gone"] > 5:
                    del self.act[slot]
        for slot, rec in records.items():
            try:
                self._step_slot(slot, rec, records, behind, g, frame, prev, out, P, lo, enter, pull_max)
            except Exception as _se:                  # v11.2.211: a fault with one face drops that face's carry, nothing else
                self.act.pop(slot, None)
                self.stats["faults"] = self.stats.get("faults", 0) + 1
                logging.debug("hidden-face carry dropped for slot %s: %s", slot, _se)
        self.prev = (g, frame)
        self.prev_lmk = {s: (r["lmk"].copy() if r.get("lmk") is not None else None) for s, r in records.items()}
        self.prev_kc = {s: np.asarray(r["kps"], np.float32).mean(0) for s, r in records.items() if r.get("kps") is not None}
        if out:
            self.over[g] = out
        if len(self.over) > 1200:
            for k_ in sorted(self.over)[:-600]:
                del self.over[k_]

    def _step_slot(self, slot, rec, records, behind, g, frame, prev, out, P, lo, enter, pull_max):
        """One face of step(): where it is on this frame if it is being carried (written to ``out``)."""
        if True:
            fronts = behind.get(slot, [])
            st = self.act.get(slot)
            det = bool(rec.get("det")) and rec.get("lmk") is not None
            dcov = max([_hh_cover(rec["lmk"], records[f_]["lmk"]) for f_ in fronts] or [0.0]) if rec.get("lmk") is not None else 0.0
            if st is None:
                tr = self.trust.get(slot)
                if (dcov >= lo and tr is not None and tr[0] == g - 1 and prev is not None and fronts):
                    ref = _hh_ref_make(prev[1], tr[1], tr[2], [self.prev_lmk.get(f_) for f_ in fronts])
                    if ref is not None:
                        st = {"ref": ref, "kps0": tr[1].copy(), "lmk0": tr[2].copy(), "bbox0": tr[3].copy(),
                              "T": np.float32([[1, 0, 0], [0, 1, 0]]), "g": g - 1, "age": 0, "free": 0, "out": 0,
                              "vel": np.zeros(2, np.float32), "used": False}
                        self.act[slot] = st
                if st is None:
                    if det and dcov < lo:                    # (only a reading of the face clear of the other one)
                        self.trust[slot] = (g, rec["kps"].copy(), rec["lmk"].copy(), rec["bbox"].copy())
                    return
            # where the face is on this frame
            k_before, _, l_before = self._geom(st)
            f_lmk = [records[f_]["lmk"] for f_ in fronts]
            cov0 = max([_hh_cover(l_before, fl) for fl in f_lmk] or [0.0])
            T_new, kind, ni = _hh_ref_track(st["ref"], frame, st["T"], f_lmk)
            if det and (T_new is None or float(np.linalg.norm(rec["kps"].mean(0) - _hh_apply(T_new, st["kps0"]).mean(0)))
                        > 0.08 * float(max(8.0, rec["bbox"][2] - rec["bbox"][0]))):
                # the detector reads it somewhere else (it comes out from behind): the reference is looked for from that
                # reading too, and the answer more of its corners agree with is taken
                T2, kind2, ni2 = _hh_ref_track(st["ref"], frame, _hh_sim_fit(st["kps0"], rec["kps"]), f_lmk)
                if T2 is not None and ni2 > ni:
                    T_new, kind, ni = T2, kind2, ni2
            if T_new is None and st.get("T_cv") is not None:
                # nothing found where the dying-away motion put it: where it would be had it kept its speed (it comes out
                # on the other side of the face in front)
                T_new, kind, ni = _hh_ref_track(st["ref"], frame, st["T_cv"], f_lmk)
            followed = False
            weak = False
            if T_new is not None:
                st["T"] = T_new
                self.stats["ref"] += 1
                self.stats[kind] += 1
                followed = True
            else:
                A = None
                # How the face in front moved since the last frame, and whether this face was moving against it:
                vf = np.zeros(2, np.float32)
                if prev is not None:
                    d_ = [records[f_]["kps"].mean(0) - self.prev_kc[f_] for f_ in fronts if f_ in self.prev_kc]
                    if d_:
                        vf = np.mean(np.asarray(d_, np.float32), axis=0).astype(np.float32)
                v = st["vel"]
                fw0 = float(max(8.0, np.ptp(k_before[:, 0]) * 2.2))
                passing = float(np.linalg.norm(v - vf)) > float(P.get("hid_rel", 0.02)) * fw0
                # v11.2.211: not while it is passing behind: the corners of the visible part then include the face in front's hair
                # and ear, moving the other way, and the fit takes them (crossing clip, whole job: A pulled 45 px back from frame 67
                # while its own motion was right to 3 px; the original face showed on 11 frames)
                no_flow = passing and float(P.get("hid_pass_noflow", 1.0)) > 0.0
                if prev is not None and st["g"] == g - 1 and cov0 < float(P.get("hid_deep", 0.60)) and not no_flow:
                    # (frame-to-frame motion has no picture of the face to check against: not when most of it is hidden,
                    # where the corners it finds belong to the face in front or the background)
                    A, kind = _hh_flow(prev[1], frame, k_before, l_before, [self.prev_lmk.get(f_) for f_ in fronts], f_lmk)
                if A is not None:
                    st["T"] = _hh_compose(A, st["T"])
                    self.stats[kind] += 1
                    followed = True
                    # v11.2.211: this reading has no picture of the face to check against (it is the corners of whatever is in
                    # the visible part). It moves the position, but is not allowed to change what the face was DOING (its speed,
                    # and the count to "lost"): on the crossing clip, with 60 % of the face hidden, it read the face in front's
                    # own motion, the carry then took the face to be "not moving against the face in front" and dragged it with
                    # that one for 20 frames, up to 180 px off, painted beside the front face's ear.
                    weak = float(P.get("hid_weak_flow", 1.0)) > 0.0
                else:
                    # Nothing of it to follow (vf, v, fw0, passing: above)
                    if not passing:
                        # it was not moving against the face in front (a kiss, a hug): it stays with that face
                        st["T"] = _hh_compose(np.float32([[1, 0, vf[0]], [0, 1, vf[1]]]), st["T"])
                        st["vel"] = (0.5 * v + 0.5 * vf).astype(np.float32)
                        st["coast"] = st.get("coast", 0) + 1
                        st["T_cv"] = None
                    else:
                        # it was moving against it (passing behind): on with its own last motion - a head keeps moving
                        if st.get("drift", 0) == 0 or st.get("T_cv") is None or st.get("v0") is None:
                            st["v0"], st["T_cv"] = v.copy(), st["T"].copy()     # (v11.2.210 failed here when the face had alternated between the two modes)
                        v0 = st["v0"]
                        st["T_cv"] = _hh_compose(np.float32([[1, 0, v0[0]], [0, 1, v0[1]]]), st["T_cv"])    # (speed kept)
                        st["T"] = _hh_compose(np.float32([[1, 0, v[0]], [0, 1, v[1]]]), st["T"])
                        st["coast"] = st.get("coast", 0) + 1
                        st["drift"] = st.get("drift", 0) + 1
                        if st["drift"] > int(P.get("hid_lost", 5)) and not st.get("leaving"):
                            # ...but not on a guess for long: the job's own rules take it back, over a few frames (no
                            # jump), as in 11.2.209, until it is clear of the other face again
                            st["leaving"] = 1
                            self.stats["lost"] += 1
                    self.stats["coast"] += 1
            kps, bbox, lmk = self._geom(st)
            if st.get("leaving"):
                wgt = st["leaving"] / 6.0
                st["leaving"] += 1
                st["g"] = g
                if wgt >= 1.0:
                    del self.act[slot]
                    return
                out[slot] = ((kps * (1 - wgt) + rec["kps"] * wgt).astype(np.float32),
                             (bbox * (1 - wgt) + rec["bbox"] * wgt).astype(np.float32),
                             (lmk * (1 - wgt) + rec["lmk"] * wgt).astype(np.float32)
                             if (rec.get("lmk") is not None and rec["lmk"].shape == lmk.shape) else lmk.copy())
                self.stats["frames"] += 1
                return
            if followed and not weak:
                st["coast"], st["drift"], st["T_cv"] = 0, 0, None
                st["vel"] = (0.5 * st["vel"] + 0.5 * (kps.mean(0) - k_before.mean(0))).astype(np.float32)
            st["g"] = g
            st["gone"] = 0
            st["age"] += 1
            cov = max([_hh_cover(lmk, records[f_]["lmk"]) for f_ in fronts] or [0.0])
            fw = float(max(8.0, bbox[2] - bbox[0]))
            if det:
                # the detector sees the face somewhere else (it came out on the other side of the face in front). A reading
                # squeezed into the visible part is at most a fifth of a face width off; further than 0.3 is another place.
                if float(np.linalg.norm(rec["kps"].mean(0) - kps.mean(0))) > 0.30 * fw:
                    self.stats["jumped"] += 1
                    if float(P.get("hid_hand", 1.0)) > 0.0 and rec.get("lmk") is not None and rec["lmk"].shape == lmk.shape:
                        # v11.2.211: handed over to the detector over a few frames, like a face that was lost (11.2.210 snapped:
                        # the paint jumped 40-60 px in one frame as the face came out from behind the other one)
                        wgt = 1.0 / 6.0
                        st["leaving"] = 2
                        out[slot] = ((kps * (1 - wgt) + rec["kps"] * wgt).astype(np.float32),
                                     (bbox * (1 - wgt) + rec["bbox"] * wgt).astype(np.float32),
                                     (lmk * (1 - wgt) + rec["lmk"] * wgt).astype(np.float32))
                        self.stats["frames"] += 1
                        return
                    del self.act[slot]
                    self.trust[slot] = (g, rec["kps"].copy(), rec["lmk"].copy(), rec["bbox"].copy())
                    return
                # ...and is believed as far as it can be: fully while little is covered, not at all from `enter` on
                c_ = max(cov, dcov)
                p = pull_max * float(np.clip((enter - c_) / max(1e-6, enter - lo), 0.0, 1.0))
                if p > 0.0:
                    st["T"] = _hh_compose(_hh_sim_fit(kps, kps * (1.0 - p) + rec["kps"] * p), st["T"])
                    kps, bbox, lmk = self._geom(st)
                if c_ < lo:
                    st["out"] += 1
                    if st["out"] >= 4:                      # uncovered and back on the detector's reading: hand it back
                        del self.act[slot]
                        self.trust[slot] = (g, rec["kps"].copy(), rec["lmk"].copy(), rec["bbox"].copy())
                        if st["used"]:
                            self.stats["handed"] += 1
                        return
                else:
                    st["out"] = 0
                st["free"] = 0
            elif cov < lo:
                st["free"] += 1
                if st["free"] > 15:                         # uncovered and not seen for half a second: the job's own rules
                    del self.act[slot]
                    return
            if not st["used"] and cov >= enter:
                st["used"] = True
                self.stats["entered"] += 1
            if cov >= enter:
                self.stats["hidden"] += 1
            st["T"] = self._smooth_T(st, P)                 # v11.2.211
            kps, bbox, lmk = self._geom(st)
            out[slot] = (kps.copy(), bbox.copy(), lmk.copy())
            self.stats["frames"] += 1


_HH = _HiddenHold()


def _side_flow(prev_bgr, cur_bgr, kps, lmk, mate_prev, mate_cur, in_front=False):
    """v11.2.231 (SDOS-231): how a side-view face touching another moved since the last frame, as a 2x3 similarity, from its own visible pixels only. Unlike _hh_flow:
    nothing on the partner's side of the partner's own foremost edge is used (the nose and lips of a side view stick out of its outline, and their strong corners
    gave this face the partner's motion), and the area reaches back over the ear, which moves with the head and is never covered in a kiss."""
    try:
        l = np.asarray(lmk, np.float32).reshape(-1, 2)
        n = np.asarray(mate_prev, np.float32).reshape(-1, 2).mean(0) - l.mean(0)
        n = n / (float(np.linalg.norm(n)) + 1e-6)                                    # toward the partner
        x0, y0 = l.min(0)
        x1, y1 = l.max(0)
        w = float(max(x1 - x0, y1 - y0))
        if w < 24.0:
            return None
        P = np.vstack([_hh_head(l), _hh_head(l) - n * 0.38 * w])                     # the face, its forehead, and the head behind it
        H, W = prev_bgr.shape[:2]
        pad = 0.12 * w
        rx0, ry0 = int(max(0, P[:, 0].min() - pad)), int(max(0, P[:, 1].min() - pad))
        rx1, ry1 = int(min(W, P[:, 0].max() + pad)), int(min(H, P[:, 1].max() + pad))
        if rx1 - rx0 < 24 or ry1 - ry0 < 24 or cur_bgr.shape[:2] != (H, W):
            return None
        sc = float(min(1.0, 260.0 / w))
        a = cv2.cvtColor(prev_bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY)
        b = cv2.cvtColor(cur_bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY)
        if sc < 1.0:
            a = cv2.resize(a, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            b = cv2.resize(b, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        off = np.float32([rx0, ry0])
        yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]].astype(np.float32)
        along = (xx / sc + rx0) * n[0] + (yy / sc + ry0) * n[1]

        def _edge(m):                                                                # where the partner begins, less room for its nose and lips
            if in_front:                                                             # (the face in front is covered by nothing: up to its own foremost edge)
                return float(np.percentile(l @ n, 96)) - 0.04 * w
            return float(np.percentile(np.asarray(m, np.float32).reshape(-1, 2) @ n, 3)) - float(_E._P.get("side_edge", 0.16)) * w
        m = np.zeros(a.shape[:2], np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(np.round((P - off) * sc).astype(np.int32)), 255)
        m[along > _edge(mate_prev)] = 0
        m = cv2.erode(m, np.ones((5, 5), np.uint8))
        if int((m > 0).sum()) < 150:
            return None
        p0 = cv2.goodFeaturesToTrack(a, maxCorners=220, qualityLevel=0.008, minDistance=5, mask=m, blockSize=5)
        if p0 is None or len(p0) < 12:
            return None
        lk = dict(winSize=(17, 17), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, **lk)
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, p1, None, **lk)
        q0, q1 = p0.reshape(-1, 2), p1.reshape(-1, 2)
        good = (st1.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(q0 - p0r.reshape(-1, 2), axis=1) < 1.0)
        good &= ((q1 / sc + off) @ n) < _edge(mate_cur) + 0.04 * w
        if int(good.sum()) < 10:
            return None
        q0, q1 = q0[good], q1[good]
        A, inl = cv2.estimateAffinePartial2D(q0, q1, method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=400, confidence=0.99)
        if A is None or inl is None or int(inl.sum()) < max(8, int(0.4 * len(q0))):
            return None
        inl = inl.ravel().astype(bool)
        A = _hh_sim_fit(q0[inl], q1[inl]).astype(np.float64)
        s_, rot = float(np.hypot(A[0, 0], A[1, 0])), float(np.degrees(np.arctan2(A[1, 0], A[0, 0])))
        if float(q0[inl].std(axis=0).max()) < 0.07 * w * sc or abs(s_ - 1.0) > 0.04 or abs(rot) > 4.0:
            t = np.median(q1[inl] - q0[inl], axis=0)
            A = np.array([[1.0, 0.0, t[0]], [0.0, 1.0, t[1]]])
        Al = A[:, :2]
        return np.hstack([Al, (A[:, 2] / sc + off - Al @ off).reshape(2, 1)]).astype(np.float32)
    except Exception as e:
        logging.debug("side-view flow skipped: %s", e)
        return None


class _SideHold:
    """v11.2.231 (SDOS-231): where two faces in side view are while they touch (a kiss in profile).

    Measured on two rendered heads kissing in profile (stages.py): the detector fits a whole, narrower face into the part of a partly covered face it can still
    see, so that face's 5 points lie 20-54 px (0.16-0.38 of its height) AWAY FROM THE PARTNER, differently on every frame: its paint slid onto the cheek and
    ear, shook, and left the mouth and nose showing the original. _HiddenHold does not take side-view pairs (a side view's outline is no cover).

    From just before the faces touch until they are apart again each face is carried by the motion of its OWN visible pixels from frame to frame (_hh_flow, the
    partner's head left out, _side_flow). The detector corrects it, but a correction that points away from the partner - the way a squeezed reading errs - counts for almost
    nothing; one toward the partner, and any while the face is still clear of the partner, counts in full. A face in front is read right by the detector and so
    simply stays with it. If the pixels cannot be followed the face moves with its partner: heads that touch move together."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.prev = None
        self.act = {}
        self.over = {}
        self.parted, self.near = {}, {}              # v11.2.232: slot -> the frame its carry was handed back; frame -> the slots that parted a moment ago
        self.last_g = None
        self.mem, self.stt = {}, {"identity": 0, "seen": 0, "size": 0, "changes": 0}
        self.rest = {}                               # v11.2.232: slot -> the frame until which it is not carried again after the carry was wrong
        self.stats = {"frames": 0, "faces": 0, "flow": 0, "with_partner": 0, "handed": 0, "max_off": 0.0, "let_go": 0, "unseen": 0}

    @staticmethod
    def enabled():
        return bool(int(_E._P.get("side_hold", 1) or 0))

    def apply(self, records, g):
        for slot in self.near.get(int(g), ()):
            r = records.get(slot)
            if r is not None:
                records[slot] = dict(r, side_near=True)
        ov = self.over.get(int(g))
        if ov:
            for slot, (kps, bbox, lmk) in ov.items():
                r = records.get(slot)
                if r is not None:
                    r = dict(r)
                    r["kps"], r["bbox"], r["side_held"] = kps.copy(), bbox.copy(), True
                    if lmk is not None:
                        r["lmk"] = lmk.copy()
                    records[slot] = r
        return records

    @staticmethod
    def _gap(a, b):
        """How far apart two boxes are sideways and up-down, in widths of the smaller face (negative: they overlap)."""
        w = float(max(8.0, min(a[2] - a[0], b[2] - b[0])))
        return max(max(a[0], b[0]) - min(a[2], b[2]), max(a[1], b[1]) - min(a[3], b[3])) / w

    def step(self, g, frame, records, is_cut=False):
        """Frames in order, once each; ``records``: the job's own geometry of frame g (never changed here)."""
        g = int(g)
        if self.last_g is not None and g <= self.last_g:
            return
        cont = self.last_g == g - 1 and self.prev is not None and not is_cut
        self.last_g = g
        if not cont:
            self.act, self.mem, self.rest, self.parted = {}, {}, {}, {}
        try:                                         # who is in front, on the detector's own boxes (the covered face's is squeezed: that is what tells)
            rel = _front_relations(records, g, mem=self.mem, stt=self.stt) if len(records) >= 2 else {}
        except Exception:
            rel = {}
        front = {(a_ if lo else b_) for (a_, b_), lo in rel.items()} - {(b_ if lo else a_) for (a_, b_), lo in rel.items()}
        P = _E._P
        near, apart = float(P.get("side_near", 0.10)), float(P.get("side_apart", 0.18))
        cur = {q: r for q, r in records.items() if r.get("lmk") is not None and r.get("kps") is not None}
        box = {q: (self.act[q]["bbox"] if q in self.act else r["bbox"]) for q, r in cur.items()}
        mate = {}
        for a in cur:
            best = min(((self._gap(box[a], box[b]), b) for b in cur if b != a), default=None)
            if best is not None:
                mate[a] = best
        out, moved = {}, {}
        for q in list(self.act):
            if q not in cur:
                self.act[q]["gone"] = self.act[q].get("gone", 0) + 1
                if self.act[q]["gone"] > 5:
                    del self.act[q]
        yaw_min = float(P.get("side_yaw", 0.45))
        for q, r in cur.items():
            st, (gap, m) = self.act.get(q), mate.get(q, (9.0, None))
            if st is None:
                if g < self.rest.get(q, -1):
                    continue
                yo, ym = _E._side_offset(r["kps"]), (None if m is None else _E._side_offset(cur[m]["kps"]))
                if not (m is not None and gap < near and r.get("det") and yo is not None and yo >= yaw_min and ((ym is not None and ym >= yaw_min) or m in self.act)):
                    continue
                self.act[q] = dict(kps=np.asarray(r["kps"], np.float32).copy(), lmk=np.asarray(r["lmk"], np.float32).copy(), bbox=np.asarray(r["bbox"], np.float32).copy(),
                                   far=0, vel=np.zeros(2, np.float32), new=True)
        for q, st in list(self.act.items()):
            if q not in cur or st.pop("new", False):
                continue
            m = mate.get(q, (9.0, None))[1]
            A = None
            if cont and m is not None:
                o_prev = st["mate_lmk"] if st.get("mate_lmk") is not None else cur[m]["lmk"]
                A = _side_flow(self.prev, frame, st["kps"], st["lmk"], o_prev, cur[m]["lmk"], in_front=q in front)
            c0 = st["kps"].mean(0)
            if A is not None and float(np.linalg.norm(_hh_apply(A, [c0])[0] - c0)) > 0.25 * float(max(8.0, st["bbox"][2] - st["bbox"][0])):
                A = None
            moved[q] = A
        for q, st in list(self.act.items()):
            if q not in moved:
                continue
            r, (gap, m) = cur[q], mate.get(q, (9.0, None))
            A = moved[q]
            if A is None:
                B = moved.get(m)
                if B is not None:
                    c = st["kps"].mean(0)
                    t = _hh_apply(B, [c])[0] - c
                    self.stats["with_partner"] += 1
                else:
                    t = 0.7 * st["vel"]
                A = np.float32([[1, 0, t[0]], [0, 1, t[1]]])
            else:
                self.stats["flow"] += 1
            self._move(st, A)
            fw = float(max(8.0, st["bbox"][2] - st["bbox"][0]))
            if r.get("det"):
                d = np.asarray(r["kps"], np.float32).mean(0) - st["kps"].mean(0)
                off = float(np.linalg.norm(d)) / fw
                st["blind"] = 0
                # v11.2.232 (SDOS-232): a squeezed reading is at most about a third of a face off (measured 0.38). Further than side_let_go the face is simply somewhere
                # else - it left the kiss, the scene changed unnoticed, the person was found in another place - and the carry is wrong, not the detector: it ends on this
                # very frame. 11.2.231 took such an error back by a tenth of a face a frame; a real job was up to 13 face widths off.
                wr = float(r["bbox"][2] - r["bbox"][0]) / fw
                if off > float(P.get("side_let_go", 0.55)) or not (0.45 <= wr <= 1.9):
                    del self.act[q]
                    self.stats["let_go"] += 1
                    self.rest[q] = g + int(P.get("side_rest", 12))
                    continue
                self.stats["max_off"] = max(self.stats["max_off"], off)
                if m is None or gap >= apart:
                    st["far"] += 1
                    w = 0.25 + 0.15 * st["far"]                              # clear of the partner: back onto the detector within a few frames
                    if w >= 1.0:
                        del self.act[q]
                        self.parted[q] = g
                        self.stats["handed"] += 1
                        continue
                    self._toward(st, r, w)
                else:
                    st["far"] = 0
                    om = self.act[m]["lmk"] if m in self.act else np.asarray(cur[m]["lmk"], np.float32)
                    up = 0.5 * (st["kps"][0] + st["kps"][1]) - 0.5 * (st["kps"][3] + st["kps"][4])
                    up = up / (float(np.linalg.norm(up)) + 1e-6)
                    pk = self.act[m]["kps"] if m in self.act else np.asarray(cur[m]["kps"], np.float32)
                    n = _E._facing(st["kps"], up) - _E._facing(pk, up)       # toward the partner: they look at each other (the 5 points of two mouths that meet all but
                    if float(np.linalg.norm(n)) < 1.0:                       # coincide, so the stretch between them says nothing)
                        n = om.mean(0) - st["lmk"].mean(0)
                        n = n - 0.8 * float(n @ up) * up
                    n = n / (float(np.linalg.norm(n)) + 1e-6)
                    along = float(d @ n)
                    side = d - along * n
                    k_t, k_a, k_s = float(P.get("side_pull", 0.30)), float(P.get("side_pull_away", 0.02)), float(P.get("side_pull_across", 0.06))
                    clear = float(np.clip((gap + 0.02) / 0.10, 0.0, 1.0))    # 1 = still clear of the partner: the reading is whole
                    agree = float(np.clip((0.07 - off) / 0.04, 0.0, 1.0))    # 1 = the reading is where the pixels say: it is whole too (the face in front)
                    f = 1.0 if q in front else max(clear, agree)             # the detector reads the face in front right: nothing covers it
                    ka, ks = k_a + (k_t - k_a) * f, k_s + (k_t - k_s) * f
                    t = n * along * (k_t if along > 0 else ka) + side * ks
                    # a squeezed reading is at most about a third of a face off: anything beyond that is the carry's own error, and is taken back
                    over = off - float(P.get("side_max_off", 0.34))
                    if over > 0.0:
                        t = t + d / (off + 1e-6) * min(over, 0.10)
                    self._move(st, np.float32([[1, 0, t[0]], [0, 1, t[1]]]))
                    if f > 0.0:
                        self._toward(st, r, 0.25 * f, centre=False)          # size and shape from a whole reading only
            else:
                # v11.2.232: not seen at all. The pixels alone carry it for a moment only; after that the job's own rules for a face that is not found apply
                st["blind"] = st.get("blind", 0) + 1
                if st["blind"] > int(P.get("side_blind", 10)):
                    del self.act[q]
                    self.stats["unseen"] += 1
                    self.rest[q] = g + int(P.get("side_rest", 12))
                    continue
            c1 = st["kps"].mean(0)
            st["vel"] = 0.6 * st["vel"] + 0.4 * (c1 - st.get("c", c1))
            st["c"] = c1
        for q, st in self.act.items():
            m = mate.get(q, (9.0, None))[1]
            st["mate_lmk"] = None if m is None else np.array(self.act[m]["lmk"] if m in self.act else cur[m]["lmk"], np.float32)
            if q in cur:
                out[q] = (st["kps"].copy(), st["bbox"].copy(), st["lmk"].copy())
                self.stats["faces"] += 1
        if out:
            self.over[g] = out
            self.stats["frames"] += 1
        nr = {q for q, k in self.parted.items() if q not in out and g - k <= int(P.get("side_part_frames", 45))}
        if nr:
            self.near[g] = nr
        self.prev = frame
        if len(self.over) > 1200:
            for k_ in sorted(self.over)[:-600]:
                del self.over[k_]
                self.near.pop(k_, None)

    @staticmethod
    def _move(st, A):
        sc = float(np.hypot(A[0, 0], A[1, 0]))
        bb = st["bbox"]
        cc = _hh_apply(A, [[(bb[0] + bb[2]) * 0.5, (bb[1] + bb[3]) * 0.5]])[0]
        hw, hh = (bb[2] - bb[0]) * 0.5 * sc, (bb[3] - bb[1]) * 0.5 * sc
        st["bbox"] = np.float32([cc[0] - hw, cc[1] - hh, cc[0] + hw, cc[1] + hh])
        st["kps"], st["lmk"] = _hh_apply(A, st["kps"]), _hh_apply(A, st["lmk"])

    @staticmethod
    def _toward(st, r, w, centre=True):
        """The carried face a share w nearer the detector's reading; centre=False: its shape and size only, not its place."""
        c = st["kps"].mean(0)
        cd = np.asarray(r["kps"], np.float32).mean(0)
        t = np.zeros(2, np.float32) if centre else (c - cd)
        st["kps"] = (st["kps"] * (1 - w) + (np.asarray(r["kps"], np.float32) + t) * w).astype(np.float32)
        if np.shape(r["lmk"]) == np.shape(st["lmk"]):
            st["lmk"] = (st["lmk"] * (1 - w) + (np.asarray(r["lmk"], np.float32) + t) * w).astype(np.float32)
        st["bbox"] = (st["bbox"] * (1 - w) + (np.asarray(r["bbox"], np.float32) + np.float32([t[0], t[1], t[0], t[1]])) * w).astype(np.float32)


_SH = _SideHold()


_CLEAN_STATS = {"outline": 0, "jump": 0}


def _aligned_outline(rec):
    """A record's outline in the face's own crop (0-1), and the matrix back to the picture."""
    M = np.asarray(_E.estimate_norm(rec["kps"], 128), np.float32).reshape(2, 3)
    return (np.asarray(rec["lmk"], np.float32).reshape(-1, 2) @ M[:, :2].T + M[:, 2]) / 128.0, cv2.invertAffineTransform(M)


def _clean_readings(timeline, lo, cuts=(), reach=7):
    """v11.2.255 (SDOS-255): one person's detections from frame ``lo`` on, checked against those around them - before AND after, the job has both.

    As an object reaches the mouth the outline model folds the whole outline up for a frame or two (to a sixth of its area, measured), and the paint with it: the
    original flashed up. And a face lost for one frame was taken from a spot beside it: the paint jumped off the face and back. So: an outline whose area or shape is
    far from that of its neighbours is replaced by theirs (placed by its own 5 points); a reading far off the line between the one before and the one after, when those
    two agree, is dropped (the frames around it then place the face). Returns the timeline."""
    real = [(g, r) for g, r in timeline if r.get("det") and r.get("lmk") is not None]
    if len(real) < 4:
        return timeline
    drop = set()
    same_shot = lambda a, b: not any(min(a, b) < c <= max(a, b) for c in cuts)
    for i in range(1, len(real) - 1):
        g, r = real[i]
        if g < lo or real[i - 1][0] in drop:
            continue
        for j in range(i + 1, min(i + 4, len(real))):                          # (one to three wrong ones in a row)
            (ga, a), (gb, b) = real[i - 1], real[j]
            if gb - ga > 8 or not same_shot(ga, gb):
                break
            fw = 0.5 * float(np.sqrt(max(1.0, _area_box(a["bbox"]))) + np.sqrt(max(1.0, _area_box(b["bbox"]))))
            ca, cb, c = a["kps"].mean(0), b["kps"].mean(0), r["kps"].mean(0)
            t = (g - ga) / float(gb - ga)
            off, way = float(np.linalg.norm(c - (ca * (1 - t) + cb * t))), float(np.linalg.norm(cb - ca))
            if off > 0.28 * fw and way < 0.12 * fw and off > 2.5 * way:
                drop.update(real[k][0] for k in range(i, j))
                break
    _CLEAN_STATS["jump"] += len(drop)
    timeline = [(g, r) for g, r in timeline if g not in drop]
    real = [(g, r) for g, r in real if g not in drop]
    try:
        shapes = [_aligned_outline(r) for _, r in real]
    except Exception:
        return timeline
    area = [float(cv2.contourArea(cv2.convexHull(p.astype(np.float32)))) for p, _ in shapes]
    fixed = {}
    for i, (g, r) in enumerate(real):
        if g < lo:
            continue
        near = [k for k in range(len(real)) if k != i and abs(real[k][0] - g) <= reach and same_shot(real[k][0], g) and shapes[k][0].shape == shapes[i][0].shape]
        if len(near) < 4:
            continue
        am = float(np.median([area[k] for k in near]))
        if am <= 1e-4:
            continue
        med = np.median(np.stack([shapes[k][0] for k in near]), axis=0)
        far = float(np.median(np.linalg.norm(shapes[i][0] - med, axis=1)))
        if area[i] < 0.72 * am or area[i] > 1.45 * am or far > 0.12:
            IM = shapes[i][1]
            fixed[g] = ((med * 128.0) @ IM[:, :2].T + IM[:, 2]).astype(np.float32)
    if not fixed:
        return timeline
    _CLEAN_STATS["outline"] += len(fixed)
    return [(g, dict(r, lmk=fixed[g]) if (g in fixed and r.get("det")) else r) for g, r in timeline]


def _area_box(b):
    b = np.asarray(b, np.float32).reshape(-1)[:4]
    return max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))


class _HeadFollow:
    """v11.2.254 (SDOS-254): a painted face the detector (or a rule after it) has lost is followed by its own pixels.

    Until now such a face was held where it was last seen, dimmed within 0.75-2 s, and the original came back - in a kiss as soon as BOTH
    faces were lost at once (the long hold of 11.2.176 needs the partner to be seen; user job 6348F56B, frames 980-1003). Here the last
    sure picture of the head is looked for in every following frame (_hh_ref_track: corners of the face, checked both ways), so the paint
    stays at full strength, in the right place and at the right angle, for as long as the picture itself says that the head is still there:
    corners agree AND the face region still looks like the reference. When that evidence is gone for hf_blind frames the rules of 11.2.253
    take over from there. Nothing is carried over a cut, and a face really detected again takes over within a few frames."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.prev, self.sure, self.act, self.over, self.last_g = None, {}, {}, {}, None
        self.stats = {"frames": 0, "runs": 0, "longest": 0, "returned": 0, "lost": 0, "turned": 0, "faults": 0,
                      "joined": 0, "backwards": 0}

    @staticmethod
    def enabled():
        return bool(int(_E._P.get("head_follow", 1)))

    def cut(self):
        self.prev, self.sure, self.act = None, {}, {}

    def apply(self, records, g):
        ov = self.over.get(int(g))
        if not ov:
            return records
        records = dict(records)
        for slot, r in ov.items():
            r0 = records.get(slot)
            r = dict(r)
            if r0 is not None:
                for k_ in ("seen_near", "xid_near"):
                    if k_ in r0:
                        r[k_] = r0[k_]
            records[slot] = r
        return records

    @staticmethod
    def _alike(ref, frame, T, lmk0, excl):
        """How alike the reference's face region and this frame's are (correlation of the greys, faces in front left out)."""
        a, off, s = ref["img"], ref["off"], float(ref["s"])
        h_, w_ = a.shape[:2]
        Tl, Tt = np.asarray(T[:, :2], np.float64), np.asarray(T[:, 2], np.float64)
        G = np.hstack([Tl / s, (Tl @ off.astype(np.float64) + Tt).reshape(2, 1)]).astype(np.float32)
        b = cv2.cvtColor(cv2.warpAffine(frame, G, (w_, h_), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                        borderMode=cv2.BORDER_REPLICATE), cv2.COLOR_BGR2GRAY)
        m = np.zeros((h_, w_), np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(np.round((np.asarray(lmk0, np.float32) - off) * s).astype(np.int32)), 255)
        Gi = cv2.invertAffineTransform(G)
        for el in excl or []:
            if el is not None:
                q = np.asarray(el, np.float32).reshape(-1, 2) @ Gi[:, :2].T + Gi[:, 2]
                cv2.fillConvexPoly(m, cv2.convexHull(np.round(q).astype(np.int32)), 0)
        on = m > 0
        if int(on.sum()) < 150:
            return 0.0
        x = cv2.GaussianBlur(a, (0, 0), 1.5)[on].astype(np.float32)
        y = cv2.GaussianBlur(b, (0, 0), 1.5)[on].astype(np.float32)
        x, y = x - x.mean(), y - y.mean()
        return float((x * y).sum() / (np.sqrt(float((x * x).sum()) * float((y * y).sum())) + 1e-6))

    def step(self, g, frame, records, touching, fps, is_cut=False):
        """Frames in order, once each; ``records``: the job's own geometry of frame g (not changed)."""
        g = int(g)
        if self.last_g is not None and g <= self.last_g:
            return
        self.last_g = g
        if is_cut:
            self.cut()
        prev = self.prev if (self.prev is not None and self.prev[0] == g - 1) else None
        out = {}
        for slot in set(self.sure) | set(self.act) | set(records):
            try:
                r = self._slot(slot, g, frame, records, prev, slot in touching, fps)
            except Exception as e:
                self.act.pop(slot, None); self.sure.pop(slot, None)
                self.stats["faults"] += 1
                logging.debug("head follow dropped for slot %s: %s", slot, e)
                r = None
            if r is not None:
                out[slot] = r
                self.stats["frames"] += 1
        self.prev = (g, frame, {s: r_.get("lmk") for s, r_ in list(records.items()) + list(out.items())})
        if out:
            self.over[g] = out
            if len(self.over) > 1200:
                for k_ in sorted(self.over)[:-600]:
                    del self.over[k_]

    def close(self, gidx, frames, seen, touching, fps, cuts, last):
        """After a chunk was followed forwards: every hole that ends in this chunk is followed BACKWARDS too, from the frame where the face is
        seen again, and the two are joined - all of the first near the start, all of the second near the end - so the error of either end
        never shows. A face seen for the first time is followed back to where its head came into the picture."""
        try:
            pos = {int(g): k for k, g in enumerate(gidx[:last + 1])}
            recs = {g: seen(g) for g in pos}
            for slot in {s_ for r_ in recs.values() for s_ in r_}:
                real = lambda g_: bool((recs[g_].get(slot) or {}).get("det")) and recs[g_][slot].get("lmk") is not None
                start = None
                for g in sorted(pos):
                    if g in cuts:
                        start = g
                    if real(g):
                        if start is not None and g - start >= 1:
                            self._back(slot, start, g, pos, frames, recs, touching, fps)
                        start = None
                    elif start is None:
                        start = g
        except Exception as e:
            self.stats["faults"] += 1
            logging.debug("head follow, backwards: %s", e)

    def _back(self, slot, a, b, pos, frames, recs, touching, fps):
        """The hole a..b-1 of one slot, seen again on b."""
        b_ = _HeadFollow()
        first = min(b - a, int(float(_E._P.get("hf_sec", 10.0)) * float(fps)))
        for g in [b + 1, b] + list(range(b - 1, b - first - 1, -1)):
            if g not in pos:
                continue
            r = recs[g] if g >= b else {s_: q for s_, q in recs[g].items() if s_ != slot}
            if g < b:                                                # (partners as they were followed forwards)
                r = {**r, **{s_: dict(q, det=True) for s_, q in (self.over.get(g) or {}).items() if s_ != slot}}
            b_.step(-g, frames[pos[g]], r, {slot} if slot in touching(g) else set(), fps)
            if g < b and slot not in b_.act:
                break
        old_ends = any(slot in (self.over.get(g) or {}) for g in range(a, b))
        for g in range(b - first, b):
            q = (b_.over.get(-g) or {}).get(slot)
            if q is None:
                continue
            o = self.over.setdefault(g, {})
            f = o.get(slot)
            if f is None or f["lmk"].shape != q["lmk"].shape:
                o[slot] = q
                self.stats["frames"] += 1
                self.stats["backwards"] += 1
                continue
            w = (g - a + 1.0) / (b - a + 1.0)
            off = float(np.linalg.norm(f["kps"].mean(0) - q["kps"].mean(0))) / float(max(8.0, q["bbox"][2] - q["bbox"][0]))
            if off > 0.20:                                           # two different places: one or the other, over a few frames
                w = float(np.clip((w - 0.5) * (b - a) / 6.0 + 0.5, 0.0, 1.0))
            j = dict(q if w >= 0.5 else f)
            for k_ in ("kps", "bbox", "lmk"):
                j[k_] = (f[k_] * (1.0 - w) + q[k_] * w).astype(np.float32)
            o[slot] = j
            self.stats["joined"] += 1
        if old_ends and (b_.over.get(-(b - 1)) or {}).get(slot) is not None:
            for g in range(b, b + int(_E._P.get("hf_back", 4)) + 1):       # it arrives on the detector's own reading: no hand-over needed
                (self.over.get(g) or {}).pop(slot, None)

    def _slot(self, slot, g, frame, records, prev, touch, fps):
        P = _E._P
        rec, st = records.get(slot), self.act.get(slot)
        real = rec is not None and bool(rec.get("det")) and rec.get("lmk") is not None
        if real:
            was = self.sure.get(slot)
            path = ([q for q in was[3] if g - q[0] <= 5] if was is not None else []) + [(g, rec["kps"].mean(0).astype(np.float32))]
            self.sure[slot] = (g, rec, bool(touch), path[-6:])
            if st is None:
                return None
            # seen again: over to the detector in a few frames, or at once when it is somewhere else
            st["back"] = st.get("back", 0) + 1
            kps, bbox, lmk = _HiddenHold._geom(st)
            fw = float(max(8.0, rec["bbox"][2] - rec["bbox"][0]))
            n_ = int(P.get("hf_back", 4))
            if (st["back"] > n_ or lmk.shape != rec["lmk"].shape
                    or float(np.linalg.norm(kps.mean(0) - rec["kps"].mean(0))) > 0.30 * fw):
                del self.act[slot]
                self.stats["returned"] += 1
                return None
            w = st["back"] / float(n_ + 1)
            st["T"] = _hh_compose(_hh_sim_fit(kps, kps * (1 - w) + rec["kps"] * w), st["T"])
            r = dict(rec)
            r["kps"] = (kps * (1 - w) + rec["kps"] * w).astype(np.float32)
            r["bbox"] = (bbox * (1 - w) + rec["bbox"] * w).astype(np.float32)
            r["lmk"] = (lmk * (1 - w) + rec["lmk"] * w).astype(np.float32)
            return r
        others = {s_: r_["lmk"] for s_, r_ in records.items() if s_ != slot and r_.get("det") and r_.get("lmk") is not None}
        if prev is not None:                                   # (a partner that is lost too: where it was followed to on the frame before)
            for s_, l in prev[2].items():
                if s_ != slot and s_ not in others and l is not None and s_ in self.act:
                    others[s_] = l
        others = list(others.values())
        if st is None:
            sure = self.sure.get(slot)
            if sure is None or sure[0] != g - 1 or prev is None:
                return None
            r0 = sure[1]
            o0 = [l for s_, l in prev[2].items() if s_ != slot and l is not None]
            near = [l for l in o0 if _hh_cover(r0["lmk"], l) > 0.02]
            ref = _hh_ref_make(prev[1], r0["kps"], r0["lmk"], near)
            if ref is None:
                return None
            st = {"rec": dict(r0), "ref": ref, "kps0": r0["kps"].copy(), "lmk0": r0["lmk"].copy(), "bbox0": r0["bbox"].copy(),
                  "T": np.float32([[1, 0, 0], [0, 1, 0]]), "age": 0, "blind": 0, "vel": np.zeros(2, np.float32), "touch": sure[2], "re": 0}
            if len(sure[3]) >= 2:                              # (it was already moving)
                st["vel"] = (sure[3][-1][1] - sure[3][0][1]) / float(max(1, sure[3][-1][0] - sure[3][0][0]))
            self.act[slot] = st
            self.stats["runs"] += 1
        st["back"] = 0
        st["age"] += 1
        # a lone head last seen turned past the side view is turning away: only a short hold, as before
        eg = st["rec"].get("eye_gap") if bool(int(P.get("turn_gap", 1))) else None
        away = not (touch or st["touch"]) and ((float(eg) <= float(P.get("turn_gap_back", 0.05))) if eg is not None else     # v11.2.259: told by the eyes, at any tilt
                                               float(_E._yaw_offset(st["rec"]["kps"]) or 0.0) >= float(P.get("hf_away_off", 2.2)))
        limit = float(P.get("hf_away_sec", 0.4)) if away else float(P.get("hf_sec", 10.0))
        if st["age"] > limit * float(fps):
            self.stats["turned" if away else "lost"] += 1
            del self.act[slot]; self.sure.pop(slot, None)
            return None
        k_was = _HiddenHold._geom(st)[0]
        # looked for where its speed takes it, then where it was
        T, _, _ = _hh_ref_track(st["ref"], frame, _hh_compose(np.float32([[1, 0, st["vel"][0]], [0, 1, st["vel"][1]]]), st["T"]), others)
        if T is None:
            T, _, _ = _hh_ref_track(st["ref"], frame, st["T"], others)
        like = self._alike(st["ref"], frame, T, st["lmk0"], others) if T is not None else 0.0
        if T is not None and like >= float(P.get("hf_alike", 0.60)):
            st["T"], st["blind"] = T, 0
        else:
            # the head changed too much for its reference (it turned, or an expression): on from the frame before, with a new reference there
            ok = False
            if prev is not None and st["blind"] == 0 and st["re"] < int(P.get("hf_renew", 8)):    # (only from a frame it was surely on)
                kps, bbox, lmk = _HiddenHold._geom(st)
                ref = _hh_ref_make(prev[1], kps, lmk, [l for l in others if _hh_cover(lmk, l) > 0.02])
                if ref is not None:
                    T2, _, _ = _hh_ref_track(ref, frame, np.float32([[1, 0, 0], [0, 1, 0]]), others)
                    if T2 is not None and self._alike(ref, frame, T2, lmk, others) >= float(P.get("hf_alike_renew", 0.80)):
                        st.update(ref=ref, kps0=kps, lmk0=lmk, bbox0=bbox, T=T2, blind=0, re=st["re"] + 1)
                        st.pop("F", None)
                        ok = True
            if not ok:
                st["blind"] += 1
                if st["blind"] > int(P.get("hf_blind", 8)):
                    self.stats["lost"] += 1
                    del self.act[slot]; self.sure.pop(slot, None)
                    return None
        st["T"] = _HiddenHold._smooth_T(st, P)
        kps, bbox, lmk = _HiddenHold._geom(st)
        st["vel"] = (0.5 * st["vel"] + 0.5 * (kps.mean(0) - k_was.mean(0))).astype(np.float32)
        self.stats["longest"] = max(self.stats["longest"], st["age"])
        r = dict(st["rec"])
        r.update(kps=kps.copy(), bbox=bbox.copy(), lmk=lmk.copy(), hit_bbox=bbox.copy(), det=False, follow_px=True)
        return r


_HF = _HeadFollow()


def _contact_apart(faces, tracker):
    """v11.2.176 (SDOS-176, from v11.2.144): pairs of detections that are two different people, by the tracker's geometry. In a
    side-view kiss the partner fills half of a face's ArcFace crop, so the two embeddings agree at 0.8-0.9 and the de-duplication
    (0.55) merged them into one face: the face behind was gone before the tracker saw it. Each must sit where a different
    established person was last really seen (mutual nearest), its points nearer that person's last points than the other's,
    and the boxes must be two faces (overlap under 0.40)."""
    out = set()
    try:
        if not bool(_E._P.get("contact_follow", 1)) or tracker is None or len(faces) < 2:
            return out
        trs = [(s, t) for s, t in tracker.tracks.items()
               if t is not None and t.established and getattr(t, "last_hit_bbox", None) is not None
               and int(getattr(t, "missed", 0) or 0) <= 30]
        if len(trs) < 2:
            return out
        cd = _E._cdist_norm
        near_t = {s: min(range(len(faces)), key=lambda k: cd(t.last_hit_bbox, faces[k].bbox)) for s, t in trs}
        mine = {}
        for k, f in enumerate(faces):
            s = min(trs, key=lambda st: cd(st[1].last_hit_bbox, f.bbox))[0]
            if near_t.get(s) == k:
                mine[k] = s

        def _kc(p):
            if p is None or np.size(p) < 10:
                return None
            return np.asarray(p, np.float32).reshape(-1, 2).mean(0)
        tk = {s: _kc(getattr(t, "last_hit_kps", None)) for s, t in trs}
        ks = sorted(mine)
        for a_ in range(len(ks)):
            for b_ in range(a_ + 1, len(ks)):
                ka, kb = ks[a_], ks[b_]
                sa, sb = mine[ka], mine[kb]
                fa, fb = faces[ka], faces[kb]
                if sa == sb or _bbox_iou(fa.bbox, fb.bbox) >= 0.40:
                    continue
                ca, cb = _kc(getattr(fa, "kps", None)), _kc(getattr(fb, "kps", None))
                if ca is None or cb is None or tk.get(sa) is None or tk.get(sb) is None:
                    if _E._two_boxes(fa.bbox, fb.bbox):
                        out.add((id(fa), id(fb))); out.add((id(fb), id(fa)))
                    continue
                if ((float(np.linalg.norm(ca - tk[sa])) < float(np.linalg.norm(ca - tk[sb]))
                        and float(np.linalg.norm(cb - tk[sb])) < float(np.linalg.norm(cb - tk[sa])))
                        or _E._two_boxes(fa.bbox, fb.bbox)):
                    # (or the boxes are two faces: in a side-view kiss the points of both faces sit within ~20 px)
                    out.add((id(fa), id(fb))); out.add((id(fb), id(fa)))
    except Exception as _e:
        logging.debug("contact apart skipped: %s", _e)
    return out


_ARC_STATS = {"reused": 0, "frames": 0}


def _arc_reuse(faces, tracker, smap):
    """v11.2.203 (SDOS-203): skip the ArcFace pass (about 0.12 s per face on 2 CPU threads) on frames where it cannot change who
    is who: a two-person job, exactly two faces found, each one sitting on its own person's box from the call before (overlap
    0.5 or more with it, under 0.1 with the other), the two far apart (centres 1.5 face sizes or more), neither person missed or
    crossing the other. Each face then carries its own person's identity as already learned. Every third call is still
    embedded (a check), and contact, a crossing, a third face, a missed person or a new shot always embed. The masks and the
    occlusion model do not use embeddings. Switch: swap_engine._P["arc_skip"] (0 = embed every face, as v11.2.92)."""
    try:
        _ARC_STATS["frames"] += 1
        if (not int(_E._P.get("arc_skip", 1)) or not _ARC_STATS.get("on", True) or tracker is None or len(faces) != 2
                or len(smap or {}) != 2):
            return 0
        if int(getattr(tracker, "_call_n", 0) or 0) % 3 == 0:
            return 0
        if int(getattr(tracker, "_call_n", 0) or 0) < int(getattr(tracker, "_arc_block_until", -1) or -1):
            return 0                                # (a checked frame disagreed recently: a new shot, people swapped)
        if any(getattr(f, "normed_embedding", None) is not None for f in faces):
            return 0
        trs = [t for t in tracker.tracks.values() if t is not None]
        if len(trs) != 2:
            return 0
        for t in trs:
            if (not t.established or t.emb is None or int(getattr(t, "missed", 0) or 0) != 0 or getattr(t, "crossing", False)
                    or getattr(t, "last_hit_bbox", None) is None):
                return 0
        if _E._cdist_norm(faces[0].bbox, faces[1].bbox) < 1.5 or _E._cdist_norm(trs[0].last_hit_bbox, trs[1].last_hit_bbox) < 1.5:
            return 0
        pick = {}
        for k, f in enumerate(faces):
            ious = [_bbox_iou(f.bbox, t.last_hit_bbox) for t in trs]
            a = int(np.argmax(ious))
            if ious[a] < 0.5 or ious[1 - a] >= 0.1:
                return 0
            pick[k] = trs[a]
        if pick[0] is pick[1]:
            return 0
        for k, f in enumerate(faces):
            e = np.asarray(pick[k].emb, np.float32).reshape(-1)
            e = e / max(1e-9, float(np.linalg.norm(e)))
            f.embedding = e                     # (insightface's Face derives normed_embedding from embedding; read-only there)
            try:
                if getattr(f, "normed_embedding", None) is None:
                    f.normed_embedding = e
            except Exception:
                pass
            f._emb_img = None
            f._emb_kps = None
            f._arc_reused = True
        _ARC_STATS["reused"] += 2
        return 2
    except Exception as _e:
        logging.debug("arc reuse skipped: %s", _e)
        return 0


def _arc_verify(assigned, tracker):
    """v11.2.203: on a frame whose faces were really embedded (not reused), each face must read as its own person at least as
    much as the other (within 0.05). If not - a new shot with the two people on swapped sides, say - the ArcFace skip stops for
    60 calls, so the tracker's own relabelling (which needs several real embeddings in a row) is never held off by reuse."""
    try:
        if not assigned or len(assigned) != 2 or tracker is None:
            return
        if any(getattr(f, "_arc_reused", False) for f in assigned.values()):
            return
        trs = {s: tracker.tracks.get(s) for s in assigned}
        for s, f in assigned.items():
            e = getattr(f, "normed_embedding", None)
            o = [t for s2, t in trs.items() if s2 != s]
            if e is None or trs[s] is None or trs[s].emb is None or not o or o[0] is None or o[0].emb is None:
                continue
            e = np.asarray(e, np.float32).reshape(-1)
            own = float(e @ np.asarray(trs[s].emb, np.float32).reshape(-1)) / max(1e-9, float(np.linalg.norm(trs[s].emb)))
            oth = float(e @ np.asarray(o[0].emb, np.float32).reshape(-1)) / max(1e-9, float(np.linalg.norm(o[0].emb)))
            if oth > own + 0.05:
                tracker._arc_block_until = int(getattr(tracker, "_call_n", 0) or 0) + 60
                _ARC_STATS["blocked"] = _ARC_STATS.get("blocked", 0) + 1
                return
    except Exception as _e:
        logging.debug("arc verify skipped: %s", _e)


def _cont_patches(frm, faces):
    """v11.2.231 (SDOS-231): a small grey picture of each detection's box, kept on the face: the tracker's continuity rule compares it with the last look's."""
    try:
        h, w = frm.shape[:2]
        for f in faces or []:
            b = np.asarray(f.bbox, np.float32).reshape(-1)[:4]
            side = 1.25 * float(max(b[2] - b[0], b[3] - b[1])); cx, cy = 0.5 * float(b[0] + b[2]), 0.5 * float(b[1] + b[3])
            x1, y1, x2, y2 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2)), int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
            if x2 - x1 < 12 or y2 - y1 < 12:
                continue
            p = cv2.resize(cv2.cvtColor(frm[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
            f._patch = cv2.GaussianBlur(p, (0, 0), 1.2).astype(np.float32)
    except Exception as e:
        logging.debug("continuity patches skipped: %s", e)


def _persistent_track_pairs(faces, smap, refs, tracker, max_faces, frame_shape=None,
                            dt_frames=1.0):
    """Associate detections to replacement slots via the v11 MultiFaceTracker.

    Replaces the old greedy slot-by-slot loop. Three properties matter here:

    * assignment is globally optimal, so slot #0 can no longer grab slot #1's
      face merely because it was iterated first;
    * an established slot keeps its binding unless a rival is better by a real
      margin for several consecutive frames, so a 1-3 frame embedding wobble on
      a profile turn cannot cause a label flip;
    * while two tracks overlap (a hug or a kiss) embeddings are distrusted
      entirely and motion decides, because ArcFace is least reliable exactly
      when two faces are cheek to cheek.

    Each returned face carries the ``_track`` that owns its temporal state, so
    the compositor can apply that identity's mask and colour EMAs.
    """
    if not smap:
        return []
    if not isinstance(tracker, _E.MultiFaceTracker):
        return []

    ref_map = {}
    for j, src in smap.items():
        r = refs[j] if refs and j < len(refs) and refs[j] is not None else None
        # Never fall back to the replacement photo embedding. That vector is
        # not the person in the video; using it as a match key can bind the
        # man's slot to the woman (and vice versa) on the first frames.
        ref_map[j] = r

    # Deferred recognition is paid for HERE, once, on the set that survived
    # every merge, dedupe and reliability gate - and never on the faces those
    # gates discarded. The tracker therefore receives exactly the faces it
    # always did, carrying exactly the embeddings it always did.
    faces = _as_face_list(faces)
    try:
        _arc_reuse(faces, tracker, smap)          # v11.2.203: two people far apart and clearly tracked - no new ArcFace pass
        _embed_faces(faces)
        # _dedupe_faces ran inside _fa_get without embeddings, where it falls
        # back to IoU plus a centre-distance test (it is written to degrade
        # that way). Now that the embeddings exist, run it once more so the
        # one case the fallback cannot see - two boxes barely overlapping that
        # are the same person - is still caught.
        # v11.2.176: but never two people the tracker sees in contact, each where it was last seen (_contact_apart)
        _apart = _contact_apart(faces, tracker)
        if _apart:
            tracker.contact_apart_n = int(getattr(tracker, "contact_apart_n", 0) or 0) + 1
        faces = _dedupe_faces(faces, apart=_apart)
    except Exception as e:
        logging.debug("deferred embedding stage skipped: %s", e)

    assigned = tracker.assign(faces, ref_map, dt_frames=dt_frames)
    _arc_verify(assigned, tracker)                # v11.2.203: a checked frame that disagrees stops the ArcFace skip for 60 calls
    _mark_cross_identity(assigned, tracker)

    # v11.1.9: stamp frame size onto every live track so predict() can freeze
    # once the bbox leaves the shot.
    if frame_shape is not None:
        try:
            _fh, _fw = int(frame_shape[0]), int(frame_shape[1])
            for _tr in tracker.tracks.values():
                if _tr is not None:
                    _tr._frame_wh = (_fw, _fh)
        except Exception:
            pass

    pairs = []
    for slot in sorted(assigned.keys()):
        if slot not in smap:
            continue
        f = assigned[slot]
        tr = tracker.tracks.get(slot)
        try:
            f._track = tr
            f._slot = slot
            if frame_shape is not None:
                f._frame_shape = (int(frame_shape[0]), int(frame_shape[1]))
            # Phase 1: Add boundary confidence penalty to occlusion guard
            is_marginal = _face_looks_marginal(f)
            boundary_conf = 1.0
            if HAS_PHASE1 and frame_shape is not None:
                boundary_conf = validate_detection_confidence(
                    f.bbox, frame_shape,
                    getattr(f, "landmark_2d_106", None)
                )
            # Occlusion guard for multi-face crossings / frame-boundary clips.
            # Moderate profile alone must NOT trip the guard on single-face
            # (that over-trimmed and looked like flicker). is_marginal still
            # applies when tracks are crossing or multiple slots are live.
            # n_live used to count tracker.tracks entries, which are created
            # for every slot up front and are never None - so it was a constant
            # equal to the slot count, and `multi_or_cross` was simply always
            # True whenever more than one face was configured. Count tracks
            # that are actually live.
            n_live = 0
            try:
                n_live = sum(1 for _t in tracker.tracks.values()
                             if _t is not None and _t.established
                             and int(getattr(_t, "missed", 0) or 0) <= 2)
            except Exception:
                n_live = 0
            multi_or_cross = bool(tr is not None and tr.crossing) or n_live >= 2

            # Continuous, not boolean. A guard that snaps between 0 and 1
            # changes the mask silhouette - and therefore the colour statistics
            # weighted by that mask - in a single frame, so each toggle moved
            # both the outline and the brightness. TrackState.ramp_occlusion()
            # slews it instead.
            want = 0.0
            if tr is not None and tr.crossing:
                want = max(want, 1.0)
            if is_marginal and multi_or_cross:
                want = max(want, 0.75)
            if boundary_conf < 0.75:
                want = max(want, float(np.clip((0.75 - boundary_conf) / 0.35, 0.0, 1.0)))
            f._occlusion_guard = (tr.ramp_occlusion(want) if tr is not None else want)
        except Exception:
            pass
        # v11.1.10: gate live too — frozen reacquire must not paint hair.
        if not _face_swap_allowed(f):
            continue
        pairs.append((f, smap[slot]))
        if len(pairs) >= max_faces:
            break
    return pairs


def _carry_pairs(tracker, smap, max_faces, advance=True, dt_frames=1.0):
    """Swap pairs for slots the detector did not see this frame.

    This is what replaces "fall back to the original frame". A single original
    frame dropped between swapped frames is the most visible artefact a face
    swap can produce — it reads as the real face flashing back. A predicted
    face still carries valid 5-point kps, which is all inswapper needs, so the
    swap keeps running through detector gaps and short occlusions instead of
    blinking. Prediction is bounded: once a track has been missing too long,
    carry stops rather than hallucinating a face indefinitely.
    """
    if not smap or not isinstance(tracker, _E.MultiFaceTracker):
        return []
    if advance:
        for tr in tracker.tracks.values():
            tr.predict(dt_frames)
    carried = tracker.carry(slots=set(smap.keys()))
    pairs = []
    for slot in sorted(carried.keys()):
        pf = carried[slot]
        tr = tracker.tracks.get(slot)
        try:
            pf._track = tr
            pf._slot = slot
            pf._occlusion_guard = tr.ramp_occlusion(0.85) if tr is not None else 0.85
            # v11.1.9: attach frame shape so containment / drift gates work on
            # predicted faces (TrackState._frame_wh set on assign/bind).
            if tr is not None and getattr(tr, "_frame_wh", None) is not None:
                _W, _H = tr._frame_wh
                pf._frame_shape = (int(_H), int(_W))
        except Exception as e:
            logging.warning("could not tag carried face for slot %s: %s", slot, e)
        # Predicted geometry is only used for a short detector blink.
        # Longer gaps / looking-down / out-of-frame must NOT paste a face.
        if not _face_swap_allowed(pf):
            continue
        pairs.append((pf, smap[slot]))
        if len(pairs) >= max_faces:
            break
    return pairs


_ONE_STATS = {"side_kept": 0, "refused": 0, "partner": 0}
_ONE_OTHERS = []            # v11.2.254: what the people who are NOT the chosen one look like (faces seen clear of them while they were surely recognised)


def _one_not_them(f, prev_bbox, prev_kps, sim):
    """v11.2.254 (SDOS-254), one-person jobs: this detected face is somebody else - it looks the other way than the head being painted did a moment
    ago (a head does not go from one profile to the other between two frames; in a kiss the partner does), or it reads more like a person who was
    seen beside them. Never said of a face that is clearly recognised (0.45)."""
    try:
        me = float(sim(f))
        if me >= 0.45:
            return False
        e = getattr(f, "normed_embedding", None)
        if e is not None and _ONE_OTHERS and max(float(np.dot(e, o)) for o in _ONE_OTHERS) > me + 0.05:
            return True
        if prev_kps is None or prev_bbox is None or _box_center_dist_norm(prev_bbox, f.bbox) > 1.5:
            return False
        a, b = _side_sign(prev_kps), _side_sign(f.kps)
        return abs(a) >= 0.30 and abs(b) >= 0.30 and a * b < 0.0
    except Exception:
        return False


def _one_learn_others(faces, chosen, sim):
    """v11.2.254: faces beside the chosen one, while that one is surely recognised and nobody touches anybody."""
    try:
        if sim(chosen) < 0.45:
            return
        for f in faces:
            e = getattr(f, "normed_embedding", None)
            if f is chosen or e is None or sim(f) >= 0.25 or _bbox_iou(f.bbox, chosen.bbox) >= 0.02:
                continue
            if not _ONE_OTHERS or max(float(np.dot(e, o)) for o in _ONE_OTHERS) < 0.80:
                _ONE_OTHERS.append(np.asarray(e, np.float32).copy())
                del _ONE_OTHERS[:-24]
    except Exception:
        pass


def _one_last_kps(timeline, g, cuts, most):
    """The five points of the last real sighting, when it is at most ``most`` frames old and in this shot."""
    for gg, r in reversed(timeline or []):
        if r.get("det"):
            if int(g) - int(gg) > most or any(int(gg) < int(c) <= int(g) for c in (cuts or ())):
                return None
            return r["kps"]
    return None


def _side_continues(faces, prev_bbox, prev_kps, sim):
    """v11.2.254 (SDOS-254): the detected face that continues the side view being painted, or None: most of the last box, much the same width,
    turned the SAME way (in a kiss the partner's face looks the other way) and not reading as a stranger (0.05 or more)."""
    try:
        was = _side_sign(prev_kps)
        best = None
        for f in faces:
            k = getattr(f, "kps", None)
            if k is None:
                continue
            now = _side_sign(k)
            if abs(now) < 0.30 or now * was <= 0.0:
                continue
            iou = _bbox_iou(prev_bbox, f.bbox)
            rw = float(f.bbox[2] - f.bbox[0]) / max(1.0, float(prev_bbox[2] - prev_bbox[0]))
            if iou >= 0.50 and 0.7 <= rw <= 1.4 and sim(f) >= 0.05 and (best is None or iou > best[0]):
                best = (iou, f)
        return None if best is None else best[1]
    except Exception:
        return None


def _pairs_for_frame(
    faces,
    smap,
    refs,
    max_faces=99,
    prev_bbox=None,
    frame_bgr=None,
    prev_bboxes=None,
    locked_emb=None,
    prev_kps=None,
):
    """Assign detected target faces to replacement slots without identity cross-over.

    For 2+ faces, identity similarity is deliberately dominant and ambiguous/low-
    confidence assignments are rejected rather than guessing. ``prev_bboxes`` is
    ordered by replacement slot, not by detector/face order.
    """
    if _empty(faces) or _empty(smap):
        return []
    smap = _limit_smap(smap, max_faces)
    max_faces = min(int(max_faces), max(1, len(smap)))
    faces = _sort_faces_left(faces)

    if max_faces == 1:
        only = smap.get(0) or next(iter(smap.values()))
        best = None
        ref0 = locked_emb if locked_emb is not None else (refs[0] if refs and len(refs) > 0 else None)
        # 0.32 is the floor for a person who has just walked in. 0.40
        # rejected that entry and the frame went back to the original.
        _ID_MIN = 0.32
        _ID_MARGIN = 0.10
        if ref0 is not None:
            def _id_sim(f):
                try:
                    return float(np.dot(f.normed_embedding, ref0))
                except Exception:
                    return -1.0
            if bool(int(_E._P.get("one_partner_out", 0))):
                _them = [f for f in faces if not _one_not_them(f, prev_bbox, prev_kps, _id_sim)]
                _ONE_STATS["partner"] += len(faces) - len(_them)
                if not _them:
                    _ONE_STATS["refused"] += 1
                    return []                         # (the head itself is followed by its pixels: _HeadFollow)
                everyone, faces = faces, _them
            else:
                everyone = faces
            ranked = sorted(faces, key=_id_sim, reverse=True)
            top = ranked[0]
            top_sim = _id_sim(top)
            # The head we were already painting. A turn, an open mouth or
            # the first frames after a split crush the embedding. Staying
            # on that box is the swap. Leaving it is the original face.
            on_head = None
            if prev_bbox is not None:
                near = []
                for f in faces:
                    try:
                        if (_bbox_iou(prev_bbox, f.bbox) >= 0.15
                                or _box_center_dist_norm(prev_bbox, f.bbox) < 0.55):
                            near.append(f)
                    except Exception:
                        pass
                if near:
                    on_head = max(near, key=_id_sim)
            if on_head is not None and _id_sim(on_head) >= 0.20:
                best = on_head
            elif (prev_bbox is not None and prev_kps is not None and top_sim < 0.32
                    and bool(int(_E._P.get("one_side_keep", 1)))
                    and _side_continues(faces, prev_bbox, prev_kps, _id_sim) is not None):
                # v11.2.254 (SDOS-254): a head in full side view reads 0.1-0.3 even against its own picture
                best = _side_continues(faces, prev_bbox, prev_kps, _id_sim)
                _ONE_STATS["side_kept"] += 1
            elif top_sim >= 0.32:
                # Same person, new place. Do not demand the old box.
                best = top
            else:
                _ONE_STATS["refused"] += 1
                return []
            _one_learn_others(everyone, best, _id_sim)
        elif prev_bbox is not None:
            ranked = sorted(faces, key=lambda f: _box_center_dist_norm(prev_bbox, f.bbox))
            if _box_center_dist_norm(prev_bbox, ranked[0].bbox) < 0.70:
                best = ranked[0]
        if best is None:
            if ref0 is not None:
                return []
            def _open_score(f):
                area = _area(f)
                front = _frontal_score(f)
                det = _fnum(getattr(f, "det_score", 0.5), 0.5)
                return front * 0.45 + det * 0.30 + min(area / 80000.0, 1.0) * 0.25
            best = max(faces, key=_open_score)
        return [(best, only)]

    # Multi-face: slot identity is tied to the target embedding captured in the UI.
    # Never use detector order as identity. This is the key protection against the
    # first replacement appearing on the second person when people cross/occlude.
    src_items = []
    slot_prev = list(prev_bboxes) if prev_bboxes else []
    for j, src in smap.items():
        # Only a captured TARGET embedding is identity. The replacement
        # photo's ArcFace vector is a different person and must not be used
        # as a match key (that is how a man/woman pair can cross).
        ref_e = refs[j] if refs and j < len(refs) and refs[j] is not None else None
        src_items.append((j, src, ref_e))
    if not src_items:
        return []

    n_f, n_s = len(faces), len(src_items)
    cost = [[1e6] * n_s for _ in range(n_f)]
    sims = [[-1.0] * n_s for _ in range(n_f)]
    spatials = [[0.0] * n_s for _ in range(n_f)]

    for fi, f in enumerate(faces):
        f_emb = getattr(f, "normed_embedding", None)
        for si, (j, src, ref_e) in enumerate(src_items):
            sim = float(np.dot(f_emb, ref_e)) if f_emb is not None and ref_e is not None else -1.0
            sims[fi][si] = sim
            pb = slot_prev[si] if si < len(slot_prev) else None
            if pb is None and si == 0 and prev_bbox is not None:
                pb = prev_bbox
            if pb is not None:
                iou = _bbox_iou(pb, f.bbox)
                cdist = _box_center_dist_norm(pb, f.bbox)
                spatial = max(iou, max(0.0, 1.0 - cdist * 0.75))
            else:
                spatial = 0.0
            spatials[fi][si] = spatial
            # A target reference is authoritative. Reject weak identity matches.
            # The spatial term helps through head turns without being allowed to
            # override a clearly better identity match.
            # Profile / partial faces crush ArcFace similarity. If the box
            # is still on the same head as last frame, keep the assignment.
            if ref_e is not None and sim < 0.18 and spatial < 0.22:
                continue
            cost[fi][si] = 0.50 * (1.0 - max(sim, -1.0)) + 0.44 * (1.0 - spatial) + 0.06 * (1.0 - spatial)

    # Same solver as the video tracker: exhaustive over column choices only,
    # which visits each distinct assignment once instead of k! times over.
    assign = sorted(_E.optimal_assignment(cost).items())
    pairs = []
    used_src, used_face = set(), set()
    for fi, si in assign:
        if fi in used_face or si in used_src:
            continue
        if cost[fi][si] >= 1e5:
            continue
        j, src, ref_e = src_items[si]
        sim = sims[fi][si]

        # Ambiguity guard: if another slot has a materially better identity score,
        # do not let Hungarian's spatial tie-breaker steal this face.
        if ref_e is not None:
            other_sims = [sims[fi][sj] for sj in range(n_s) if sj != si and sims[fi][sj] > -1.0]
            best_other = max(other_sims) if other_sims else -1.0
            if (sim < 0.16 and spatials[fi][si] < 0.22) or (best_other > -1.0 and sim + 0.050 < best_other and spatials[fi][si] < 0.40):
                continue

        pairs.append((faces[fi], src))
        used_src.add(si)
        used_face.add(fi)
        if len(pairs) >= max_faces:
            break

    # IMPORTANT: no area-based fallback in multi-face mode. Guessing here is what
    # causes one person's replacement to jump onto the other person's face.
    return pairs[:max_faces]

def _crop_face(img_bgr, face, pad=0.32, size=140):
    x1, y1, x2, y2 = [int(v) for v in _xyxy(face)]
    w, h = x2 - x1, y2 - y1
    px, py = int(w * pad), int(h * pad)
    cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
    cx2, cy2 = min(img_bgr.shape[1], x2 + px), min(img_bgr.shape[0], y2 + py)
    crop = img_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None
    rgb = cv2.cvtColor(cv2.resize(crop, (size, size)), cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb, dtype=np.uint8)

def _annotate(img, faces):
    prev = img.copy()
    for i, f in enumerate(faces):
        x1, y1, x2, y2 = [int(v) for v in _xyxy(f)]
        cv2.rectangle(prev, (x1, y1), (x2, y2), (176, 88, 21), 3)
        cv2.putText(prev, f"#{i+1}", (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, .9, (176, 88, 21), 2)
    rgb = cv2.cvtColor(prev, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb, dtype=np.uint8)

def _detect_return(img_bgr, faces):
    faces = _sort_faces_left(faces)[:4]
    refs = [f.normed_embedding for f in faces] + [None]*(4-len(faces))
    crops = [_crop_face(img_bgr, f) for f in faces] + [None]*(4-len(faces))
    msg = f"Found {len(faces)} face(s) — each detected face is shown below; upload its replacement in the box beside it."
    return _annotate(img_bgr, faces), msg, refs, crops[0], crops[1], crops[2], crops[3]

def _grab_frame(video, pos_pct):
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    idx = int(max(0, min(total-1, round((pos_pct/100.0)*(total-1)))))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frm = cap.read(); cap.release()
    return (frm if ok else None), idx, total

def show_frame(video, pos_pct):
    if video is None: return None, "Upload a target video first"
    _load()
    frm, idx, total = _grab_frame(video, pos_pct)
    if frm is None: return None, "Could not read that frame"
    try:
        det_frm, sx, sy = _make_det_frame(frm, min(DET_MAX_W, 640))
        raw = _fa_get_all(det_frm)
        faces = _scale_faces(raw, sx, sy) if raw else []
    except Exception:
        faces = _fa_get_all(frm)
    return _annotate(frm, _sort_faces_left(faces)), \
           f"Frame {idx}/{total} · {len(faces)} face(s)"

def capture_face(video, pos_pct, slot_idx, refs_state):
    refs_state = list(refs_state) if refs_state else [None]*4
    while len(refs_state) < 4: refs_state.append(None)
    if video is None: return refs_state, None, "Upload a target video first"
    _load()
    frm, idx, total = _grab_frame(video, pos_pct)
    if frm is None: return refs_state, None, "Could not read that frame"
    try:
        det_frm, sx, sy = _make_det_frame(frm, min(DET_MAX_W, 640))
        raw = _fa_get_all(det_frm)
        faces = _scale_faces(raw, sx, sy) if raw else []
    except Exception:
        faces = _fa_get_all(frm)
    if not faces: return refs_state, None, f"No face found at frame {idx}"
    face = max(faces, key=_area)
    refs_state[slot_idx] = face.normed_embedding
    return refs_state, _crop_face(frm, face), f"✓ Captured face into slot #{slot_idx+1}"

def detect_image(target):
    if target is None: return None, "Upload a target image first", [], None, None, None, None
    _load()
    img = _to_bgr(target)
    faces = _fa_get_all(img)
    if not faces: return None, "No faces detected", [], None, None, None, None
    return _detect_return(img, faces)

def detect_video(video):
    if video is None:
        return None, "Upload a target video first", [], None, None, None, None
    _load()
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return None, "Could not open video", [], None, None, None, None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    probes = [0]
    if total > 5: probes.append(min(total - 1, max(1, int(fps * 1.0))))
    if total > 20: probes.append(min(total - 1, max(2, int(fps * 3.0))))
    seen = set()
    probes = [i for i in probes if not (i in seen or seen.add(i))]

    best, best_faces = None, []
    for fi in probes:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, frm = cap.read()
        if not ok or frm is None: continue
        try:
            det_frm, sx, sy = _make_det_frame(frm, min(DET_MAX_W, 640))
            raw = _fa_get_all(det_frm)
            fs = _scale_faces(raw, sx, sy) if raw else []
        except Exception:
            fs = _fa_get_all(frm)
        if len(fs) > len(best_faces):
            best_faces, best = fs, frm
        if best_faces: break
    cap.release()
    if not best_faces:
        return None, "No faces detected in the first frames", [], None, None, None, None
    return _detect_return(best, best_faces)

def swap_image(target, s1, s2, s3, s4, quality, refs):
    try:
        _load()
        if target is None: return None, "❌ Upload a target image"
        smap = _build_sources([s1,s2,s3,s4])
        if not smap: return None, "❌ Upload at least one replacement face"
        work = _to_bgr(target)
        orig = work if quality == "Fast" else work.copy()
        faces = _fa_get_all(work)
        if not faces: return None, "❌ No face detected"
        # Same reliability gate as the video path: a face whose 5 keypoints do
        # not describe a paintable pose is left as the original rather than
        # swapped, since a still image has no "hold the last good frame"
        # fallback to fall back to. See _kps_reliable() for why this check
        # exists - it is the case behind the "face pasted at the wrong angle
        # when looking away" report.
        faces = [f for f in faces if _kps_reliable(f)]
        if not faces: return None, "❌ No reliably-aligned face detected"
        pairs = _pairs_for_frame(faces, smap, refs or [], frame_bgr=work)
        for f, src in pairs:
            work, _ = _swap_one(work, orig, f, src, quality)
        if quality in ("Best", "Ultra"):
            work = _enhance(work, "Soft polish (fast)")
        out = f"/tmp/image_swap_{uuid.uuid4().hex[:8]}.jpg"
        cv2.imwrite(out, work, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return out, f"✓ Done — {len(faces)} face(s)"
    except Exception as e:
        return None, f"❌ {str(e)[:90]}"

# CPU-only speed tiers (base intervals). Prefer config.SKIP_N so UI docs and
# runtime stay aligned; _adaptive_swap_gap() still stretches/shrinks by motion.
# Best/Ultra stay at 1 so Stable/HQ never silently skip AI swap frames.
try:
    from config import SKIP_N as _CFG_SKIP_N
    SKIP_N = dict(_CFG_SKIP_N)
except Exception:
    SKIP_N = {"Fast": 6, "Balanced": 4, "Optimized": 5, "Best": 1, "Ultra": 1}

try:
    from config import REACQUIRE_GRACE_SEC as _CFG_REACQUIRE_GRACE_SEC
    REACQUIRE_GRACE_SEC = float(_CFG_REACQUIRE_GRACE_SEC)
except Exception:
    REACQUIRE_GRACE_SEC = 2.0

try:
    from config import BLIND_AFTER_SEC as _CFG_BLIND_AFTER_SEC
    BLIND_AFTER_SEC = float(_CFG_BLIND_AFTER_SEC)
except Exception:
    BLIND_AFTER_SEC = 0.75

try:
    from config import REJECT_BLIND_SEC as _CFG_REJECT_BLIND_SEC
    REJECT_BLIND_SEC = float(_CFG_REJECT_BLIND_SEC)
except Exception:
    REJECT_BLIND_SEC = 0.75

try:
    from config import PASTE_FADE_SEC as _CFG_PASTE_FADE_SEC
    PASTE_FADE_SEC = float(_CFG_PASTE_FADE_SEC)
except Exception:
    PASTE_FADE_SEC = 0.5

def _skip_n(quality): return SKIP_N.get(quality, 5)

class _FaceMotionKeys:
    """Swap the face on extra frames while it moves or changes fast.  SDOS-090.

    Best/Balanced/Fast run the swap network every 2nd/4th/6th frame (the preset's "swap gap") and the frames between reuse the last
    swapped face. While the head moves fast that face goes stale and then STEPS to the new one at each swap: the flicker on fast
    turns (measured through the real pipeline on a fast clip: the painted face changes 1.38x as much per frame as the footage's own at
    Balanced against 1.06x at Ultra, and the worst 5 % of frames 2.4x against 1.0x). _adaptive_swap_gap() only looks at how much the
    WHOLE frame changed (160x90, between key frames), which a head turning in a locked-off shot barely moves, and in single-face jobs
    it cannot shorten the interval at all (the swap can only run on a key frame, and key frames are on the same grid).

    Here every frame of a chunk is looked at, for each tracked face separately, using the geometry the renderer will use anyway:
      * travel: how far its centre is from where it was when the face was last swapped, in face widths;
      * change of look: the face's patch is compared with the previous frame's patch at that frame's own position, so plain
        translation cancels and what is left is turning, rolling, blur and light; summed since the last swap.
    When either passes its limit the face is swapped on this frame as well. A static or slowly moving face never triggers it, so a
    calm clip is rendered exactly as before. Extra swaps never exceed adaptive_key_max_frac of the frames. adaptive_key = 0 restores
    v11.2.89 bit for bit.
    """
    S = 48

    def __init__(self):
        self.reset()

    def reset(self):
        self.acc = 0.0
        self.ref_c = {}
        self.last_swap_g = None
        self.extra = 0
        self.seen = 0
        self.by_move = 0
        self.by_change = 0
        self.peak_change = 0.0

    @staticmethod
    def enabled():
        try:
            return float(_E._P.get("adaptive_key", 0.0) or 0.0) > 0.0
        except Exception:
            return False

    @staticmethod
    def _centre_w(b):
        return 0.5 * float(b[0] + b[2]), 0.5 * float(b[1] + b[3]), float(max(1.0, b[2] - b[0]))

    def mark_swap(self, recs, g):
        """The face was swapped on frame g: measure travel and change from here."""
        self.acc = 0.0
        self.last_swap_g = int(g)
        self.ref_c = {}
        try:
            for slot, r in recs.items():
                if r is not None and r.get("bbox") is not None:
                    cx, cy, _w = self._centre_w(r["bbox"])
                    self.ref_c[slot] = (cx, cy)
        except Exception:
            self.ref_c = {}

    @classmethod
    def _patch(cls, frame, box):
        """The face's patch, cut at SUB-PIXEL accuracy (a whole-pixel cut jitters by up to a pixel from frame to frame, which reads as change)."""
        h, w = frame.shape[:2]
        cx = 0.5 * float(box[0] + box[2]); cy = 0.5 * float(box[1] + box[3])
        side = int(round(1.3 * float(max(box[2] - box[0], box[3] - box[1]))))
        if side < 12 or cx < -side or cy < -side or cx > w + side or cy > h + side:
            return None
        half = side // 2 + 2
        x1, x2 = int(max(0, np.floor(cx) - half)), int(min(w, np.floor(cx) + half + 1))
        y1, y2 = int(max(0, np.floor(cy) - half)), int(min(h, np.floor(cy) + half + 1))
        if x2 - x1 < 12 or y2 - y1 < 12:
            return None
        g = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        p = cv2.getRectSubPix(g, (side, side), (cx - x1, cy - y1))
        p = cv2.resize(p, (cls.S, cls.S), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(p, (0, 0), 1.0).astype(np.float32)

    def check(self, f_prev, f_cur, recs_prev, recs_cur, g):
        """Called for EVERY consecutive frame pair, in order. "move" / "change" = swap this frame as well, None = no."""
        self.seen += 1
        if self.last_swap_g is None:
            return None
        try:
            change = 0.0
            move = 0.0
            for slot, rc in recs_cur.items():
                rp = recs_prev.get(slot)
                if rp is None or rc is None or rc.get("bbox") is None or rp.get("bbox") is None:
                    continue
                if not (rc.get("det", True) and rp.get("det", True)):
                    continue                      # held or predicted geometry: the face is not being measured
                a = self._patch(f_prev, rp["bbox"])
                b = self._patch(f_cur, rc["bbox"])
                if a is not None and b is not None:
                    change = max(change, float(np.abs(a - b).mean() / (a.std() + 4.0)))
                c0 = self.ref_c.get(slot)
                if c0 is not None:
                    cx, cy, w = self._centre_w(rc["bbox"])
                    move = max(move, float(np.hypot(cx - c0[0], cy - c0[1])) / w)
            self.acc += change
            self.peak_change = max(self.peak_change, change)
            by_move = move >= float(_E._P.get("adaptive_key_move", 0.30))
            by_change = self.acc >= float(_E._P.get("adaptive_key_change", 0.50))
            if not (by_move or by_change):
                return None
            if (int(g) - self.last_swap_g) < int(_E._P.get("adaptive_key_min_gap", 1)):
                return None
            if self.extra >= float(_E._P.get("adaptive_key_max_frac", 0.60)) * max(1, self.seen) + 8:
                return None
            return "move" if by_move else "change"
        except Exception as e:
            logging.debug("face-motion swap test skipped: %s", e)
            return None

    def commit(self, kind):
        """The caller really added a swap because of `kind` (it was not already due)."""
        self.extra += 1
        if kind == "move":
            self.by_move += 1
        else:
            self.by_change += 1


_FMK = _FaceMotionKeys()


def _faces_touch(recs):
    """v11.2.204 (SDOS-204): two faces of this frame touch or overlap - the boxes overlap at all, or their centres are under 1.25
    face sizes apart (the tracker's own contact test). In contact every frame is swapped, whatever the swap interval."""
    try:
        bs = [r.get("bbox") for r in (recs or {}).values() if r is not None and r.get("bbox") is not None]
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                if _bbox_iou(bs[i], bs[j]) >= 0.02 or _E._cdist_norm(bs[i], bs[j]) < 1.25:
                    return True
    except Exception:
        return True
    return False


def _touching_slots(recs):
    """v11.2.215 (SDOS-215): the slots of this frame whose face touches or overlaps another's - the same test as _faces_touch (boxes
    overlap at all, or centres under 1.25 face sizes apart), per face."""
    out = set()
    try:
        items = [(s, r.get("bbox")) for s, r in (recs or {}).items() if r is not None and r.get("bbox") is not None]
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if _bbox_iou(items[i][1], items[j][1]) >= 0.02 or _E._cdist_norm(items[i][1], items[j][1]) < 1.25:
                    out.add(items[i][0]); out.add(items[j][0])
    except Exception:
        pass
    return out


def _side_pose(recs, h_thr=None):
    """v11.2.204 (SDOS-204): a face of this frame is turned more than about 40 degrees. The nose's sideways offset from the eye
    midpoint, roll-corrected, in eye distances (the engine's own profile measure, calibrated on AFLW2000's true yaw: frontal
    0.00-0.25, 36-45 deg 0.34-0.51, 55-71 deg 0.76-1.48). 0.40 = about 40 deg. Switch: swap_engine._P["side_key_h"]."""
    try:
        thr = float(h_thr if h_thr is not None else _E._P.get("side_key_h", 0.40))
        for r in (recs or {}).values():
            k = None if r is None else r.get("kps")
            if k is None or np.size(k) < 6:
                continue
            k = np.asarray(k, np.float32).reshape(-1, 2)
            le, re, nose = k[0], k[1], k[2]
            ev = re - le; ed = float(np.linalg.norm(ev)) + 1e-6
            roll = float(np.arctan2(ev[1], ev[0])); c, sn = float(np.cos(-roll)), float(np.sin(-roll))
            rel = nose - (le + re) * 0.5
            if abs(float(rel[0] * c - rel[1] * sn)) / ed >= thr:
                return True
    except Exception:
        return False
    return False


def _adaptive_swap_gap(base_gap, motion_class, quality):
    base = max(1, int(base_gap))
    # base=1 still means every keyframe. Ultra/Best used to ignore a wider
    # base and force 1, which made CPU jobs run the ONNX swap on every
    # output frame. Placement is already recomputed every frame from the
    # cached crop, so honouring base>=2 is a speed win with no paste change.
    if base <= 1:
        return 1
    # Head turns read as MEDIUM/HIGH motion. Forcing gap >= base made the
    # swap too sparse and the original face flashed through on profile.
    #
    # STATIC and LOW no longer stretch the gap PAST the base. They used to
    # (x1.6 and x1.2), and that is the one place this trade goes wrong: the
    # motion estimate is a whole-frame grey difference at 160x90, so a talking
    # head in front of a locked-off camera reads STATIC while the mouth is
    # moving. Stretching a 5-frame cadence to 8 there is a third of a second of
    # stale mouth on exactly the shot where lip movement is most watched.
    # Shortening on motion is still free, so MEDIUM/HIGH keep their multipliers.
    # This also makes the "Swap every N" control mean what it says: N is a
    # ceiling the adaptive logic may tighten, never loosen.
    mult = {"STATIC": 1.0, "LOW": 1.0, "MEDIUM": 0.75, "HIGH": 0.50}.get(motion_class, 1.0)
    return max(1, min(10, int(round(base * mult))))

def _fit_box(box_wh, W, H):
    ow, oh = box_wh
    ar = W / max(H, 1)
    if ow / max(oh, 1) > ar: ow = int(oh * ar)
    else: oh = int(ow / max(ar, .001))
    return max(2, ow - ow % 2), max(2, oh - oh % 2)

def _run_job(jid, src_paths, vp, cfg):
    # Phoenix CPU-only production build.  Do not silently enter a ZeroGPU path
    # or spend time probing for CUDA; the deployment constraint is CPU-only.
    cfg = dict(cfg)
    cfg["use_gpu"] = False
    _device_pref[0] = "cpu"
    return _run_job_body(jid, src_paths, vp, cfg)


def _face_region_ok(img, bbox, min_std=6.0, reference=None):
    """Reject flat / corrupted / solid patches.

    ``reference`` is the pre-swap frame. Judging the result against an ABSOLUTE
    std floor punishes legitimately low-detail regions - a motion-blurred face
    during exactly the rapid movement this build is meant to handle, a soft
    shallow-depth-of-field shot, a face in deep shadow - and every rejection
    drops that face back to the original for one frame. Comparing against the
    source region instead only rejects output that is degenerate RELATIVE to
    what was there before, which is the actual failure this guards against.
    """
    try:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
        if x2 - x1 < 8 or y2 - y1 < 8: return False
        roi = img[y1:y2, x1:x2]
        std = float(np.std(roi))
        mean = float(np.mean(roi))
        if reference is not None and reference.shape[:2] == img.shape[:2]:
            ref_std = float(np.std(reference[y1:y2, x1:x2]))
            return std >= max(2.0, min(float(min_std), ref_std * 0.35))
        if std < min_std: return False
        # v11: the old "brown patch" heuristic that used to live here (reject any
        # ROI whose channel means looked warm and flat) was a downstream band-aid
        # for the colour-match contrast crush. It fired on legitimately warm or
        # dim faces, and each time it fired the frame reverted to the original
        # face -- converting a colour defect into a flicker defect. The colour
        # bug is now fixed at source, so this only guards genuinely degenerate
        # output (a solid or near-solid patch).
        if mean < 12 and std < 8: return False
        return True
    except Exception:
        return True


def _run_job_body(jid, src_paths, vp, cfg):
    """v11.2.223 (SDOS-223): the job, with its memory and disk watched (space_health.py): its input files are marked in use (the
    disk guard never deletes them) and its log ends with its peak memory and lowest free disk."""
    try:
        import space_health as _SH
        _ins = [vp] + list((src_paths or {}).values() if isinstance(src_paths, dict) else (src_paths or []))
        with _lock:
            if jid in jobs:
                jobs[jid]["_inputs"] = [str(x) for x in _ins if x]
        _SH.job_started(jid)
    except Exception as _e:
        logging.debug("space health (start) skipped: %s", _e)
    try:
        return _run_job_body_inner(jid, src_paths, vp, cfg)
    finally:
        try:
            import space_health as _SH
            _line = _SH.job_finished(jid)
            if _line:
                logging.info("job %s %s", jid, _line)
        except Exception as _e:
            logging.debug("space health (end) skipped: %s", _e)


def _make_readable(vp, tell=None):
    """v11.2.231 (SDOS-231): a video OpenCV's own decoder cannot read (AV1 above all: OpenCV's bundled build has only the hardware decoder for it) is converted
    once, in place, with the system ffmpeg, which decodes it in software. Such a job used to end at once with "Output video invalid or empty". A video whose
    first frame can be read is not touched. Returns True when it was converted; raises with a clear message when it cannot be read either way."""
    cap = cv2.VideoCapture(vp)
    try:
        ok, f = cap.read() if cap.isOpened() else (False, None)
    finally:
        cap.release()
    if ok and f is not None:
        return False
    if tell is not None:
        tell("Converting the video to a format this Space can read…")
    tmp = vp + ".conv.mp4"
    t0 = time.time()
    try:
        r = subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", vp, "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "14", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", tmp],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=3 * 3600)
        cap = cv2.VideoCapture(tmp)
        try:
            ok, f = cap.read() if cap.isOpened() else (False, None)
        finally:
            cap.release()
        if r.returncode != 0 or not ok or f is None:
            raise RuntimeError("This video could not be read (%s). Convert it to H.264 (MP4) and send it again."
                               % ((r.stderr or b"").decode("utf-8", "replace").strip().splitlines() or ["unknown format"])[-1][:160])
        os.replace(tmp, vp)
        logging.info("VIDEO: OpenCV could not read this video (AV1 or similar) - converted to H.264 with ffmpeg in %.0f s (SDOS-231)", time.time() - t0)
        return True
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass


def _run_job_body_inner(jid, src_paths, vp, cfg):
    def u(p, m):
        with _lock:
            if jid in jobs: jobs[jid].update(progress=p, message=m)
        _persist_job(jid)
    t0 = time.time()
    ex = None
    stop_io = threading.Event()
    result_q = None
    enc_proc = None
    try:
        use_gpu = False
        # Device locked for this job.  CPU-only is intentional for this build.
        u(3, "Loading AI models (CPU optimized)…")
        _model_t0 = time.perf_counter()
        MODELS.get(prefer_gpu=False)
        logging.info("CPU model load: %.1fs · ORT providers=%s · native_threads=%d",
                     time.perf_counter() - _model_t0,
                     getattr(MODELS.face_analysis, "models", None) and "CPUExecutionProvider",
                     _native_threads)
        # v11.2.233 (SDOS-233): the same swap network in a quicker form, once per start of the Space; the original stays if it does not prove itself here
        try:
            import fast_swap as _FS, space_health as _SHM
            if not hasattr(_sw, "_fast_swap"):
                u(4, "Preparing the fast swap network (once after a restart, under a minute)…")
            _FS.prepare(_sw, _ort_session_options, _SHM.memory)
        except Exception as _fe:
            logging.warning("fast swap network skipped: %s", _fe)
        u(6, "Reading replacement faces…")
        smap = {}
        for idx, p in sorted(src_paths.items()):
            im = cv2.imread(p) if p else None
            if im is None:
                logging.warning("replacement %s unreadable: %s", idx + 1, p)
                continue
            f = _cached_source_face(im)
            if f is None:
                logging.warning("replacement %s: no face in %s %s", idx + 1, p, getattr(im, "shape", None))
                continue
            smap[idx] = f
            logging.info("replacement %s OK · gender=%s · bbox=%s",
                         idx + 1, _E._det_gender(f), getattr(f, "bbox", None))
        if not smap:
            with _lock:
                if jid in jobs: jobs[jid].update(status='error', message="No valid replacement face", done_at=time.time())
            return

        # v11.2.254 (SDOS-254): one replacement photo sent in slot 2-4. The one-person path reads slot 1 in a dozen places (its Detect
        # picture, where the head was a moment ago...), so such a job ignored the picture and had to recognise the face afresh on every frame:
        # a side view was refused and the original showed. Inside the job a lone person is now always slot 1, with their own settings.
        if len(smap) == 1 and 0 not in smap:
            cfg, smap = _lone_slot_first(cfg, smap)

        # Photos define how many people to swap. The dropdown must NOT drop
        # slot 2 when two replacements were uploaded (that was "only one face
        # swapped" / male pasted on the woman — slot 0 only).
        parsed = _parse_face_mode(cfg.get("face_mode", "2 faces"))
        max_faces = max(len(smap), parsed if parsed >= 2 else len(smap))
        smap = _limit_smap(smap, max_faces)
        max_faces = max(1, len(smap))
        multi_face_safe = max_faces >= 2
        refs = cfg.get('refs') or []
        quality = cfg['quality']
        logging.info("Face mode dropdown=%s parsed=%s → slots=%d keys=%s",
                     cfg.get("face_mode"), parsed, max_faces, list(smap.keys()))
        u(8, f"Face mode: {max_faces} · sources={len(smap)}")

        def _cxl():
            with _lock: return jobs.get(jid, {}).get('cancel', False)

        fps = cfg['fps']
        # SKIP_N and the Optimized tier's cadence are tuned as a RAW FRAME
        # COUNT - e.g. "detect every 5 frames" - with no reference to how
        # much real time 5 frames actually spans. That is silently wrong the
        # moment the source isn't the fps the number was tuned against: at
        # 24fps, 5 frames is 208ms between detector calls; at 30fps it is
        # 167ms - 25% more real time for the same nominal "Optimized"
        # quality, and therefore 25% more opportunity for genuine motion to
        # invalidate the linear interpolation/carry/consistency-veto math in
        # between two real detections, none of which is itself fps-aware.
        # taper and max_bracket_frames were already converted to a real-time
        # budget for exactly this reason (v11.1.3) - this is the same fix
        # applied one level earlier, to how often the detector is asked to
        # look at all, not just how long a gap between two of its answers
        # may be trusted. Rescaled relative to 30fps, the fps this table's
        # numbers were tuned against (also this project's synthetic test
        # harness default - every existing regression test up to this point
        # ran at 30fps and so could not have caught this).  Only the
        # TABLE-DRIVEN cadence is rescaled; an explicit numeric override
        # (a user literally typing a frame count) means exactly that number
        # of frames and is left alone.
        _REF_FPS = 30.0
        def _fps_scaled(n):
            return max(1, int(round(int(n) * float(fps) / _REF_FPS)))

        if quality == "Optimized" and bool(int(_E._P.get("smart_keys", 1))):
            # v11.2.204 (SDOS-204): Optimized, one face, like two faces - the face is found on EVERY frame (as Ultra) and
            # swapped on every 2nd frame while frontal; every frame while turned past ~40 deg (smart keys, below), plus
            # MotionKeys on a fast move. (v11.2.203: found and swapped on every 5th frame.) Two-face jobs set their own
            # cadence below.
            skip_n = 1
            base_det_int = 1
        elif quality == "Optimized":
            # Self-managed CPU tier: ignore literal "1" dropdown defaults so
            # skip/det actually engage. det_int is in KEYFRAME space.
            skip_n = _fps_scaled(SKIP_N["Optimized"])
            base_det_int = 2
        else:
            skip_n = _fps_scaled(_skip_n(quality)) if cfg.get('swap_n') == 'Auto' else int(cfg.get('swap_n', 5))
            if cfg.get('det_n') not in (None, '', 'Auto'):
                try: base_det_int = max(1, int(cfg.get('det_n', 2)))
                except Exception: base_det_int = 2
            elif cfg.get('det_int'):
                try: base_det_int = max(1, int(cfg['det_int']))
                except Exception: base_det_int = 2
            else:
                # Auto: use DET_SKIP_INTERVAL as the default cadence (now 1).
                try:
                    base_det_int = max(1, int(getattr(__import__('config'), 'DET_SKIP_INTERVAL', 1) or 1))
                except Exception:
                    base_det_int = 1

        # Two cadences, deliberately separate:
        #
        #   skip_n / base_det_int  -> how often DETECTION and tracking run. This
        #       is the identity-critical one: association, the crossing lock and
        #       the per-slot embedding all depend on it. Multi-face still runs it
        #       every single frame, exactly as before.
        #
        #   swap_gap_base          -> how often the SWAP NETWORK runs. This one
        #       is not identity-critical any more. Since v11.1.0 every output
        #       frame is composited from the cached aligned crop using its own
        #       interpolated keypoints, mask, background and lighting, so a wider
        #       swap gap costs expression freshness and nothing else.
        #
        # These used to be the same number, which is why a two-face job ran the
        # ONNX forward pass twice on every frame. The original comment here said
        # multi-face "requires correctness over temporal shortcuts" because the
        # old fill path stamped a face ROI copied from a neighbouring frame and
        # could land it on the other person. That path no longer exists.
        swap_gap_base = skip_n
        if quality == "Optimized" and bool(int(_E._P.get("smart_keys", 1))) and not multi_face_safe:
            swap_gap_base = 2                                 # v11.2.204: one face, Optimized - every 2nd frame while frontal
            logging.info("OPTIMIZED, one face: found on every frame, swapped every 2nd frame while frontal, every frame turned past ~40 deg")
        if multi_face_safe:
            skip_n = 1
            base_det_int = 1
            swap_gap_base = int(SKIP_N.get(quality, 1) or 1)
            # v11.2.204 (SDOS-204): only Optimized changes here (Ultra, Best, Balanced, Fast exactly as v11.2.203).
            if quality == "Optimized":
                # v11.2.204: Optimized (the app's recommended preset) with two faces - every 2nd frame apart (was every
                # 5th), every frame while they touch or a face is turned past ~40 deg (smart keys, below).
                swap_gap_base = 2
                logging.info("OPTIMIZED, two faces: swap every 2nd frame while apart, every frame while they touch")

        # Quality split (1-face). Every output frame is still composited.
        # Ultra: swap 1, det 1 — professional talking-head (do NOT skip).
        # Best:  swap 2, det 1 — same tracking, ONNX every 2nd key.
        # Never let det be sparser than swap (swap on interpolated kps is worse
        # than reuse of a crop cut on a real detection).
        # Opt out of Best skip: PHOENIX_SWAP_EVERY_FRAME=1.
        _force_every = os.environ.get("PHOENIX_SWAP_EVERY_FRAME", "").strip().lower() in (
            "1", "true", "yes", "on",
        )
        if not multi_face_safe:
            if quality == "Ultra":
                skip_n = 1
                swap_gap_base = 1
                base_det_int = 1
            elif quality == "Best" and not _force_every:
                skip_n = 2
                swap_gap_base = 2
                base_det_int = 1

        _smart_job = quality == "Optimized" and bool(int(_E._P.get("smart_keys", 1)))     # v11.2.204 (SDOS-204)
        cpu_n = os.cpu_count() or 4
        # Detection/tracking run sequentially before workers; ORT+OpenCV+x264
        # already consume _native_threads. Default VIDEO_WORKERS=1 on HF CPU.
        # PHOENIX_VIDEO_WORKERS may raise to 2 for A/B — never above 2.
        try:
            from config import VIDEO_WORKERS as _CFG_VW
            _default_workers = max(1, min(2, int(_CFG_VW)))
        except Exception:
            _default_workers = 1
        _worker_override = os.environ.get("PHOENIX_VIDEO_WORKERS", "").strip()
        if _worker_override.isdigit():
            workers = max(1, min(2, int(_worker_override)))
        else:
            workers = _default_workers

        _reset_job_counters()
        stats = {
            "detector_calls": 0, "tracker_hits": 0, "gfpgan_calls": 0,
            # SDOS-075 attribution. Every past round of the "reverts to the
            # original" defect was tuned blind. These say WHICH mechanism let
            # a frame through unpainted, so the next round is measured.
            "revert_frames": 0,     # emitted with no face painted at all
            "blind_frames": 0,      # rendered inside a blind span (short taper)
            "vis_reject_calls": 0,  # detector calls where EVERY candidate was rejected
            "faint_frames": 0,      # painted, but at < 0.5 opacity (ghost-prone)
            "dark_faces": 0, "face_luma_n": 0, "face_luma_sum": 0.0,   # SDOS-090: how dark were the faces the detector found
            "occ_frames": 0,        # frames where the occluder gate removed anything
            "record_geom_errors": 0,  # frames whose geometry bookkeeping raised
            # Per-IDENTITY coverage. frames_painted is an OR over slots, so a
            # two-person job in which only one person is ever swapped still
            # reports close to 100% - which is exactly how a one-sided result
            # hid. slot_recorded = frames where the tracker believed this
            # person was present; slot_painted = frames where they were
            # actually composited.
            "slot_painted": {}, "slot_recorded": {},
            # One bitmask per OUTPUT frame: bit n set = person n was painted.
            # Rendered as a strip in the log so "where in the video" is visible.
            "tl": [],
            "swap_calls": 0, "swap_ok": 0, "swap_skips": 0, "det_empty": 0,
            "frames_painted": 0,
            "swap_error": None, "swap_error_logged": False,
            "frames_in": 0, "frames_out": 0,
            "det_times": [], "swap_times": [],
            "frames_filled": 0, "kps_rejected": 0,
            "encode_seconds": 0.0, "processing_seconds": 0.0,
        }

        _det_cache, _det_counter = [], [0]
        _no_face_streak = [0]
        # (output_frame, was_anything_paintable_found) for every detector call,
        # in order. The hold budget has to be a statement about the frame being
        # rendered, and neither _no_face_streak nor a single "lost at" marker
        # can be one: detection for a chunk completes before ANY of that chunk
        # is rendered, so both hold their END-OF-CHUNK value by the time the
        # render loop reads them. Measured both ways round - a clip whose
        # subject turned away and then came back read "visible" at render time
        # and got the full three-second grace window across the whole
        # turn-away (49 of 60 frames painted onto hair), while the reverse
        # ordering faded frames out five frames before anything was wrong with
        # them. Recording the verdict against the frame it was made at, and
        # looking it up per frame, is what makes the budget mean what it says.
        # True  = something paintable was found.
        # False = the detector returned a candidate and the content gate
        #         rejected it, i.e. POSITIVE evidence the face is not there.
        # None  = the detector returned nothing at all, i.e. NO evidence
        #         either way.
        #
        # The last two must not be conflated, and doing so is what broke the
        # ride-through: a motion-blur dropout and a subject who has turned
        # away both return nothing, and the only thing separating them is how
        # long it lasts - which is exactly what the grace window already
        # measures. Treating an empty return as proof of absence demoted the
        # hold budget on every brief blur, and t_modes' 18-frame dropout went
        # from riding through cleanly to a 91% frame-to-frame area step.
        # A rejected candidate is different: there the pixels were looked at
        # and did not match the face, so there is no reason to keep holding.
        _vis_marks = []
        _kps_veto_streak = [0]
        # Companion to _kps_veto_streak, in OUTPUT FRAMES rather than in
        # detector calls. The streak alone bounds how many consecutive
        # detector calls the motion veto may override - but a detector call is
        # not a unit of time. At an Optimized/Fast cadence of 16 frames per
        # call, five vetoed calls is eighty frames, over three seconds at
        # 24fps, of the paste sitting at a stale position while the subject is
        # somewhere else entirely. Every other hold budget in this pipeline is
        # denominated in frames for exactly this reason; this one was not.
        _kps_veto_frames = [0.0]
        # Recent detection centres, accepted or not. A face that is moving
        # from the first frame, or that walks in and never pauses, never
        # produces the "slow" detection this veto was willing to trust.
        # Three centres that keep travelling the same way are that face.
        _motion_centers = []
        _last_gray = [None]
        # Signature of the last frame of the previous chunk, so _shot_cuts can
        # see a cut that lands exactly on a chunk boundary.
        _cut_prev_sig = [None]
        # Global frame index of the most recent hard cut, for the whole job.
        # Any cached geometry or pixels from before it are void.
        _last_cut_g = [-10**9]
        # Every cut seen so far, ascending. Read-time barrier lookups need the
        # cut nearest BEFORE a given frame and the one nearest after it, not
        # simply the latest one seen - the detection pass runs a whole chunk
        # ahead of emission, so "the latest cut" is in the future for most
        # frames being rendered.
        _cut_list = []

        def _shot_lo(g):
            """First frame of the shot containing ``g`` (-inf if none)."""
            lo = -10**9
            for c in _cut_list:
                if c <= g:
                    lo = c
                else:
                    break
            return lo

        def _shot_hi(g):
            """First frame of the NEXT shot after ``g`` (+inf if none)."""
            for c in _cut_list:
                if c > g:
                    return c
            return 10**9
        _last_gray_full = [None]
        _flow_src = [None]
        _last_motion_class = ["MEDIUM"]
        _face_ema = []
        _last_swap_bboxes = []
        # Previous bbox for each replacement slot. Never infer slot identity from
        # detector ordering because detector order changes during crossings.
        _slot_prev_bboxes = {j: None for j in smap.keys()}
        # v11: one tracker owns every slot's identity, geometry, mask EMA and
        # colour EMA. Predictions ARE rendered now — carrying a swap through a
        # detector gap looks far better than blinking back to the original face.
        _src_gender = {}
        for idx, sf in smap.items():
            try:
                _src_gender[idx] = _E._det_gender(sf)
            except Exception:
                _src_gender[idx] = None
        # v11.2.212 (SDOS-212): the gender of each PERSON, as the user confirmed it in the app's Detect step (settings.person_gender),
        # is what a slot looks for - as in v11.2.141 - and the gender gate refuses a face that reads as the other one on a clean view.
        # Where the app gave none, the replacement photo's gender steers as in 11.2.211 (never a gate: a swap across genders is allowed).
        _pg = _parse_person_gender(cfg.get("person_gender"))
        _person_gender = {idx: _pg[idx] for idx in smap.keys() if idx < len(_pg) and _pg[idx] in (0, 1)}
        _slot_gender = {idx: _person_gender.get(idx, _src_gender.get(idx)) for idx in smap.keys()}
        _tracker = _E.MultiFaceTracker(sorted(smap.keys()), slot_gender=_slot_gender, person_gender=_person_gender)
        logging.info("people's genders from the app (0=F 1=M): %s · gender gate %s · replacement photos: %s",
                     _person_gender or "none", "on" if (_person_gender and bool(int(_E._P.get("id_gender_gate", 1)))) else "off",
                     _src_gender)
        _FRONT_MEM.clear(); _FRONT_NOW.clear()
        _HH.reset()                                        # v11.2.210
        _HF.reset()                                        # v11.2.254
        _AS.reset()                                        # v11.2.255
        _CLEAN_STATS.update(outline=0, jump=0)
        _E.KNOWN_STATS.update({"frames": 0, "filled": 0, "share": 0.0})
        _ONE_STATS.update(side_kept=0, refused=0, partner=0)
        del _ONE_OTHERS[:]
        _SH.reset()                                        # v11.2.231
        for _tk_ in _TURN_STATS:                           # v11.2.213
            _TURN_STATS[_tk_] = 0
        for _gk_ in _E.EYEGAP_STATS:                       # v11.2.259
            _E.EYEGAP_STATS[_gk_] = 0
        for _uk_ in getattr(_E, "UPRIGHT_STATS", {}):      # v11.2.215
            _E.UPRIGHT_STATS[_uk_] = 0
        _E.TURNWARP_STATS.update(warped=0, deg_sum=0.0, max=0.0, reduced=0, dropped=0, no_lips=0, contact=0)      # v11.2.229
        _E._TURN_SIGN.clear()
        _E._TURN_D.clear()
        _E._TURN_SC.clear()
        _TURN_GATE.clear()
        for _sk_ in _E.SIDE_STATS:
            _E.SIDE_STATS[_sk_] = 0
        _ARC_STATS.update(reused=0, frames=0, blocked=0)   # v11.2.203: per job
        _ARC_STATS["on"] = (quality == "Optimized")         # v11.2.204: the ArcFace skip only in Optimized (Ultra untouched)
        for _fk in _FRONT_STATS:
            _FRONT_STATS[_fk] = 0
        logging.info("Face mode: %s · sources=%d · source genders (0=F 1=M): %s",
                     max_faces if max_faces < 99 else "multi", len(smap), _src_gender)
        u(8, f"Face mode: {max_faces if max_faces < 99 else 'multi'} · sources={len(smap)} · gender={_src_gender}")
        # A person with no Detect-frame reference is identified only by
        # elimination: "whoever the tracker has not already assigned". That
        # works, but it is a much weaker basis than a reference and it is the
        # configuration behind most of the "second person not swapped" reports.
        # It was silent - the only trace was a list of True/False in a log line -
        # so say so, in the log now and in the finished-job message later.
        try:
            _missing_refs = [sl for sl in sorted(smap.keys())
                             if sl >= len(refs) or refs[sl] is None]
        except Exception:
            _missing_refs = []
        if _missing_refs and len(smap) >= 2:
            logging.warning(
                "no Detect-frame reference for person %s of %d - they will be "
                "identified by elimination only. Capture every person in the "
                "Detect frame for a firmer match.",
                ", ".join(str(m + 1) for m in _missing_refs), len(smap))
        # ---- continuous-composite state (persists across chunk boundaries) --
        # Chunk boundaries used to be visible: everything after a chunk's last
        # key frame had no following key frame to interpolate toward, so it fell
        # through every guard and emitted the untouched original frame - four
        # consecutive real-face frames roughly every five seconds, plus the
        # same at the head of each chunk. Geometry and aligned-swap history now
        # span chunks, and any frame that is not yet bracketed is deferred to
        # the next chunk instead of being emitted unswapped.
        _geom_hist = {j: [] for j in smap.keys()}      # slot -> [(g, record)]
        _no_preroll = {}                                # v11.2.208: slot -> first frame it may be painted on (fallback binds)
        _aligned_hist = {j: [] for j in smap.keys()}   # slot -> [(g, fake, corr)]
        # Output-stage opacity per slot, and the last record that actually
        # composited for it. These persist for the whole job (not per chunk)
        # so a suppression that starts just before a chunk boundary keeps
        # fading across it instead of snapping at the cut. See
        # PASTE_FADE_SEC in config.py for why the fade exists at all.
        _paint_alpha = {j: 0.0 for j in smap.keys()}   # slot -> slewed opacity
        _held_rec = {j: None for j in smap.keys()}     # slot -> last composited record
        _turn_contact_g = {}                           # v11.2.215: slot -> the last frame its face touched another face
        _pending_tail = []                             # [(g, frame)] not yet emittable
        _det_dt = [1.0]                                # frames since the last detection
        _last_det_frame = [-1]
        # Per identity slot: did the most recent detector probe actually see
        # this face? Tracked per slot, not per frame - in a two-person shot one
        # face can be plainly visible while the other is behind a shoulder, and
        # refreshing the hidden one's crop from a guessed position is exactly
        # what puts a shoulder into its colour statistics.
        _seen_ok = {j: True for j in smap.keys()}
        _legacy_mode = [False]   # inswapper build exposes no affine

        # v11.2.2: how far back a reacquire event is allowed to scrub. The
        # detection pass runs a whole CHUNK ahead of rendering (see
        # _record_geometry's own docstring) - wiping a slot's ENTIRE
        # timeline on reacquire, as v11.2.0 CinemaQA did, does not just drop
        # the few pre-exit entries close enough to the gap to bracket-
        # interpolate a ghost glide across it; it also erases every already-
        # recorded, already-valid entry for every EARLIER frame in the same
        # chunk that has not been rendered yet. Measured directly: a single
        # reacquire at output frame ~108 (recovering from an 18-frame
        # dropout) wiped frames 0-89's perfectly good records, and the
        # renderer - which reads this same list afterward - had nothing to
        # composite from until the timeline rebuilt past frame 114, showing
        # the original face for the first 115 frames of a 240-frame clip.
        #
        # What actually needs protecting is only the handful of entries
        # close enough to the gap to bracket across it - the same
        # max_bracket_frames the renderer itself uses (out_fps * 0.55,
        # taper+1 floor). taper is not available this early (computed per-
        # chunk, after this nested def already exists), but out_fps is
        # (assigned once, above, before any call to this function) and
        # dominates the real formula at every fps this project exposes
        # (taper caps at 12, so taper+1 <= 13 <= round(24*0.55) - the
        # lowest fps offered). A flat +5 frames covers that fixed-floor
        # case at low fps without depending on taper's exact value.
        # A first attempt used a flat 120-frame constant, reasoning
        # "generous but still much smaller than a whole clip" - measured
        # directly and found USELESS for exactly the case above: a wipe at
        # frame 108 with a 120-frame window keeps nothing back to frame 0
        # either (108 - 0 = 108 < 120), degenerating to the same full wipe.
        #
        # A function, not a value computed here: `out_fps` (referenced
        # below) is assigned later in this same enclosing function's own
        # execution, so a plain assignment at this point - before that line
        # has run - would raise UnboundLocalError. Deferring the read into
        # a nested function is safe because Python closures resolve names
        # at CALL time, by which point out_fps already holds its value
        # (every call site is well after that assignment).
        def _reacquire_scrub_window():
            return int(round(out_fps * 0.55)) + 5

        def _scrub_reacquire_timelines(g=None):
            """v11.2.0: wipe RECENT geom timeline entries for tracks that
            just reacquired (see _reacquire_scrub_window() above for why not
            the whole timeline).

            Must run even when pairs are empty (HairGate still paste-frozen),
            otherwise sticky `_reacquired` is cleared on the confirming update
            before any record runs and pre-exit anchors survive into emission.
            """
            try:
                tracks = getattr(_tracker, "tracks", None) or {}
            except Exception:
                tracks = {}
            for slot, tr in list(tracks.items()):
                if slot not in _geom_hist or tr is None:
                    continue
                if not getattr(tr, "_reacquired", False):
                    continue
                if g is None:
                    _geom_hist[slot] = []
                else:
                    _geom_hist[slot] = [
                        (gg, rr) for (gg, rr) in _geom_hist[slot]
                        if (g - gg) > _reacquire_scrub_window()
                    ]
                try:
                    tr._reacquired = False
                except Exception:
                    pass

        def _record_geometry(pairs, g):
            """Snapshot, per identity slot, the geometry key frame ``g`` will
            be rendered with. Bound to the frame here rather than read off the
            shared tracker at swap time - by then the detection pass has
            already advanced every track to the end of the chunk."""
            for f, src in (pairs or []):
                slot = getattr(f, "_slot", None)
                if slot is None or slot not in _geom_hist:
                    continue
                tr = getattr(f, "_track", None)
                # v11.2.0 CinemaQA wiped the WHOLE slot timeline here on
                # reacquire. v11.2.2: only scrub entries within
                # _reacquire_scrub_window() of this frame - see that
                # function's comment above _scrub_reacquire_timelines for
                # why a full wipe was destroying already-rendered-worthy
                # history from earlier in the same detection chunk, not
                # just the few entries that could actually bracket a ghost
                # glide across this gap.
                if (tr is not None
                        and getattr(tr, "_reacquired", False)
                        and not bool(getattr(f, "predicted", False))):
                    _geom_hist[slot] = [
                        (gg, rr) for (gg, rr) in _geom_hist[slot]
                        if (g - gg) > _reacquire_scrub_window()
                    ]
                    try:
                        tr._reacquired = False
                    except Exception:
                        pass
                if getattr(f, "_ref_fallback", False):
                    # v11.2.208: found by elimination after its Detect picture matched nothing - the person was on screen
                    # (and moving) before this frame, so the timeline must not hold this first position backwards over them
                    _no_preroll.setdefault(slot, int(g))
                rec = _geom_record(
                    f, tr,
                    _render_alpha(f, tr),
                    float(getattr(f, "_occlusion_guard", 0.0) or 0.0),
                    src,
                )
                if rec is not None:
                    # Predicted entries must not look "just seen": force det=False
                    # already set; additionally clamp alpha via _render_alpha.
                    _geom_hist[slot].append((int(g), rec))

        _startup_emb_buf = []
        _locked_emb = [None]
        _startup_confirm = [0]
        if refs and len(refs) > 0 and refs[0] is not None:
            _locked_emb[0] = refs[0]
            _startup_confirm[0] = 3
        # Couple: keep per-slot ref embeddings for Hungarian (already passed via refs)

        _make_readable(vp, tell=lambda m: u(7, m))                  # v11.2.231: AV1 and the like
        cap = cv2.VideoCapture(vp)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        W, H = int(cap.get(3)), int(cap.get(4))

        # Display rotation. A phone shot in portrait is almost always STORED
        # landscape with a 90/270 rotation flag in the container; players and
        # ffmpeg honour that flag, and OpenCV - depending on build and backend
        # - may not. When it does not, every frame reaches the detector on its
        # side, and RetinaFace has very little rotation tolerance: it finds
        # essentially nothing, the hi-res rescue probe then runs on every frame
        # too (which is why a failing job also runs ~10x slower than a working
        # one), no identity is ever confirmed, and the job finishes having
        # swapped nothing. The user gets their original video back, upright,
        # because the ROTATION was never the broken part - the detection was.
        #
        # This is the one failure mode that depends on WHICH video is uploaded
        # rather than on the code, so the same build genuinely can work on one
        # clip and do nothing on the next.
        _rot_meta = 0
        try:
            _rot_meta = int(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0) % 360
        except Exception:
            _rot_meta = 0
        # Escape hatch for containers whose OpenCV build cannot read the flag
        # at all (it returns 0 and there is nothing to compare against).
        try:
            _rot_env = os.environ.get("PHOENIX_FORCE_ROTATION", "").strip()
            if _rot_env:
                _rot_meta = int(_rot_env) % 360
        except Exception:
            pass
        # Only rotate if OpenCV did NOT already do it. For a 90/270 flag the
        # upright frame is taller than it is wide relative to the reported
        # dimensions, so comparing the first decoded frame against W/H says
        # which of the two happened - no guessing, and no double rotation on
        # builds that handle it for us.
        _rot_apply = 0
        if _rot_meta in (90, 180, 270):
            _ok0, _frm0 = cap.read()
            if _ok0 and _frm0 is not None:
                _dh, _dw = _frm0.shape[:2]
                _already = (_rot_meta in (90, 270) and _dw == H and _dh == W)
                if not _already:
                    _rot_apply = _rot_meta
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            except Exception:
                cap.release()
                cap = cv2.VideoCapture(vp)
        if _rot_apply in (90, 270):
            W, H = H, W
        if _rot_apply:
            logging.info("video carries a %d° rotation flag that the decoder did "
                         "not apply - rotating every frame before detection "
                         "(source %dx%d -> upright %dx%d)",
                         _rot_apply, H if _rot_apply in (90, 270) else W,
                         W if _rot_apply in (90, 270) else H, W, H)
        _ROT_CODE = {90: cv2.ROTATE_90_CLOCKWISE,
                     180: cv2.ROTATE_180,
                     270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(_rot_apply)

        def _upright(_f):
            """Apply the container's rotation flag when the decoder did not."""
            if _ROT_CODE is None or _f is None:
                return _f
            return cv2.rotate(_f, _ROT_CODE)
        ow, oh = _fit_box(RES.get(cfg['resolution'], (1280, 720)), W, H)
        # Requested FPS should match output when possible (audit NSDOS-006)
        requested_fps = float(fps) if fps else float(src_fps)
        effective_fps = min(max(1.0, requested_fps), float(src_fps) if src_fps > 0 else requested_fps)
        step = max(1, int(round(float(src_fps) / max(effective_fps, 1.0))))
        out_fps = float(effective_fps)

        trim_start = float(cfg.get('trim_start', 0) or 0)
        trim_end = float(cfg.get('trim_end', 100) or 100)
        trim_start = min(100.0, max(0.0, trim_start))
        trim_end = min(100.0, max(0.0, trim_end))
        if trim_end <= trim_start:
            raise ValueError(f"Invalid trim range: start={trim_start:.1f}% end={trim_end:.1f}%")
        start_frame = int((trim_start / 100.0) * (total_src_frames - 1))
        end_frame = int((trim_end / 100.0) * (total_src_frames - 1))
        usable = max(1, end_frame - start_frame + 1)
        available_output_frames = max(1, (usable + step - 1) // step)
        lim = min(int(max(1.0, float(out_fps) * float(cfg['max_seconds']))), available_output_frames)
        if start_frame > 0: cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        src_fi = start_frame

        chunk_n = max(120, min(600, int(400_000_000 / max(ow * oh * 3, 1))))
        interp = cv2.INTER_AREA if ow < W else cv2.INTER_LINEAR

        # v11.2.236 (SDOS-236): look at frames spread over the whole video first and learn what each person looks like in it (identity_gallery.py)
        _tracker.gallery = {}
        if len(smap) >= 2 and int(_E._P.get("gallery", 1) or 0):
            try:
                import identity_gallery as _IG
                u(9, "Looking over the whole video for each person…")
                _t_g = time.time()
                _n_g = int(min(48, max(16, (end_frame - start_frame) // 30)))
                _cap_g = cv2.VideoCapture(vp)
                _keep_c = dict(_DET_COUNTERS)
                _frames_g, _seen_q = [], {}
                for _k in range(_n_g):
                    _cap_g.set(cv2.CAP_PROP_POS_FRAMES, start_frame + int((_k + 0.5) * (end_frame - start_frame + 1) / _n_g))
                    _ok_g, _im = _cap_g.read()
                    if not _ok_g or _im is None:
                        continue
                    _im = cv2.resize(_upright(_im), (ow, oh), interpolation=interp)
                    _rec = []
                    for _f in (_fa_get_all(_im, seed=_seen_q) or []):          # v11.2.255: lying people, too
                        _yo = _E._yaw_offset(getattr(_f, "kps", None))
                        _rec.append(dict(emb=getattr(_f, "normed_embedding", None), det=float(getattr(_f, "det_score", 0.0) or 0.0),
                                         box=np.asarray(_f.bbox, np.float32).reshape(-1)[:4],
                                         p_male=(_E._gender_p_male(_f) if (_yo is not None and _yo < 0.34) else None)))
                    _frames_g.append(_rec)
                _cap_g.release()
                for _q, _nq in _seen_q.items():
                    if _nq > 0:
                        _AS.seed(_q, 0)
                logging.info("ANGLES: faces found on %d frames spread over the video only or better on a turned picture: lying to one side %d, to the other %d, "
                             "upside down %d (SDOS-255)", len(_frames_g), _seen_q.get(3, 0), _seen_q.get(1, 0), _seen_q.get(2, 0))
                _DET_COUNTERS.clear(); _DET_COUNTERS.update(_keep_c)
                _refs_g = {s_: (refs[s_] if (refs and s_ < len(refs)) else None) for s_ in sorted(smap.keys())}
                _gal, _aside, _best, _paired = _IG.build(_frames_g, _refs_g, {s_: _person_gender.get(s_) for s_ in _refs_g})
                _IG.log_result(_gal, _aside, _best, _refs_g, len(_frames_g), paired=_paired)
                _tracker.gallery = _gal
                if _aside:
                    refs = [None if i_ in _aside else r_ for i_, r_ in enumerate(refs)]
                    if 0 in _aside:
                        _locked_emb[0], _startup_confirm[0] = None, 0
                logging.info("IDENTITY-GALLERY: %.1fs", time.time() - _t_g)
            except Exception as _ge:
                logging.warning("identity gallery skipped: %s: %s", type(_ge).__name__, _ge)

        # Stream processed frames directly into the final encoder. The old path
        # encoded MP4V with OpenCV, wrote it to disk, then FFmpeg decoded and
        # re-encoded the same frames as H.264. Eliminating that intermediate
        # encode/decode pass is one of the largest CPU-side optimizations.
        final = f"/tmp/result_{jid}.mp4"
        # Encoder probe is process-global — avoid spawning ffmpeg every job.
        global _FFMPEG_ENCODER
        if _FFMPEG_ENCODER is None:
            _enc = "libx264"
            try:
                _enc_probe = subprocess.run(
                    ["ffmpeg", "-hide_banner", "-encoders"],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    timeout=8, check=False,
                ).stdout or ""
                if "h264_nvenc" in _enc_probe and os.path.exists("/dev/nvidia0"):
                    _enc = "h264_nvenc"
            except Exception:
                pass
            _FFMPEG_ENCODER = _enc
        _video_encoder = _FFMPEG_ENCODER
        if _video_encoder == "libx264":
            # FastSafe: Ultra/Best keep the same CRF (same quantiser). Only the
            # x264 preset moves medium→faster. Visual difference is in bitrate
            # efficiency, not paste quality. Encoder threads stay at 2 so they
            # do not starve ORT on the same CPU.
            _encoder_args = ["-c:v", "libx264", "-crf",
                             {"Fast":"28","Balanced":"24","Optimized":"23",
                              "Best":"20","Ultra":"18"}.get(quality, "20"),
                             # "Optimized" sat at CRF 23 with the ULTRAFAST
                             # preset - a lower quantiser than Balanced paired
                             # with a worse preset than Balanced, so it spent
                             # more bits for less quality than the tier below
                             # it. veryfast makes the ladder monotonic.
                             "-preset", {"Fast":"ultrafast","Balanced":"veryfast",
                                          "Optimized":"veryfast","Best":"faster",
                                          "Ultra":"faster"}.get(quality, "faster"),
                             "-threads", str(max(1, min(2, int(_native_threads))))]
        else:
            _cq = {"Fast":"30","Balanced":"25","Optimized":"23",
                   "Best":"21","Ultra":"19"}.get(quality, "21")
            _encoder_args = ["-c:v", "h264_nvenc", "-cq", _cq, "-preset", "p4"]

        _src_fps = float(src_fps) if src_fps else 30.0
        trim_start_sec = (trim_start / 100.0) * (total_src_frames / max(_src_fps, 0.001))
        trim_duration_sec = ((trim_end - trim_start) / 100.0) * (total_src_frames / max(_src_fps, 0.001))
        trim_duration_sec = max(0.1, float(trim_duration_sec))
        # --- Rec.709 colour, converted AND tagged (SDOS-071 F4) -----------
        # The pipe carries full-range BGR. ffmpeg's default rawvideo->yuv420p
        # conversion uses the BT.601 matrix and writes NO colour tags, while
        # every player treats untagged HD as BT.709 - so the whole film was
        # decoded with the wrong matrix. Measured at 1080p on saturated
        # patches: up to 41 levels of channel error, a visible cast across the
        # entire output, independent of anything the face pipeline does.
        #
        # Tagging alone is NOT the fix and makes it worse (measured: error
        # rises from 5 to 41) because the pixels are still converted with 601
        # and would then be labelled 709. The scale filter is what changes the
        # conversion; the tags are what stop a player guessing. Both, or
        # neither. With both, the round-trip error drops to 4 - the codec
        # noise floor.
        _colour_args = [
            "-vf", "scale=out_color_matrix=bt709:out_range=tv",
            "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-color_range", "tv",
        ]
        # 192k AAC is transparent for dialogue but audible on music beds at the
        # top tiers, and those are the tiers someone picks when the result is
        # meant to be graded or projected.
        _abr = {"Best": "256k", "Ultra": "320k"}.get(quality, "192k")
        enc_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{ow}x{oh}",
            "-r", f"{out_fps:.6f}", "-i", "pipe:0",
            "-ss", f"{trim_start_sec:.3f}", "-t", f"{trim_duration_sec:.3f}", "-i", vp,
            "-map", "0:v:0", "-map", "1:a:0?",
            *_encoder_args, *_colour_args, "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", _abr,
            "-shortest", final,
        ]
        _enc_log_path = f"/tmp/ffmpeg_{jid}.log"
        _enc_log = None
        try:
            _enc_log = open(_enc_log_path, "wb")
            enc_proc = subprocess.Popen(
                enc_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=_enc_log
            )
        except Exception as e:
            try:
                if _enc_log is not None:
                    _enc_log.close()
            except Exception:
                pass
            try: cap.release()
            except Exception: pass
            raise RuntimeError(f"Could not start FFmpeg encoder: {e}")
        wr = None

        fi = produced = keys_done = 0
        _adaptive_last_swap_g = [-10**9]
        _adaptive_last_det_frame = [-10**9]
        # Release-audited progress model:
        #   0-12  startup / model loading
        #  12-30  face analysis
        #  30-84  actual frame processing
        #  84-99  ffmpeg encoding
        # 100     completed output
        #
        # ETA is derived only from completed measurable work. A slow first frame
        # therefore does not make ETA grow indefinitely, and the estimate is
        # exponentially smoothed to avoid large jumps between updates.
        eof = False
        progress_last_emit = [0.0]
        eta_ema_rate = [None]
        eta_last_done = [0.0]
        eta_last_ts = [t0]
        last_progress = [12]

        def _format_eta(seconds):
            if seconds is None or seconds < 0:
                return "ETA calculating…"
            sec = int(max(0, seconds))
            m, s = divmod(sec, 60)
            if m >= 60:
                h, m = divmod(m, 60)
                return f"ETA {h}h {m}m"
            if m:
                return f"ETA {m}m {s}s"
            return f"ETA {s}s"

        def _set_phase_progress(base, span, msg, completed=None, total=None, phase="processing"):
            now = time.time()
            eta_seconds = None
            p = int(base)
            if completed is not None and total:
                total_i = max(1, int(total))
                completed_i = max(0, min(total_i, int(completed)))
                frac = completed_i / total_i
                p = int(base + frac * span)
                # Only advance the ETA clock when measurable work completed.
                # Waiting on a long-running inference therefore cannot make ETA
                # increase merely because wall-clock time passed.
                prev_done, prev_ts = eta_last_done[0], eta_last_ts[0]
                dt = now - prev_ts
                dd = completed_i - prev_done
                if dd > 0 and dt >= 0.25:
                    inst_rate = dd / dt
                    if eta_ema_rate[0] is None:
                        eta_ema_rate[0] = inst_rate
                    else:
                        eta_ema_rate[0] = 0.20 * inst_rate + 0.80 * eta_ema_rate[0]
                    eta_last_done[0], eta_last_ts[0] = completed_i, now
                rate = eta_ema_rate[0]
                if rate and rate > 0.01 and completed_i < total_i:
                    eta_seconds = (total_i - completed_i) / rate
                    msg = f"{completed_i}/{total_i} frames · {_format_eta(eta_seconds)}"
                else:
                    msg = f"{completed_i}/{total_i} frames · ETA calculating…"
            # Never allow a displayed percentage to regress.
            p = max(last_progress[0], min(99, p))
            if p > last_progress[0]:
                last_progress[0] = p
            if now - progress_last_emit[0] >= 0.20 or p >= 99:
                progress_last_emit[0] = now
                with _lock:
                    if jid in jobs:
                        jobs[jid]["eta_seconds"] = eta_seconds
                        _persist_job(jid)
                u(p, msg)

        u(12, f"Processing {ow}×{oh} · det={skip_n} · swap≈{swap_gap_base} · det≤{DET_MAX_W}px · Phoenix CPU Speed V3 · adaptive AI cadence · CPU-only · profiled ETA…")

        _patch_tracks = []
        try:
            import patch_manual as _PM
            _ps = _PM.specs_from(cfg.get("patches"))
            if _ps:
                _patch_tracks = _PM.prepare(vp, _ps, start_frame, end_frame, step, lim, ow, oh, _upright, interp, src_fps, out_fps, u, _cxl)
        except Exception:
            logging.exception("manual patch planning failed - the job continues without it")
            _patch_tracks = []

        # v11.2.205 (SDOS-205): the skin tone of the chosen people, on every finished frame
        _skin = None
        try:
            import skin_tone as _STN
            _amts = _STN.parse_amounts(cfg.get("skin_tone"))
            if _amts:
                _skin = _STN.SkinTone(_amts)
                logging.info("SKIN-TONE: %s", ", ".join(
                    "person #%d %s %d%%" % (s_ + 1, "brighter" if a_ > 0 else "darker", round(abs(a_) * 100))
                    for s_, a_ in sorted(_amts.items())))
        except Exception:
            logging.exception("skin tone setup failed - the job continues without it")
            _skin = None

        # v11.2.253: the decoded-frame queue really does fill. Measured on a 600-frame job it
        # sat at 240 of its 240 limit, which is 663 MB of held frames at 720p, 1.5 GB at 1080p
        # and 6 GB at 4K - memory that buys nothing, because the swap is about a hundred times
        # slower than the decode and only needs a few frames of runway. Bound it by MEMORY.
        # The PROCESSED-frame queue is deliberately left as it was: on the same job it never
        # held more than 2 of its 240, so a budget there would save nothing and could only
        # throttle the writer. (From an outside proposal, SDOS-254, which budgeted both.)
        _frame_bytes = max(1, int(ow) * int(oh) * 3)
        _q_cap = max(2, min(int(chunk_n) * 2, 240))

        def _frame_queue_mb():
            try:
                return max(8, min(256, int(os.environ.get("PHOENIX_FRAME_QUEUE_MB", "48"))))
            except (TypeError, ValueError):
                logging.warning("PHOENIX_FRAME_QUEUE_MB is not a number; using 48 MiB")
                return 48

        _frame_budget = _frame_queue_mb() * (1 << 20)
        FRAME_Q_MAX = max(2, min(_q_cap, _frame_budget // _frame_bytes))
        RESULT_Q_MAX = max(48, min(chunk_n * 2, 240))
        logging.info("IO-QUEUE: decoded frames capped at %d (%.0f MiB of the %d MiB allowed, %dx%d); "
                     "processed frames %d, as before",
                     FRAME_Q_MAX, FRAME_Q_MAX * _frame_bytes / (1 << 20), _frame_budget >> 20,
                     ow, oh, RESULT_Q_MAX)
        frame_q = queue.Queue(maxsize=FRAME_Q_MAX)
        result_q = queue.Queue(maxsize=RESULT_Q_MAX)
        stop_io = threading.Event()

        def _reader_thread():
            local_fi = 0
            local_src = start_frame
            local_produced = 0
            # Single resize to output size. An INPUT_MAX_W pre-downscale before
            # ow×oh caused crush→upscale (e.g. 1080p→720w→1280w) on CPU.
            try:
                while local_produced < lim and not stop_io.is_set():
                    if _cxl() or local_src > end_frame: break
                    # Skip frames at the decoder level when possible. read()
                    # fully decodes a frame that may immediately be discarded;
                    # grab() advances the decoder without materialising pixels.
                    if local_fi % step != 0:
                        if not cap.grab():
                            break
                        local_fi += 1
                        local_src += 1
                        continue

                    ok, frm = cap.read()
                    if not ok or frm is None: break
                    # Upright BEFORE anything measures or detects on it, so
                    # every downstream size, box and landmark is in the same
                    # frame of reference as the output.
                    frm = _upright(frm)
                    if frm.shape[1] == ow and frm.shape[0] == oh:
                        resized = frm
                    else:
                        resized = cv2.resize(frm, (ow, oh), interpolation=interp)
                    if _patch_tracks:
                        for _ptr in _patch_tracks:
                            try:
                                resized = _ptr.apply(resized, local_produced)
                            except Exception as _pe:
                                logging.warning("patch removal frame %d: %s", local_produced, _pe)
                    while not stop_io.is_set():
                        try:
                            frame_q.put((local_produced, resized), timeout=0.4)
                            break
                        except queue.Full:
                            if _cxl(): break
                    local_produced += 1
                    local_fi += 1
                    local_src += 1
            except Exception as e:
                logging.warning(f"reader thread: {e}")
            finally:
                try: frame_q.put(None, timeout=2)
                except Exception: pass

        def _writer_thread():
            try:
                while True:
                    item = result_q.get()
                    if item is None:
                        result_q.task_done()
                        break
                    try:
                        if enc_proc.stdin is None:
                            raise RuntimeError("FFmpeg encoder stdin is unavailable")
                        # Prefer buffer view over bytes() alloc every frame.
                        if not item.flags['C_CONTIGUOUS']:
                            item = np.ascontiguousarray(item)
                        enc_proc.stdin.write(item.data)
                    except Exception as e:
                        logging.error(f"writer fatal: {e}")
                        result_q.task_done()
                        break
                    else: result_q.task_done()
            except Exception as e:
                logging.warning(f"writer thread: {e}")

        reader_t = threading.Thread(target=_reader_thread, name=f"reader-{jid}", daemon=True)
        writer_t = threading.Thread(target=_writer_thread, name=f"writer-{jid}", daemon=True)
        reader_t.start()
        writer_t.start()

        ex = ThreadPoolExecutor(max_workers=workers)

        # `or _pending_tail`: frames deferred from the previous chunk were
        # already counted in `produced`, so once `produced` reaches `lim` the
        # loop would otherwise exit with them still unemitted - silently
        # truncating the output by up to skip_n-1 frames.
        while (produced < lim or _pending_tail) and not eof:
            cframes = [f for _g, f in _pending_tail]
            gidx = [_g for _g, _f in _pending_tail]
            _pending_tail = []
            while len(cframes) < chunk_n and produced < lim:
                if _cxl(): raise _CancelledJob()
                try: item = frame_q.get(timeout=8.0)
                except queue.Empty:
                    if not reader_t.is_alive(): eof = True; break
                    continue
                if item is None: eof = True; break
                idx, frm = item
                cframes.append(frm)
                gidx.append(idx)
                produced += 1
            if not cframes: break

            n = len(cframes)
            stats["frames_in"] += n
            keyf = [(gidx[k] % skip_n == 0) for k in range(n)]
            # v11.2.204 (SDOS-204), Optimized, one face: while the face was last seen turned past ~40 deg, this chunk is
            # detected and swapped on every frame (a swap on interpolated points between sparse detections is the weaker
            # choice; this keeps every swap on a real detection).
            if _smart_job and not multi_face_safe and skip_n > 1:
                try:
                    _t0 = _tracker.tracks.get(0) if hasattr(_tracker, "tracks") else None
                    _k0 = getattr(_t0, "last_hit_kps", None) if _t0 is not None else None
                    if _k0 is None and _t0 is not None:
                        _k0 = getattr(_t0, "kps", None)
                    if _k0 is not None and _side_pose({0: {"kps": _k0}}):
                        keyf = [True] * n
                        stats["side_chunks"] = int(stats.get("side_chunks", 0)) + 1
                except Exception:
                    pass
            results = {}

            # Hard cuts in this chunk. `_cut_prev_sig` carries the previous
            # chunk's last frame so a cut on the boundary is not a blind spot.
            try:
                _cut_flags, _cut_prev_sig[0] = _shot_cuts(cframes, _cut_prev_sig[0])
            except Exception as e:
                logging.debug("cut detection skipped: %s", e)
                _cut_flags = [False] * n
            _cut_gs = {int(gidx[k]) for k in range(n) if _cut_flags[k]}
            if _CUT_STATS["disabled"]:
                _cut_gs = set()
            _CUT_STATS["frames"] += n
            if _cut_gs:
                _CUT_STATS["cuts"] += len(_cut_gs)
                for _cg in sorted(_cut_gs):
                    if _cg not in _cut_list:
                        _cut_list.append(int(_cg))
                _cut_list.sort()
                if (_CUT_STATS["frames"] >= _CUT_DENSITY_MIN_FRAMES
                        and _CUT_STATS["cuts"] >
                        _CUT_MAX_DENSITY * _CUT_STATS["frames"]):
                    _CUT_STATS["disabled"] = True
                    logging.warning(
                        "shot-cut detector claimed %d cuts in %d frames "
                        "(1 per %.1f) - implausible for a real edit, so the "
                        "cut barrier is being DISABLED for the rest of this "
                        "job. Raise PHOENIX_CUT_MAD / lower PHOENIX_CUT_CORR "
                        "if this recurs.",
                        _CUT_STATS["cuts"], _CUT_STATS["frames"],
                        _CUT_STATS["frames"] / max(1, _CUT_STATS["cuts"]))
                    _cut_list.clear()
                    _cut_gs = set()
                # A cut MUST be a detector key frame. Detection otherwise runs
                # on the skip_n grid and the first frames of the new shot would
                # be painted from the old shot's geometry before anything
                # looked at them.
                for k in range(n):
                    if _cut_flags[k]:
                        keyf[k] = True
                logging.info("shot cuts in this chunk at frames %s",
                             sorted(_cut_gs))

            key_indices = [k for k in range(n) if keyf[k]]
            key_motion_map = {}
            # Whether the detector can currently SEE this face. Only then may
            # the cached aligned crop be refreshed: during a genuine occlusion
            # the tracker still supplies plausible geometry, but a crop cut
            # there is a crop of whatever is covering the face, and the colour
            # match then locks onto that. Re-projecting the last crop taken
            # while the face was visible is the right thing to keep doing.
            key_swap_ok = {}
            # No separate per-chunk "last position" state here on purpose.
            # _tracker (a single MultiFaceTracker created once for the whole
            # job, not per chunk) already IS the one place this identity's
            # last-seen geometry lives - _tracker.tracks[0].obs_bbox is the
            # last RAW real detection, correctly available or correctly
            # absent across a chunk boundary with no extra bookkeeping. A
            # second, separately-maintained "previous bbox" here was a stale
            # copy of the same fact, on its own reseeding schedule, and had
            # to be independently re-invalidated at both a chunk boundary
            # and a detector gap (see the removed history below). One source
            # of truth instead of two that can silently disagree.

            def _tick():
                # Each completed key frame represents skip_n output frames of
                # measurable AI work. This gives useful movement while workers
                # complete out of order without pretending an in-flight frame is
                # finished.
                completed_est = min(lim, max(0, keys_done * skip_n - _FMK.extra * (skip_n - 1)))
                _set_phase_progress(30, 54, "Processing video…", completed_est, lim, phase="processing")

            # v11.0.1 FIX: honour user/preset det_n exactly. The old
            # `det_n_val = max(det_n_val, DET_SKIP_INTERVAL)` floor forced
            # re-detect every ≥3 keyframes even when Stable set det_n=1 —
            # a primary cause of flicker / original-face fallback.
            # DET_SKIP_INTERVAL remains a documented Auto default in config.py;
            # it must never raise an explicit cadence.
            det_n_val = max(1, int(base_det_int) if base_det_int else 1)
            initial_force_until = max(3, int(round(out_fps * 1.5)))
            last_pairs_ref = [None]
            last_bboxes_ref = [list(_last_swap_bboxes) if _last_swap_bboxes else []]
            last_det_g = _adaptive_last_det_frame
            last_swap_g = _adaptive_last_swap_g

            for key_ord, k in enumerate(key_indices):
                if _cxl(): raise _CancelledJob()
                frm = cframes[k]
                g = gidx[k]

                # ---- the cut barrier -------------------------------------
                # Everything cached describes the previous shot. Drop it HERE,
                # before this frame is detected on, so the new shot is read
                # with no inherited geometry and nothing to interpolate back
                # toward. Identity survives (see TrackState.reset_for_cut).
                if int(g) in _cut_gs:
                    _last_cut_g[0] = int(g)
                    try:
                        _tracker.mark_cut()
                    except Exception as e:
                        logging.debug("tracker cut reset failed: %s", e)
                    # NOTE: _geom_hist and _aligned_hist are deliberately NOT
                    # cleared here. The detection pass runs ahead of emission
                    # over the whole chunk, so destroying pre-cut history at
                    # this point would strip the geometry and the crops that
                    # the frames BEFORE this cut still have to be rendered
                    # with - they would emit the original face. The barrier is
                    # applied where the history is READ instead, by _shot_lo /
                    # _shot_hi, which is correct for every frame regardless of
                    # which side of the cut it sits on.
                    # Optical flow across a cut is meaningless.
                    _flow_src[0] = None
                    _last_gray[0] = None
                    _no_face_streak[0] = 0

                prev_flow = _flow_src[0]
                _flow_src[0] = frm
                # v11.1.9: keep TrackState._frame_wh current so predict() can
                # freeze when the face leaves the shot (even on miss/carry).
                try:
                    _fw = (int(frm.shape[1]), int(frm.shape[0]))
                    for _tr in _tracker.tracks.values():
                        if _tr is not None:
                            _tr._frame_wh = _fw
                except Exception:
                    pass
                gray_s = cv2.resize(cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY), (160, 90))
                motion = float(np.mean(cv2.absdiff(gray_s, _last_gray[0]))) if _last_gray[0] is not None else 999.0
                _last_gray[0] = gray_s
                mclass = _motion_class(motion)
                key_motion_map[k] = mclass

                force_initial = (g < initial_force_until)
                # Schedule detection in KEY-FRAME space (not output-frame index).
                # Static scenes may hold longer; motion keeps det_mult=1.
                #
                # Tightening this on MEDIUM/HIGH motion (0.75/0.50, mirroring
                # _adaptive_swap_gap) was tried and measured: it did NOT help.
                # On a rapid-motion clip the share of frames falling into
                # _geom_for_frame's frozen "span exceeded max_bracket" branch
                # stayed at 61% and placement error did not improve, because
                # the anchors are not sparse from being scheduled too rarely -
                # they are sparse because the detections that DO happen are
                # being rejected downstream while the subject is moving (see
                # the veto note in _pairs_for_frame). Reverted rather than left
                # in: it costs real detector calls on a CPU-bound Space and
                # bought nothing measurable. Noted here so a later round does
                # not re-attempt it and re-measure the same null result.
                det_mult = {"STATIC": 2, "LOW": 1, "MEDIUM": 1, "HIGH": 1}.get(mclass, 1)
                # Scheduled in OUTPUT-FRAME space. It used to compare `key_ord`,
                # which is an index within the current chunk and restarts at 0
                # at every chunk boundary, so the cadence silently reset there.
                det_due = (g - last_det_g[0]) >= det_n_val * det_mult * max(1, skip_n)
                need_det = force_initial or det_due or (last_pairs_ref[0] is None)

                if need_det:
                    _set_phase_progress(12, 18, "Analysing faces…", min(lim, max(0, g)), lim, phase="detection")
                    t_det0 = time.perf_counter()
                    # Main detector pass. Multi-face scenes get a little more
                    # source resolution because profile/small faces are the hard case.
                    primary_det_w = 840 if multi_face_safe else (560 if quality == "Optimized" else DET_MAX_W)
                    det_frm, sx, sy = _make_det_frame(frm, min(frm.shape[1], primary_det_w))
                    _want_n = 2 if multi_face_safe else 1
                    if _AngleSearch.enabled():                       # v11.2.255 (SDOS-255): the picture turned, too
                        _known = [(getattr(t_, "last_hit_bbox", None), getattr(t_, "last_hit_kps", None))
                                  for t_ in _tracker.tracks.values() if t_ is not None]
                        raw_faces = _AS.look(det_frm, _fa_get(det_frm, defer_embedding=True), _want_n, int(g), out_fps, _known,
                                             (1.0 / max(1e-6, sx), 1.0 / max(1e-6, sy)))
                        if len(raw_faces) < _want_n:
                            raw_faces = _join_angles(raw_faces, _detect_second(det_frm, raw_faces))
                    else:
                        raw_faces = _detect_want(det_frm, want=_want_n)
                    faces = _scale_faces(raw_faces, sx, sy) if raw_faces else []
                    faces = _sort_faces_left(faces)
                    stats["det_faces_sum"] = stats.get("det_faces_sum", 0) + len(faces)
                    stats["det_faces_max"] = max(stats.get("det_faces_max", 0), len(faces))
                    # v11.2.243 (SDOS-243): how sharp this frame is, and the grey of it, so the gender gate can tell a
                    # face that is simply blurred from one it can really read. One Laplacian over a half-size grey
                    # frame, about 2 ms at 720p, and the faces carry a reference to it rather than a copy.
                    try:
                        if faces:
                            _g8 = cv2.cvtColor(cv2.resize(frm, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                                               cv2.COLOR_BGR2GRAY)
                            _gl = float(cv2.Laplacian(_g8, cv2.CV_32F).var())
                            for _sf in faces:
                                try:
                                    _sf._frame_gray, _sf._frame_lap = _g8, _gl
                                except Exception:
                                    pass
                    except Exception as _se:
                        logging.debug("frame sharpness skipped: %s", _se)
                    try:
                        for _lf in faces:
                            _lb = [int(v) for v in _lf.bbox]
                            _lx1, _ly1 = max(0, _lb[0]), max(0, _lb[1])
                            _lx2, _ly2 = min(int(frm.shape[1]), _lb[2]), min(int(frm.shape[0]), _lb[3])
                            if _lx2 - _lx1 > 8 and _ly2 - _ly1 > 8:
                                _ll = float(cv2.cvtColor(frm[_ly1:_ly2:4, _lx1:_lx2:4], cv2.COLOR_BGR2GRAY).mean())
                                stats["face_luma_n"] += 1
                                stats["face_luma_sum"] += _ll
                                if _ll < 45.0:
                                    stats["dark_faces"] += 1
                    except Exception:
                        pass
                    if multi_face_safe and len(faces) > max_faces:
                        faces = _keep_n_faces(faces, _tracker, max_faces, refs=refs)
                    # Frames elapsed since the previous detection. Velocity and
                    # the One-Euro filter are both expressed per OUTPUT frame,
                    # so they need the real interval, not an assumed 1.
                    _det_dt[0] = float(max(1, g - _last_det_frame[0])) if _last_det_frame[0] >= 0 else 1.0
                    _last_det_frame[0] = g

                    # Adaptive high-resolution probe. Do NOT wait for total face
                    # loss: small or low-confidence faces are exactly the cases where
                    # the old implementation reverted to the original. The second
                    # pass is only invoked when needed, so normal frontal processing
                    # keeps the fast path.
                    # Default OFF (config ENABLE_HI_DET_PROBE). Total miss still
                    # probes via needs_hi = not faces below.
                    try:
                        from config import ENABLE_HI_DET_PROBE as _hi_probe_enabled
                    except Exception:
                        _hi_probe_enabled = os.environ.get("PHOENIX_HI_DET_PROBE", "0").strip().lower() in ("1", "true", "yes", "on")
                    needs_hi = not faces
                    if faces:
                        missing_slot = bool(multi_face_safe and len(faces) < max_faces)
                        needs_hi = missing_slot or (
                            any(
                                _area(f) < 4500.0
                                or min(float(f.bbox[2]-f.bbox[0]), float(f.bbox[3]-f.bbox[1])) < 58.0
                                or _fnum(getattr(f, "det_score", 0.5), 0.5) < 0.28
                                or _frontal_score(f) < 0.50
                                for f in faces
                            ) and _hi_probe_enabled
                        )
                    if needs_hi or (not faces and _no_face_streak[0] > 0):
                        try:
                            # NOTE (v11.2.12): raising this ceiling toward the
                            # native width was tried and reverted. RetinaFace
                            # resizes whatever it is handed down to det_size
                            # (640x640) internally, so a wider probe frame does
                            # not give it more face to work with - it only costs
                            # a larger resize. The lever for a face that is too
                            # small to detect is DET_SIZE, not this width.
                            hi_w = min(frm.shape[1], 1280 if multi_face_safe else 1024)
                            det2, sx2, sy2 = _make_det_frame(frm, hi_w)
                            raw2 = _fa_get(det2, defer_embedding=True)
                            faces2 = _scale_faces(raw2, sx2, sy2) if raw2 else []
                            if faces2:
                                # Merge the high-resolution result, preferring it
                                # for overlapping detections and adding genuinely new
                                # small faces.
                                merged = list(faces)
                                for f2 in faces2:
                                    overlaps = [(_bbox_iou(f2.bbox, f1.bbox), i) for i, f1 in enumerate(merged)]
                                    best_iou, best_i = max(overlaps, default=(0.0, -1))
                                    if best_i >= 0 and best_iou >= 0.20:
                                        f1 = merged[best_i]
                                        score1 = float(getattr(f1, "det_score", 0.0) or 0.0)
                                        score2 = float(getattr(f2, "det_score", 0.0) or 0.0)
                                        area1, area2 = _area(f1), _area(f2)
                                        if score2 > score1 + 0.03 or area2 > area1 * 1.05:
                                            merged[best_i] = f2
                                    else:
                                        merged.append(f2)
                                faces = merged
                            stats["detector_calls"] += 1
                        except Exception as e:
                            logging.debug("high-resolution detector probe skipped: %s", e)
                    # Zoom crops. A second full-frame pass still feeds RetinaFace
                    # 640px, so a small or side face stays small. Cropping the last
                    # known head (or a missed slot) is what actually raises recall.
                    # Only when someone is still missing — both faces already found
                    # stays on the fast path. Swap compositing is unchanged.
                    _short = (not faces) or (multi_face_safe and len(faces) < max_faces)
                    _rois = []
                    try:
                        if hasattr(_tracker, "tracks"):
                            for _t in _tracker.tracks.values():
                                _bb = getattr(_t, "last_hit_bbox", None)
                                if _bb is None:
                                    _bb = getattr(_t, "bbox", None)
                                if _bb is None:
                                    continue
                                if faces and any(_bbox_iou(_bb, getattr(_f, "bbox", None)) >= 0.20 for _f in faces):
                                    continue
                                _rois.append(_bb)
                                _short = True
                    except Exception:
                        _rois = []
                    _trk_rois = list(_rois)      # v11.2.176: the rois that are tracked people missing on this frame
                    if _short and not _rois:
                        _hh, _ww = frm.shape[:2]
                        _rois.append([_ww * 0.12, _hh * 0.02, _ww * 0.88, _hh * 0.72])
                    if _short and _rois:
                        try:
                            if _AngleSearch.enabled():            # v11.2.255: a missing person who was lying: cut out where they were, turned upright
                                for _t in list(_tracker.tracks.values()):
                                    _bb, _kk = getattr(_t, "last_hit_bbox", None), getattr(_t, "last_hit_kps", None)
                                    if _bb is None or _kk is None or any(_bbox_iou(_bb, _f.bbox) >= 0.20 for _f in faces):
                                        continue
                                    _ex = _AS.crop(frm, _bb, _kk)
                                    if _ex:
                                        faces = _join_angles(faces, _ex)
                            for _bb in _rois[:2]:
                                if any(_bbox_iou(_bb, _f.bbox) >= 0.20 for _f in faces):
                                    continue
                                # v11.2.176: a missing tracked face - any size, a wider search (a fast step moves it far)
                                if any(_bb is _r for _r in _trk_rois):
                                    _extra = _zoom_detect(frm, _bb, pad=1.6, force=True)
                                else:
                                    _extra = _zoom_detect(frm, _bb)
                                if _extra:
                                    faces = _merge_detected(faces, _extra)
                                    stats["zoom_hits"] = stats.get("zoom_hits", 0) + len(_extra)
                                stats["detector_calls"] += 1
                                if multi_face_safe and len(faces) >= max_faces:
                                    break
                            faces = _sort_faces_left(faces)
                            if multi_face_safe and len(faces) > max_faces:
                                faces = _keep_n_faces(faces, _tracker, max_faces, refs=refs)
                        except Exception as e:
                            logging.debug("zoom detect skipped: %s", e)
                    faces, _face_ema = _smooth_faces(faces, _face_ema)

                    # Reject detections whose own 5 keypoints do not describe a
                    # paintable face (see _kps_reliable). This runs AFTER the
                    # hi-res probe rescue above, so a real face that is merely
                    # small or partly turned still gets its second chance
                    # first; only genuinely inconsistent reads are dropped
                    # here. A rejected identity falls straight into the
                    # existing "no detection this frame" path below, which
                    # already holds the last good geometry through a bounded
                    # gap instead of painting - exactly the behaviour wanted
                    # here, reused rather than reinvented.
                    _n_before_kps_gate = len(faces)
                    _reliable = []
                    _weak = []
                    for f in faces:
                        tr_guess = None
                        if hasattr(_tracker, "tracks"):
                            best_iou, best_tr = 0.12, None
                            for t in _tracker.tracks.values():
                                anc = getattr(t, "last_hit_bbox", None)
                                if anc is None:
                                    anc = getattr(t, "match_bbox", None)
                                if anc is None:
                                    continue
                                try:
                                    iou = _bbox_iou(f.bbox, anc)
                                except Exception:
                                    iou = 0.0
                                if iou > best_iou:
                                    best_iou, best_tr = iou, t
                            tr_guess = best_tr
                        _turn_read(frm, f, tr_guess)                # v11.2.213 (SDOS-213)
                        if _kps_reliable(f, tr_guess):
                            _reliable.append(f)
                        else:
                            _weak.append(f)
                            try:
                                f._kps_weak = True      # v11.2.176: read by MultiFaceTracker._elim_side
                            except Exception:
                                pass
                    if _reliable:
                        if multi_face_safe:
                            # KEEP a weak second person. Old code used slot 0's
                            # box / faces[:1] and deleted the man every frame.
                            keep = list(_reliable)
                            for w in _weak:
                                try:
                                    if all(_bbox_iou(w.bbox, r.bbox) < 0.35 for r in keep):
                                        keep.append(w)
                                        stats["weak_kept"] = stats.get("weak_kept", 0) + 1
                                    else:
                                        stats["weak_dropped"] = stats.get("weak_dropped", 0) + 1
                                except Exception:
                                    keep.append(w)
                            faces = keep
                        else:
                            # 1 face: a clean bystander must not replace the
                            # person we are already on, and a wobbly entry
                            # must not be deleted just because the landmarks
                            # moved. There is only one slot.
                            keep = list(_reliable)
                            _anc_one = None
                            _tr_one = _tracker.tracks.get(0) if hasattr(_tracker, "tracks") else None
                            if _tr_one is not None:
                                _anc_one = getattr(_tr_one, "last_hit_bbox", None)
                            if _anc_one is not None:
                                for w in _weak:
                                    try:
                                        if _bbox_iou(w.bbox, _anc_one) >= 0.15:
                                            keep.append(w)
                                    except Exception:
                                        pass
                            if not keep and _weak:
                                keep = [max(_weak, key=lambda f: float(getattr(f, "det_score", 0.0) or 0.0))]
                            faces = keep
                    elif faces and not multi_face_safe:
                        _tr_pre = _tracker.tracks.get(0) if hasattr(_tracker, "tracks") else None
                        _anc_pre = getattr(_tr_pre, "last_hit_bbox", None) if _tr_pre is not None else None
                        if _anc_pre is not None:
                            _ov = []
                            for _fpre in faces:
                                try:
                                    if _bbox_iou(_fpre.bbox, _anc_pre) >= 0.22:
                                        _ov.append(_fpre)
                                except Exception:
                                    pass
                            # v11.2.254 (SDOS-254): with a known look of the person, who is who is decided by _pairs_for_frame:
                            # with nobody at the old place, keeping only the first face threw the person away as often as not
                            faces = _ov or (faces if _locked_emb[0] is not None else faces[:1])
                    if len(_reliable) < _n_before_kps_gate:
                        stats["kps_rejected"] = stats.get("kps_rejected", 0) + (_n_before_kps_gate - len(_reliable))

                    stats["detector_calls"] += 1
                    stats["det_times"].append((time.perf_counter() - t_det0) * 1000)
                    last_det_g[0] = g

                    if not faces:
                        stats["det_empty"] = stats.get("det_empty", 0) + 1
                        _no_face_streak[0] += 1
                        # None, not False: nothing was looked at, so nothing
                        # was disproved. The grace window bounds this case.
                        _vis_marks.append((g, None))
                        # v11: a detector miss is not a reason to show the real
                        # face again. Carry the tracked geometry for a bounded
                        # number of frames so the swap rides through the gap.
                        # Advance every track by the frames actually elapsed.
                        _tracker.assign([], {}, dt_frames=_det_dt[0])
                        carried = _carry_pairs(_tracker, smap, max_faces,
                                               advance=False)
                        _record_geometry(carried, g)
                        for _j in _seen_ok:
                            _seen_ok[_j] = False
                        key_swap_ok[k] = dict(_seen_ok)
                        if carried:
                            last_pairs_ref[0] = carried
                        # Detection itself is visible as a heartbeat, so a slow
                        # first chunk does not look frozen.
                        det_done = min(lim, max(0, g + 1))
                        _set_phase_progress(12, 18, "Analysing faces…", det_done, lim, phase="detection")
                        continue
                    _after_real_gap = _no_face_streak[0] > 0
                    # v11.2.7: the reset moved to AFTER the gates, keyed on a
                    # candidate actually surviving them. Resetting here - on
                    # the mere fact that the detector returned a box - is what
                    # kept the streak pinned at 0/1 through a sustained
                    # occlusion: the content gate below would raise it to 1,
                    # this line would zero it on the next call, and the
                    # >= _ACTIVE_REJECT_STREAK demotion to the short taper
                    # could never be reached. "The detector returned
                    # something" and "something paintable is on screen" are
                    # different facts, and only the second one ends a gap.

                    # v11.1.10 HairGate: after a real gap, still skip the
                    # motion-veto vs pre-gap position (below), but refuse to
                    # bind a weak / unreliable first return (hair/skull/neck
                    # under motion blur). Prefer original this frame.
                    if _after_real_gap:
                        _n_gap = len(faces)
                        _tr_gap = _tracker.tracks.get(0) if hasattr(_tracker, "tracks") else None
                        _anchor_gap = None
                        if _tr_gap is not None:
                            _anchor_gap = getattr(_tr_gap, "last_hit_bbox", None)
                        _kept = []
                        for f in faces:
                            det_f = float(getattr(f, "det_score", 0.0) or 0.0)
                            overlaps = False
                            if _anchor_gap is not None:
                                try:
                                    overlaps = _bbox_iou(f.bbox, _anchor_gap) >= 0.20
                                except Exception:
                                    overlaps = False
                            reliable = _kps_reliable(f, _tr_gap if overlaps else None)
                            # Same head, even with a wobbly mouth.
                            if overlaps and (reliable or det_f >= 0.18):
                                _kept.append(f)
                                continue
                            # Not on the old box. This is someone walking in,
                            # or the first frames of a split. Do not delete
                            # them for failing to overlap a box that is gone.
                            # 2-face assignment decides who they are. 1-face
                            # has nobody else, so a solid detection is the job.
                            if not overlaps and (reliable or det_f >= (0.22 if not multi_face_safe else 0.28)):
                                _kept.append(f)
                        faces = _kept
                        if len(faces) < _n_gap:
                            stats["hair_gate_gap"] = stats.get("hair_gate_gap", 0) + (
                                _n_gap - len(faces)
                            )
                        if not faces:
                            _tracker.assign([], {}, dt_frames=_det_dt[0])
                            carried = _carry_pairs(_tracker, smap, max_faces,
                                                   advance=False)
                            _record_geometry(carried, g)
                            for _j in _seen_ok:
                                _seen_ok[_j] = False
                            key_swap_ok[k] = dict(_seen_ok)
                            if carried:
                                last_pairs_ref[0] = carried
                            det_done = min(lim, max(0, g + 1))
                            _set_phase_progress(12, 18, "Analysing faces…",
                                                det_done, lim, phase="detection")
                            continue

                    if multi_face_safe:
                        _cont_patches(frm, faces)                      # v11.2.231: the picture in each box, for the tracker's continuity rule
                        pairs = _persistent_track_pairs(
                            faces, smap, refs, _tracker, max_faces,
                            frame_shape=frm.shape if frm is not None else None,
                            dt_frames=_det_dt[0],
                        )
                    else:
                        # prev_bbox is used only to help pick the right
                        # candidate when the detector reports more than one
                        # face-like region this frame - NOT to smooth or
                        # blend the geometry that gets painted (see the
                        # single source of truth note at this chunk's start).
                        # tr.obs_bbox is the track's own last RAW real
                        # detection, correctly present or correctly None
                        # across any gap with nothing extra to invalidate.
                        _tr0_ = _tracker.tracks.get(0) if hasattr(_tracker, "tracks") else None
                        # _pairs_for_frame ranks candidates by identity
                        # (_id_sim) and matches them to references; both read
                        # normed_embedding, which a deferred face does not have
                        # yet. np.dot(None, ...) raises inside a try that
                        # returns -1.0, so this degraded silently to "no
                        # identity information" rather than failing.
                        _embed_faces(faces)
                        pairs = _pairs_for_frame(
                            faces, smap, refs,
                            max_faces=max_faces,
                            prev_bbox=_tr0_.obs_bbox if _tr0_ is not None else None,
                            frame_bgr=frm,
                            prev_bboxes=[_slot_prev_bboxes.get(j) for j in sorted(smap.keys())],
                            locked_emb=_locked_emb[0],
                            prev_kps=_one_last_kps(_geom_hist.get(0), g, _cut_list, int(1.5 * out_fps)),
                        )
                        # Motion-consistency veto: reject a live detection
                        # whose 5 keypoints land far from where THIS
                        # identity's own tracked motion says they should be,
                        # before it reaches tracker.bind() and poisons that
                        # history. _kps_reliable() upstream already rejects
                        # keypoints that are not mutually consistent with ANY
                        # rigid pose - a degenerate/impossible read. It
                        # cannot catch a read that fits a pose fine but is
                        # the WRONG pose for this identity right now: hair
                        # sweeping across the face mid-turn can pull the
                        # landmark regression onto a plausible-looking
                        # configuration that is not where the eyes and mouth
                        # actually are, for as long as the hair keeps
                        # confusing the same few reads in a similar way.
                        #
                        # This reads and writes ONLY TrackState fields
                        # (tr.kps/.vel_kps/.last_hit_kps/.missed) - the same,
                        # single state _tracker.bind() below updates and
                        # _pairs_for_frame's selection above already reads
                        # (tr.obs_bbox). Earlier attempts at this check
                        # instead compared against _stabilize_face_geometry's
                        # OWN, separately-blended "previous position" - a
                        # second smoothing pass downstream of this one, fed
                        # different inputs on a different schedule, that
                        # could itself go stale and disagree with whatever
                        # this check had just approved. That divergence, not
                        # any single threshold, was the root of the hard-
                        # edged/frozen/duplicate-looking paste reports; that
                        # second pass is gone now (a real detection is
                        # painted with its own raw geometry once accepted,
                        # exactly like the multi-face path already does), so
                        # there is only one position for this check, the
                        # bind() call right after it, and the compositor to
                        # ever agree or disagree about.
                        #
                        # Two failure modes were measured directly while
                        # building this and are guarded against explicitly:
                        # (1) comparing against tr.kps advanced by
                        # TrackState.predict()'s deliberately damped,
                        # under-committing extrapolation - correct for a
                        # cautious carry-forward guess, wrong for judging a
                        # NEW detection, since real constant-velocity motion
                        # then falls further behind every veto cycle and the
                        # measured deviation grows unbounded even though
                        # nothing is wrong. Fixed by projecting from
                        # last_hit_kps (the actual last real detection) over
                        # the full elapsed time, undamped, and by advancing
                        # the track's own prediction on every veto so it
                        # keeps pace. (2) comparing a detection right after a
                        # GENUINE gap against the pre-gap position, which
                        # carries no information about where the subject is
                        # after a real absence - skipped outright below.
                        # Bounding how many consecutive detector calls the
                        # veto may override before conceding reuses
                        # `trk_flip_frames`, the same constant the multi-face
                        # tracker already uses for "how long may a competing
                        # signal override the established one before
                        # conceding" - the same hysteresis idiom, not a new
                        # tuned number.
                        if _after_real_gap:
                            _kps_veto_streak[0] = 0
                            _kps_veto_frames[0] = 0.0
                        if pairs and len(pairs) == 1 and not _after_real_gap:
                            _pf0, _psrc0 = pairs[0]
                            _tr0 = _tracker.tracks.get(0) if hasattr(_tracker, "tracks") else None
                            _new_kps = getattr(_pf0, "kps", None)
                            # v11.2.3: a track that just reacquired (see
                            # TrackState.update()'s "ReentrySafe snap") has
                            # vel_kps deliberately zeroed - "we don't yet
                            # know this identity's motion, don't extrapolate
                            # a guess" is correct for THAT frame's own
                            # predict(), but here it means the very next
                            # frame's expected position is the frozen snap
                            # point itself, with no velocity credit at all.
                            # During sustained rapid motion (the case this
                            # veto exists to protect, not reject) the
                            # subject has plainly kept moving since the
                            # snap, so a real, correct detection reads as a
                            # huge "deviation" against a zero-velocity
                            # expectation and gets vetoed - which never lets
                            # update() run to record real velocity or clear
                            # HairGate's confirm_hits, so the SAME zero-
                            # velocity state persists and the very next
                            # candidate gets vetoed too. Measured directly:
                            # a face oscillating at up to ~55px/frame
                            # deadlocked in exactly this cycle and never
                            # painted again for the rest of a 200-frame
                            # clip. No reliable velocity yet is the same
                            # "nothing to compare against" case
                            # _after_real_gap already skips this veto for -
                            # reused here rather than reinvented.
                            _no_vel_basis = (
                                _tr0 is not None
                                and (_tr0.vel_kps is None
                                     or not bool(np.any(np.abs(_tr0.vel_kps) > 1e-6)))
                            )
                            if (_tr0 is not None and _tr0.established and not _no_vel_basis and
                                    _tr0.hits >= 3 and
                                    _tr0.kps is not None and _new_kps is not None and
                                    _tr0.kps.shape == np.asarray(_new_kps).shape and
                                    _kps_veto_streak[0] < int(_E._P.get("trk_flip_frames", 5)) and
                                    _kps_veto_frames[0] < float(_predicted_miss_budget())):
                                # Same physical head (bbox overlap) → expression,
                                # open mouth, or a rapid yaw. Never veto that;
                                # vetoing is what flashes the original face.
                                _same_head_now = False
                                try:
                                    _anc = getattr(_tr0, "last_hit_bbox", None)
                                    if _anc is None:
                                        _anc = getattr(_tr0, "bbox", None)
                                    if _anc is not None:
                                        _same_head_now = _bbox_iou(_anc, _pf0.bbox) >= 0.28
                                except Exception:
                                    _same_head_now = False
                                # v11.2.6: bbox overlap alone is not "the same
                                # head", it is "a box in the same place". The
                                # v11.1.4 hair-confusion signature is precisely
                                # a box in the same place whose LANDMARKS have
                                # moved off the face, so the overlap bypass
                                # above waved through the exact read the veto
                                # exists to catch - measured directly, 1.7px /
                                # 10.5px placement error on v11.2.3 became
                                # 14.7px / 151.8px once the bypass landed.
                                #
                                # Checking that the landmarks still sit in the
                                # same place INSIDE their own box closes it
                                # without giving back what the bypass was for.
                                # The bypass exists because a turn, a talk or
                                # an open mouth moves the landmarks a long way
                                # in image space while the head stays put, and
                                # vetoing those is what flashes the original
                                # face; none of them move the landmarks
                                # relative to the box that is drawn around
                                # them, so all of them still pass here.
                                #
                                # It is a veto in its OWN right, not merely a
                                # condition on the bypass: registration is
                                # motion-invariant, so unlike the displacement
                                # test below it stays meaningful no matter how
                                # fast the subject is moving, and letting the
                                # motion budget overrule it would just re-open
                                # the same defect through the other branch.
                                _reg_bad = False
                                try:
                                    _reg_new = _kps_registration(_new_kps, _pf0.bbox)
                                    _reg_old = _kps_registration(_tr0.last_hit_kps,
                                                                 _tr0.last_hit_bbox)
                                    if _reg_new is not None and _reg_old is not None:
                                        _reg_bad = float(np.linalg.norm(
                                            _reg_new - _reg_old)) > _REG_JUMP_TOL
                                except Exception:
                                    _reg_bad = False
                                if _reg_bad:
                                    _tr0.predict(float(_det_dt[0]))
                                    _kps_veto_streak[0] += 1
                                    _kps_veto_frames[0] += float(_det_dt[0])
                                    pairs = []
                                elif not _same_head_now:
                                    _elapsed = float(_tr0.missed) + float(_det_dt[0])
                                    _expected = _tr0.kps
                                    _est_speed = 0.0
                                    if _tr0.vel_kps is not None and _tr0.last_hit_kps is not None:
                                        _expected = _tr0.last_hit_kps + _tr0.vel_kps * _elapsed
                                        _est_speed = float(np.mean(np.linalg.norm(_tr0.vel_kps, axis=1))) * _elapsed
                                    _face_w = max(1.0, float(_pf0.bbox[2] - _pf0.bbox[0]))
                                    # Eyes + nose only. Mouth corners jump on
                                    # every open-mouth / talk frame and were
                                    # inflating mean deviation enough to veto
                                    # a perfectly good head.
                                    _new_a = np.asarray(_new_kps, np.float32)
                                    _exp_a = np.asarray(_expected, np.float32)
                                    _nuse = min(3, _new_a.shape[0], _exp_a.shape[0])
                                    _dev = float(np.mean(np.linalg.norm(
                                        _new_a[:_nuse] - _exp_a[:_nuse], axis=1)))
                                    # v11.2.6: the third term is the fix for
                                    # the inversion documented below. The first
                                    # two terms are both anchored to what the
                                    # track BELIEVES: a static tolerance, plus
                                    # credit for motion it has already measured.
                                    # Neither says anything about how much that
                                    # belief is worth, and the belief decays
                                    # with age - after `_elapsed` frames with no
                                    # real detection the subject could be
                                    # anywhere a head can plausibly have
                                    # travelled in that time, whatever the last
                                    # velocity estimate happened to say. Scaling
                                    # that plausible travel by the face's own
                                    # width keeps it resolution- and zoom-
                                    # independent, which is the property the
                                    # zoomed/cropped regime needs (the same head
                                    # turn covers far more pixels there, and a
                                    # pixel-denominated budget silently gets
                                    # stricter as you zoom in). 0.06 face-widths
                                    # per frame is roughly a head crossing its
                                    # own width in two thirds of a second - fast
                                    # for a real head, so it bounds the term
                                    # rather than opening the gate.
                                    #
                                    # The term is ~0 at _elapsed = 1, so a FRESH
                                    # prediction is judged exactly as strictly as
                                    # before: the veto keeps its full strength
                                    # in the case it was written for (v11.1.4's
                                    # hair/skull misread, which arrives while the
                                    # track is being detected every frame) and
                                    # relaxes only as the prediction it is
                                    # judging against goes stale.
                                    # Elapsed time this veto did not itself
                                    # create. Each veto calls _tr0.predict(),
                                    # which advances `missed`, which is what
                                    # `_elapsed` counts - so scoring drift off
                                    # raw _elapsed made the veto inflate the
                                    # very budget that decides it. Traced
                                    # directly on t_confused_kps: an unchanging
                                    # ~515px deviation was rejected against a
                                    # 192px budget, then 292, then 392, then
                                    # ADMITTED at 691 four calls later, purely
                                    # because the drift term had been fed 30
                                    # frames of elapsed time that the detector
                                    # never asked for - it had been reporting a
                                    # face every 5 frames throughout. Placement
                                    # error went from 3.4px mean to 143.3px.
                                    #
                                    # Detector silence and our own refusal to
                                    # accept are not the same uncertainty. Only
                                    # the first is a reason to widen the gate;
                                    # the second already has its own explicit
                                    # bound (_kps_veto_frames), and letting it
                                    # widen the budget too both double-counts
                                    # it and moves the concession from that
                                    # stated bound to an unpredictable point.
                                    _quiet = max(0.0, _elapsed - _kps_veto_frames[0])
                                    _drift = _face_w * 0.06 * max(0.0, _quiet - 1.0)
                                    _budget = _face_w * 0.35 + 0.80 * _est_speed + _drift
                                    # ORIGINAL MEASUREMENT that motivated the
                                    # `_drift` term above, kept because it is the
                                    # number any future change here has to beat.
                                    #
                                    # On a sustained rapid-motion clip (sine,
                                    # 40-frame period, ~55px/frame peak, harness
                                    # resolution mismatch corrected) the pipeline
                                    # made 42 detector calls but only 11 of them
                                    # ever became REAL anchors, and those 11 land
                                    # in tight clusters around the sine's turning
                                    # points: [4,8,12, 44,48, 84,88, 124,128,
                                    # 164,168]. Detections are accepted only
                                    # where the subject is momentarily slow and
                                    # rejected while it is actually moving, which
                                    # leaves real anchors ~36 frames apart, forces
                                    # 61% of rendered frames into _geom_for_frame's
                                    # frozen "span exceeded max_bracket" branch,
                                    # and lands the paste a mean 283px (max 681px)
                                    # from the head - present on every frame, but
                                    # far enough off it that the real face shows.
                                    #
                                    # The mechanism is a logic inversion here:
                                    # `_est_speed` comes from the track's own
                                    # velocity estimate, so when that estimate is
                                    # stale or points the wrong way (which is
                                    # exactly what a direction reversal produces,
                                    # twice per oscillation) the budget collapses
                                    # to the static floor - i.e. UNCERTAINTY ABOUT
                                    # VELOCITY MAKES THIS VETO STRICTER, when it
                                    # should make it more permissive. Each veto
                                    # then skips the update that would have
                                    # corrected the velocity, so the next call is
                                    # judged against the same bad estimate.
                                    # v11.2.3 fixed the all-zero case; v11.2.6's
                                    # `_drift` term above fixes the stale and
                                    # wrong-direction cases, by making the budget
                                    # depend on the AGE of the estimate rather
                                    # than only on its value.
                                    #
                                    # Not changed blind here: the veto exists to
                                    # catch a hair/occlusion read that is
                                    # self-consistent but wrong (v11.1.4), and
                                    # that case also passes _kps_reliable, so it
                                    # cannot be told from genuine fast motion by
                                    # any single-frame test. Distinguishing them
                                    # needs coherence across consecutive rejected
                                    # reads (real motion keeps travelling; a hair
                                    # confusion clusters at one spot), which is a
                                    # real design change and wants validation
                                    # against footage this sandbox does not have.
                                    if _dev > _budget and str(cfg.get("smooth_motion") or "").strip().lower() not in ("off", "none", "0"):
                                        # A hair misread sits still. A head
                                        # that never pauses keeps travelling
                                        # in one direction. Admit that, so
                                        # the tracker can learn the real
                                        # speed instead of rejecting every
                                        # frame of the movement.
                                        _travelling = False
                                        try:
                                            _mc = np.array([
                                                0.5 * (float(_pf0.bbox[0]) + float(_pf0.bbox[2])),
                                                0.5 * (float(_pf0.bbox[1]) + float(_pf0.bbox[3])),
                                            ], np.float32)
                                            _motion_centers.append(_mc)
                                            if len(_motion_centers) > 5:
                                                del _motion_centers[:-5]
                                            if len(_motion_centers) >= 3:
                                                _d1 = _motion_centers[-1] - _motion_centers[-2]
                                                _d2 = _motion_centers[-2] - _motion_centers[-3]
                                                _n1 = float(np.linalg.norm(_d1))
                                                _n2 = float(np.linalg.norm(_d2))
                                                if (_n1 > 0.05 * _face_w and _n2 > 0.05 * _face_w):
                                                    _cos = float(np.dot(_d1, _d2) / (_n1 * _n2 + 1e-6))
                                                    _travelling = _cos > 0.4
                                        except Exception:
                                            _travelling = False
                                        # A cut or a reframe puts the SAME
                                        # person in a new place. Registration
                                        # already passed (eyes still sit in
                                        # the box). Identity says it is still
                                        # them. Dropping the pair here is what
                                        # left the original face up for the
                                        # next several detector calls.
                                        _same_person = False
                                        try:
                                            _emb = getattr(_pf0, "normed_embedding", None)
                                            _id_lock = getattr(_tr0, "id_lock", None)
                                            if _id_lock is None:
                                                _id_lock = getattr(_tr0, "emb", None)
                                            if _emb is not None and _id_lock is not None:
                                                _va = np.asarray(_emb, np.float32).reshape(-1)
                                                _vb = np.asarray(_id_lock, np.float32).reshape(-1)
                                                _kk = min(int(_va.size), int(_vb.size))
                                                if _kk >= 8:
                                                    _same_person = float(np.dot(_va[:_kk], _vb[:_kk])) >= 0.40
                                        except Exception:
                                            _same_person = False
                                        if _same_person:
                                            _kps_veto_streak[0] = 0
                                            _kps_veto_frames[0] = 0.0
                                        elif not _travelling:
                                            _tr0.predict(float(_det_dt[0]))
                                            _kps_veto_streak[0] += 1
                                            _kps_veto_frames[0] += float(_det_dt[0])
                                            pairs = []
                        if pairs:
                            _kps_veto_streak[0] = 0
                            _kps_veto_frames[0] = 0.0
                        # If the veto emptied the pair but the detector still
                        # sees a face overlapping the last head, keep it.
                        if (not pairs) and faces and max_faces == 1:
                            _tr_keep = _tracker.tracks.get(0) if hasattr(_tracker, "tracks") else None
                            _anc_k = None
                            if _tr_keep is not None:
                                _anc_k = getattr(_tr_keep, "last_hit_bbox", None)
                                if _anc_k is None:
                                    _anc_k = getattr(_tr_keep, "bbox", None)
                            if _anc_k is not None:
                                # v11.2.6: this rescue judges on OVERLAP, which
                                # is a statement about where the box is, and it
                                # was undoing the landmark-quality veto above -
                                # traced directly: the registration veto fired
                                # on the hair-confused read and this branch put
                                # the identical face straight back at IoU 0.96,
                                # which is why closing the bypass alone changed
                                # nothing. A read whose landmarks are not on the
                                # face is not "the same head seen slightly
                                # differently", and no amount of box overlap
                                # makes it paintable, so a candidate has to
                                # clear the same registration check to be
                                # rescued. Position-based rejections - the
                                # motion budget - are exactly what this branch
                                # is still for.
                                _reg_anchor = None
                                try:
                                    _tk = _tr_keep
                                    if _tk is not None:
                                        _reg_anchor = _kps_registration(
                                            _tk.last_hit_kps, _tk.last_hit_bbox)
                                except Exception:
                                    _reg_anchor = None
                                _best_keep = None
                                _best_iou = 0.0
                                for _fk in faces:
                                    if _reg_anchor is not None:
                                        _rk = _kps_registration(
                                            getattr(_fk, "kps", None), _fk.bbox)
                                        if _rk is not None and float(np.linalg.norm(
                                                _rk - _reg_anchor)) > _REG_JUMP_TOL:
                                            continue
                                    try:
                                        _iu = _bbox_iou(_fk.bbox, _anc_k)
                                    except Exception:
                                        _iu = 0.0
                                    if _iu > _best_iou:
                                        _best_iou, _best_keep = _iu, _fk
                                if _best_keep is not None and _best_iou >= 0.22:
                                    _only = smap.get(0) or next(iter(smap.values()))
                                    pairs = [(_best_keep, _only)]
                                    _kps_veto_streak[0] = 0
                                    _kps_veto_frames[0] = 0.0
                        # v11.2.7 CONTENT GATE. Every gate above this line
                        # reasons about the detector's OUTPUT - the box, the
                        # landmarks, the score, where they sit, how they move.
                        # None of them look at the pixels underneath, so a
                        # confident, well-posed, correctly-sized, correctly-
                        # placed, self-consistent detection over the back of
                        # someone's head passes all of them. That is the
                        # reported "face pasted on the hair when the subject's
                        # face is not visible", and it is why t_occlusion has
                        # been reporting 0/90 frames suppressed through every
                        # round of geometric fixes: the swap was not being
                        # HELD onto the occluder by a stale anchor, it was
                        # being freshly re-detected and re-bound on every
                        # single detector call, 20 of 20.
                        if frm is not None and pairs:
                            _kept = []
                            for _cf, _csrc in pairs:
                                _ctr = None
                                for _cj, _csf in smap.items():
                                    if _csf is _csrc:
                                        _ctr = (_tracker.tracks.get(_cj)
                                                if hasattr(_tracker, "tracks") else None)
                                        break
                                _anc_e = None
                                if _ctr is not None:
                                    _anc_e = getattr(_ctr, "last_hit_bbox", None)
                                    if _anc_e is None:
                                        _anc_e = getattr(_ctr, "obs_bbox", None)
                                _ext_ok = True
                                if _anc_e is not None:
                                    _ext_ok = _same_extent(_cf.bbox, _anc_e)
                                _vis, _dd = _content_visible(frm, _cf, _ctr)
                                _vis = bool(_vis and _ext_ok)
                                # Lighting drift must not blank the swap. A
                                # high-confidence LIVE detection whose box is
                                # still the same size as the last good face is
                                # the subject, even if Cr/Cb moved. Chroma
                                # remains the occluder test for collapsed /
                                # predicted boxes.
                                _is_live = not bool(getattr(_cf, "predicted", False))
                                _det_live = float(getattr(_cf, "det_score", 0.0) or 0.0)
                                if (not _vis) and _is_live and _ext_ok and _det_live >= 0.32:
                                    _vis = True
                                # The miss counter only advances while the
                                # EXTENT still looks right. An occluder
                                # collapses the box as well as changing its
                                # colour, and that case must never be widened
                                # into acceptance - only a full-size box whose
                                # colour has moved gets the benefit of the
                                # doubt, which is what a lighting change looks
                                # like and what an occlusion does not.
                                #
                                # The counter clears only when the distance is
                                # back inside the BASE tolerance. A frame that
                                # passed only because the gate had already
                                # widened HOLDS the counter where it is: the
                                # widening has to outlast the reference's climb
                                # across to the new lighting, or the tolerance
                                # snaps back to 30 on the first acceptance, the
                                # very next frame is rejected again, and the
                                # gate oscillates - one lighting change turning
                                # into a run of visible on/off transitions
                                # instead of a single one.
                                if _ctr is not None:
                                    if _vis and _dd <= _CHROMA_TOL:
                                        _ctr.skin_miss = 0
                                    elif not _vis and _ext_ok:
                                        _ctr.skin_miss = int(
                                            getattr(_ctr, "skin_miss", 0) or 0) + 1
                                if _vis:
                                    _kept.append((_cf, _csrc))
                            # "The detector returned a box" and "something
                            # paintable is on screen" are different facts, and
                            # only the second one ends a gap. _no_face_streak's
                            # own comment at the taper site already claims to
                            # count the second - "found nothing paintable at
                            # all (genuinely empty, OR EVERY CANDIDATE
                            # REJECTED)" - but the code only ever incremented
                            # it on an empty detector return, so a
                            # rejected-but-present candidate left the long
                            # REACQUIRE_GRACE_SEC window in force and the
                            # stale face kept painting for three seconds.
                            if _kept:
                                _no_face_streak[0] = 0
                            else:
                                _no_face_streak[0] += 1
                                stats["vis_reject_calls"] += 1
                            _vis_marks.append((g, bool(_kept)))
                            pairs = _kept
                        if pairs and frm is None:
                            _no_face_streak[0] = 0
                            _vis_marks.append((g, True))
                        # The single-face path keeps its own well-tested pairing
                        # (startup identity lock, reference embeddings), but it
                        # still gets the track's temporal memory so its mask and
                        # colour correction are EMA-stabilised the same way.
                        for _pf, _psrc in pairs:
                            for _sj, _sface in smap.items():
                                if _psrc is _sface:
                                    # Schmitt trigger: decide with the
                                    # PREVIOUS verdict in hand, then record
                                    # this one as the next frame's memory.
                                    _tr_prev = (_tracker.tracks.get(_sj)
                                                if hasattr(_tracker, "tracks")
                                                else None)
                                    _kok = _kps_reliable(_pf, _tr_prev)
                                    _tr = _tracker.bind(
                                        _sj, _pf, dt_frames=_det_dt[0],
                                        kps_ok=_kok,
                                    )
                                    if _tr is not None:
                                        _tr.pose_ok = bool(_kok)
                                    # Learn only from what was accepted, so an
                                    # occluder can never teach the reference to
                                    # accept itself.
                                    if frm is not None:
                                        _learn_face_chroma(frm, _pf, _tr)
                                    try:
                                        _pf._track = _tr
                                        _pf._slot = _sj
                                        if frm is not None:
                                            _pf._frame_shape = frm.shape
                                            if _tr is not None:
                                                _tr._frame_wh = (int(frm.shape[1]), int(frm.shape[0]))
                                        # FIX (debug session): single-face path previously
                                        # hardcoded _occlusion_guard=False unconditionally,
                                        # which meant a face partially outside the frame
                                        # (or otherwise low boundary confidence) still got
                                        # pasted with a full, untrimmed mask. Multi-face
                                        # already computes this; single-face never did.
                                        # Gate ONLY on frame-boundary confidence here (not
                                        # is_marginal / profile score) so ordinary profile
                                        # turns are NOT affected — that was the specific
                                        # regression the previous hardcoded False avoided.
                                        _boundary_conf = 1.0
                                        if HAS_PHASE1:
                                            try:
                                                _boundary_conf = validate_detection_confidence(
                                                    _pf.bbox,
                                                    frm.shape if frm is not None else None,
                                                    getattr(_pf, "landmark_2d_106", None),
                                                )
                                            except Exception:
                                                _boundary_conf = 1.0
                                        _want = float(np.clip((0.75 - _boundary_conf) / 0.35, 0.0, 1.0))
                                        # v11.2.0: light occlusion trim on marginal
                                        # single-face (hair/hand in box) — was
                                        # multi-only; full mask covered ears/hair.
                                        try:
                                            if _face_looks_marginal(_pf):
                                                _want = max(_want, 0.40)
                                        except Exception:
                                            pass
                                        _pf._occlusion_guard = (
                                            _tr.ramp_occlusion(_want) if _tr is not None else _want
                                        )
                                    except Exception:
                                        pass
                                    break

                    # v11.1.10: drop live pairs still paste-frozen (reacquire
                    # confirmation). Multi-face already gates inside
                    # _persistent_track_pairs; single-face bind can leave a
                    # frozen track attached — do not record/paint it.
                    if pairs:
                        pairs = [(f, s) for f, s in pairs if _face_swap_allowed(f)]

                    if pairs and max_faces == 1 and _locked_emb[0] is None:
                        cand_emb = pairs[0][0].normed_embedding
                        if _startup_emb_buf:
                            sim = float(np.dot(_startup_emb_buf[-1], cand_emb))
                            if sim >= 0.45:
                                _startup_confirm[0] += 1
                                _startup_emb_buf.append(cand_emb)
                            else:
                                _startup_confirm[0] = 1
                                _startup_emb_buf = [cand_emb]
                        else:
                            _startup_confirm[0] = 1
                            _startup_emb_buf = [cand_emb]

                        if _startup_confirm[0] >= 3:
                            _locked_emb[0] = np.mean(np.stack(_startup_emb_buf[-3:], axis=0), axis=0)
                            nrm = float(np.linalg.norm(_locked_emb[0])) + 1e-6
                            _locked_emb[0] = _locked_emb[0] / nrm
                            logging.info("Startup identity locked after %d consistent frames", _startup_confirm[0])
                        # Do NOT clear pairs while locking. That flashed the
                        # original face on every profile/partial frame until
                        # three high-sim embeddings arrived — they never do
                        # on a side view.

                    # A real, accepted detection is painted with its own RAW
                    # geometry - no extra blend-toward-history step here.
                    # That step (_stabilize_face_geometry, since removed) was
                    # a second, independently-maintained "smoothed position"
                    # alongside TrackState's own (tr.bbox/tr.kps, EMA and
                    # One-Euro-filtered in swap_engine.py), fed slightly
                    # different inputs in a different order, with no
                    # synchronization between the two. That divergence - not
                    # any single threshold in either one - was the root of
                    # the hard-edged/frozen/duplicate-looking paste reports:
                    # whichever of the two happened to still hold stale data
                    # could silently outvote the other. Trusting the raw,
                    # gated detection directly matches how the multi-face
                    # path already works, which has not needed a second
                    # smoothing layer.
                    if pairs:
                        # Update the slot that actually received the source face.
                        # This prevents bbox history from swapping when detector
                        # ordering changes.
                        for pf, psrc in pairs:
                            for sj, sface in smap.items():
                                if psrc is sface:
                                    _slot_prev_bboxes[sj] = pf.bbox.astype(np.float32).copy()
                                    break
                        _last_swap_bboxes.clear()
                        for sj in sorted(smap.keys()):
                            bb = _slot_prev_bboxes.get(sj)
                            if bb is not None:
                                _last_swap_bboxes.append(bb.copy())
                        last_bboxes_ref[0] = list(_last_swap_bboxes)

                    # Carry forward any slot that pairing did NOT cover this
                    # frame - not only when EVERY slot failed to pair.
                    #
                    # The previous check ("if not pairs") only carried when the
                    # WHOLE list came back empty, so a slot that fails to pair
                    # while a DIFFERENT slot in the same frame succeeds got
                    # nothing at all: no real pair, no carried one either - a
                    # silent hole in the one guarantee this engine is built
                    # around ("a slot always gets carried through a miss").
                    # Measured directly: a heavily-occluded identity in a
                    # two-face scene (a near-total overlap, its own visible
                    # sliver too narrow for a reliable landmark read) went 82
                    # CONSECUTIVE frames with NOTHING recorded for it, purely
                    # because the OTHER identity kept pairing successfully
                    # every single frame and so the all-or-nothing check never
                    # tripped. That is what a downstream fix (bounding how long
                    # a gap may be bridged) surfaced as a visible defect - the
                    # gap this closes was always there, just never this long
                    # before a slot's own kps could get rejected outright.
                    pairs = list(pairs or [])
                    covered = {sj for _pf, psrc in pairs
                              for sj, sface in smap.items() if psrc is sface}
                    missing = set(smap.keys()) - covered
                    if missing:
                        have_srcs = {id(psrc) for _pf, psrc in pairs}
                        for pf, psrc in _carry_pairs(_tracker, smap, max_faces, advance=False):
                            if getattr(pf, "_slot", None) in missing and id(psrc) not in have_srcs:
                                pairs.append((pf, psrc))
                    # Wipe exit-era timeline even while confirm-frozen (no pairs).
                    _scrub_reacquire_timelines(g)
                    # A single frame's bookkeeping must never destroy a
                    # render that has already been running for twenty minutes.
                    # One frame missing from the geometry timeline is a brief
                    # hold - the engine is built for that - while an exception
                    # here loses the whole job, which is what an alpha_ema of
                    # None did on the first frame after a shot cut. Logged
                    # loudly once, then at debug, so a real defect is still
                    # visible instead of being silently swallowed.
                    try:
                        _record_geometry(pairs or [], g)
                    except Exception as _rge:
                        if not stats.get("record_geom_error_logged"):
                            stats["record_geom_error_logged"] = True
                            stats["record_geom_error"] = f"{type(_rge).__name__}: {_rge}"
                            logging.error(
                                "record_geometry failed at frame %s (%s: %s) - "
                                "this frame holds instead; the job continues",
                                g, type(_rge).__name__, _rge, exc_info=True)
                        else:
                            logging.debug("record_geometry failed at %s: %s", g, _rge)
                        stats["record_geom_errors"] = int(
                            stats.get("record_geom_errors", 0) or 0) + 1
                    # A pair that comes back predicted means the detector ran
                    # and this identity was not among what it found.
                    for _j in _seen_ok:
                        _seen_ok[_j] = False
                    for _f, _ in (pairs or []):
                        _j = getattr(_f, "_slot", None)
                        if _j in _seen_ok and not bool(getattr(_f, "predicted", False)):
                            _seen_ok[_j] = True
                    key_swap_ok[k] = dict(_seen_ok)
                    # SDOS-077. TWO-PERSON MODE NEVER WROTE A VISIBILITY VERDICT.
                    # The True/False marks that _compute_blind_spans needs to
                    # CLOSE a run are written only inside the single-face
                    # branch's content gate (the `else:` of `if
                    # multi_face_safe:` above). In multi-face mode the only mark
                    # ever written was None, for an empty detector return. A run
                    # of None marks is only ended by a True or False mark, so
                    # once two empty returns fell more than BLIND_AFTER_SEC
                    # apart the run stayed open for the rest of the job: one
                    # blind span from there to the end of the video.
                    #
                    # Measured on a real 2465-frame two-person job: 23 empty
                    # returns, the first near frame 122, and blind=2321 - 94% of
                    # the video rendered with the SHORT grace window
                    # (_cadence_taper, 3-12 frames) instead of the 60-frame one.
                    # With the detector running every frame, one person rejected
                    # by the keypoint gate for as little as 4-5 frames then fell
                    # out of the timeline altogether and the original showed:
                    # REVERTS=963, 39% of frames with no face painted at all.
                    # Replaying those 23 empties through the real function
                    # reproduces blind=2321 exactly; with a verdict written on
                    # every call the same job has 0 blind frames.
                    #
                    # True when ANY person was bound to a real detection this
                    # call, False when faces were found but none was usable -
                    # the same meaning the single-face path gives them.
                    if multi_face_safe and not (_vis_marks and _vis_marks[-1][0] == g):
                        _any_seen = any(_seen_ok.values())
                        _vis_marks.append((g, True if _any_seen else False))
                        if not _any_seen:
                            stats["vis_reject_calls"] += 1
                    if pairs:
                        last_pairs_ref[0] = pairs
                    det_done = min(lim, max(0, g + 1))
                    _set_phase_progress(12, 18, "Analysing faces…", det_done, lim, phase="detection")
                else:
                    stats["tracker_hits"] += 1
                    # Between detections, follow the face pixels instead of a
                    # damped velocity guess. That guess is what trails a quick
                    # nod or turn. Lucas-Kanade on the five landmarks is the
                    # same trick live swap tools use; a failed track falls
                    # back to the velocity coast.
                    _dt_skip = float(max(1, skip_n))
                    if prev_flow is not None:
                        for _tr in _tracker.tracks.values():
                            if _tr is None:
                                continue
                            if not _tr.flow_correct(prev_flow, frm):
                                _tr.predict(_dt_skip)
                        carried = _carry_pairs(_tracker, smap, max_faces, advance=False)
                    else:
                        carried = _carry_pairs(_tracker, smap, max_faces, dt_frames=_dt_skip)
                    _record_geometry(carried, g)
                    # Detector deliberately skipped: its most recent verdict on
                    # whether each face is visible still stands.
                    key_swap_ok[k] = dict(_seen_ok)

            # One-sided hold: how long a lost identity may be held/faded
            # before the render loop gives up and reverts to the original
            # frame. This used to be capped at ~12 output frames (well under
            # 0.5s at most fps/preset combinations), which was short enough
            # that an ordinary detection gap - a fast pan, a genuine
            # multi-frame detector miss - could exceed it and revert to the
            # original face for a few frames even though the subject never
            # left the shot. This is a DIFFERENT failure mode than what the
            # HoldThrough bbox-overlap rescues above address: those rescue a
            # frame where the detector still reports SOMETHING but an
            # earlier gate was wrongly distrusting it; this covers a
            # genuine detector miss with nothing at all to rescue. The
            # frame-edge/containment checks in _run_job_body's render loop
            # are what actually catch a genuine departure (subject walks out
            # of frame) regardless of this value, so lengthening it mainly
            # trades a longer worst-case hold on a stale position - for a
            # non-edge-touching failure like a hard scene cut - against far
            # fewer needless reverts during ordinary gaps. Never shorter than
            # the previous cadence-derived floor.
            _cadence_taper = int(max(3, min(2 * max(1, skip_n, swap_gap_base), 12)))
            taper = max(_cadence_taper, int(round(out_fps * REACQUIRE_GRACE_SEC)))
            # How long a gap BETWEEN TWO REAL DETECTIONS is still safe to
            # bridge with a full, confident interpolation - expressed as a
            # TIME budget (see _geom_for_frame's docstring for why a fixed
            # frame count cannot work here) and converted to output frames at
            # the actual output fps, so it does not have to be re-tuned
            # whenever fps or the detection cadence preset changes.
            # v11.2.0 CinemaQA: 0.55s (was 0.7s ReentrySafe / 1.5s Continuum).
            # Reacquire wipes timelines; this bounds any residual real–real gap.
            #
            # Deliberately floored on _cadence_taper, NOT the (now much
            # larger) one-sided-hold `taper` above: this bounds a DIFFERENT
            # risk - confidently straight-line-bridging a gap between two
            # real detections when the subject's actual path in between was
            # not straight (a turn, a roll, a round trip). A longer
            # one-sided hold grace period has nothing to do with that and
            # must not loosen it.
            max_bracket_frames = max(_cadence_taper + 1, int(round(out_fps * 0.55)))

            # Measured directly in an earlier round: applying the long grace
            # window unconditionally let a sustained hand/object occlusion
            # paste the swap on top of the occluder for far longer than
            # before. _no_face_streak already counts consecutive KEY-FRAME
            # DETECTOR CALLS that found nothing paintable at all (genuinely
            # empty, or every candidate rejected) - it does NOT increment for
            # a cadence-skipped key frame the detector was never asked to
            # look at. A streak past a couple of calls means the content
            # itself is actively failing the visibility check right now
            # (occlusion, looking away, a degenerate read), which is exactly
            # the case the short, original taper was already tuned to bound;
            # a single blip (typical of ordinary motion blur during a brief
            # camera move) is not enough to demote, so genuine tracking gaps
            # still get the long grace window.
            # SDOS-075. This used to be a count of DETECTOR CALLS, set to 2,
            # and it is the direct cause of the intermittent revert to the
            # original face.
            #
            # The evidence was weighed backwards. Two different things set a
            # mark here:
            #   * the detector returned NOTHING - weak evidence the face may
            #     have gone - which needed BLIND_AFTER_SEC (0.75 s, ~22 frames)
            #     before it demoted anything;
            #   * the detector returned a face and every candidate was
            #     REJECTED downstream - which is positive evidence the face IS
            #     there, only that this read was not trusted - and that
            #     demoted after 2 calls, as little as 2 OUTPUT FRAMES at
            #     det_n=1 and 10 at the default cadence.
            #
            # So the reading that proves the subject is present collapsed the
            # grace window up to ten times faster than the reading that
            # suggests they are absent. Once demoted, eff_taper drops from
            # REACQUIRE_GRACE_SEC (60 frames) to _cadence_taper (3-12), the
            # held face fades within a few frames, and the original shows -
            # until the next accepted detection brings it back. That is the
            # reported intermittent revert, and the fading extrapolated face
            # on the way down is the reported ghost.
            #
            # It is now a DURATION, in output frames, and no quicker than the
            # absence path. A rejected run still demotes - a face that can
            # never be confirmed must not be painted forever - but only after
            # it has persisted as long as an empty detector would have to.
            _reject_blind = max(2.0, float(out_fps) * REJECT_BLIND_SEC)

            # How long "the detector returned nothing" may run before it stops
            # being a gap to ride through and becomes evidence of absence.
            # Deliberately independent of `taper`: taper is how fast a held
            # face DIMS, this is how long it may be held at all when nothing
            # has been seen. Tying them together forced a single number to
            # answer both, and every value was wrong for one of them - a long
            # one carried a ghost 411 frames past a subject's exit, a short
            # one made every motion-blur dropout dim and pop.
            _blind_after = max(1.0, float(out_fps) * BLIND_AFTER_SEC)

            def _blind_spans():
                """Frame ranges over which nothing paintable was ever found.

                The logic lives in _compute_blind_spans (module level) so it
                can be tested directly rather than through a replica."""
                return _compute_blind_spans(_vis_marks, _blind_after, _reject_blind)

            def _in_blind_span(g):
                for a, b in _blind_spans():
                    if a <= g < b:
                        return True
                return False

            def _records_at(g):
                """Every slot's geometry for output frame ``g`` - with the carried position of a face that is partly
                hidden behind another (v11.2.210, _HiddenHold), for the swap and the painting alike."""
                out = _records_raw(g)
                if _hh_on:
                    out = _HH.apply(out, g)
                if _sh_on:
                    out = _SH.apply(out, g)              # v11.2.231: two side views in contact
                return out

            def _records_raw(g):
                """...with a face the detector lost placed by its own pixels (v11.2.254, _HeadFollow)."""
                out = _records_seen(g)
                return _HF.apply(out, g) if _hf_on else out

            def _records_seen(g):
                """Every slot's geometry for output frame ``g``, as the job's timeline has it."""
                # Only once no future chunk can ever supply another real
                # detection (source exhausted or the requested duration is
                # already met) is it safe to tell _geom_for_frame how close
                # ``g`` is to the clip's actual last frame - see its
                # end_gap docstring for why that only softens the true-EOF
                # tail and never a genuine mid-video disappearance.
                end_gap = (lim - 1 - g) if (eof or produced >= lim) else None
                _blind = _in_blind_span(g)
                eff_taper = _cadence_taper if _blind else taper
                # Confine the timeline to the shot this frame belongs to. A
                # detection from before the cut and one from after it are not
                # two samples of the same motion, and _geom_for_frame would
                # bracket them and lerp - which is the face sliding from where
                # the old shot left it to where the new shot found it, over up
                # to max_bracket frames. Clipping the timeline instead makes
                # the first frames of a new shot one-sided, so they hold and
                # fade like any other entry with no anchor behind it.
                _lo, _hi = _shot_lo(g), _shot_hi(g)
                out = {}
                for slot in sorted(smap.keys()):
                    if slot in _no_preroll and g < _no_preroll[slot]:
                        continue
                    _tl = _geom_hist.get(slot) or []
                    if _cut_list:
                        _tl = [(gg, rr) for (gg, rr) in _tl if _lo <= gg < _hi]
                    rec = _geom_for_frame(_tl, g, eff_taper,
                                          max_bracket=max_bracket_frames,
                                          end_gap=end_gap,
                                          hold_after=_cadence_taper)
                    if rec is not None:
                        # v11.2.176: seen within 2 frames, and how much its recent real crops read as the other person
                        rec = dict(rec)
                        rec["seen_near"] = any(abs(int(gg) - int(g)) <= 2 and rr.get("det") for gg, rr in _tl)
                        _xs = [float(rr["xid"]) for gg, rr in _tl
                               if abs(int(gg) - int(g)) <= 3 and rr.get("det") and rr.get("xid") is not None]
                        rec["xid_near"] = float(np.median(_xs)) if _xs else None
                        out[slot] = rec
                return out

            # v11.2.210 (SDOS-210): before any swap of this chunk, the frames in order - which face is partly hidden
            # behind another, and where it really is (see _HiddenHold). The swap crop and the painting then use it.
            _hh_on = False
            _sh_on = False
            _hf_on = False
            if bool(int(_E._P.get("clean_readings", 1))) and n > 0:     # v11.2.255: before anything is placed by them
                for _sl in list(_geom_hist):
                    try:
                        _geom_hist[_sl] = _clean_readings(_geom_hist[_sl], int(gidx[0]), tuple(_cut_list))
                    except Exception as _ce:
                        logging.debug("readings not checked: %s", _ce)
            if _HeadFollow.enabled():                            # v11.2.254: first, so the other two never see a hole
                try:
                    _touch_s = {}
                    # (the frames after the last looked-at one go to the next chunk, which knows what comes after them: not yet)
                    _k_end = n - 1
                    if not (eof or produced >= lim) and key_indices:
                        _g_end = max(gidx[k] for k in key_indices)
                        _k_end = max((k for k in range(n) if gidx[k] <= _g_end), default=-1)
                    for k in range(_k_end + 1):
                        _gk, _rk = int(gidx[k]), _records_seen(gidx[k])
                        for _s_t in (_touching_slots(_rk) if len(_rk) >= 2 else ()):
                            _touch_s[_s_t] = _gk
                        _HF.step(_gk, cframes[k], _rk, {s_ for s_, g_ in _touch_s.items() if _gk - g_ <= int(out_fps)}, out_fps,
                                 is_cut=_gk in _cut_gs)
                    _HF.close(gidx, cframes, _records_seen, lambda g_: _touch_s if len(_touch_s) else (), out_fps,
                              {int(c_) for c_ in _cut_gs}, _k_end)
                    _hf_on = True
                except Exception as _hfe:
                    logging.warning("head follow skipped: %s", _hfe)
            if multi_face_safe and _SideHold.enabled():
                try:
                    for k in range(n):
                        _SH.step(gidx[k], cframes[k], _records_raw(gidx[k]), is_cut=int(gidx[k]) in _cut_gs)
                    _sh_on = True
                except Exception as _she:
                    logging.debug("side-view carry skipped: %s", _she)
            if multi_face_safe and _HiddenHold.enabled():
                try:
                    for k in range(n):
                        _HH.step(gidx[k], cframes[k], _records_raw(gidx[k]), is_cut=int(gidx[k]) in _cut_gs)
                    _hh_on = True
                except Exception as _he:
                    logging.debug("hidden-face carry skipped: %s", _he)

            # Phase 2 — swap-network scheduling. Detection and tracking can run
            # on sparse key frames; the ONNX forward pass is far more expensive
            # still, so it gets its own, motion-adaptive interval on top.
            selected = []
            # SDOS-090: with a swap gap above 1 (Best/Balanced/Fast), every frame is also looked at for fast motion of the face
            # (see _FaceMotionKeys) and swapped on when it moves or changes fast. With the switch off, or at Ultra, this is
            # exactly the loop it replaces: only the key frames are visited.
            _fmk_on = bool(_FMK.enabled() and (swap_gap_base > 1 or skip_n > 1))
            _smart_keys = _smart_job and (swap_gap_base > 1 or skip_n > 1)       # v11.2.204
            _loop_all = _fmk_on or _smart_keys
            _key_set = set(key_indices)
            _recs_cache = {}

            def _recs_c(gg):
                if gg not in _recs_cache:
                    if len(_recs_cache) > 8:
                        _recs_cache.clear()
                    _recs_cache[gg] = _records_at(gg)
                return _recs_cache[gg]
            for k in (range(n) if _loop_all else key_indices):
                g = gidx[k]
                is_key = (k in _key_set) if _loop_all else True
                forced = None
                if _fmk_on and k > 0 and int(gidx[k - 1]) == int(g) - 1:
                    forced = _FMK.check(cframes[k - 1], cframes[k], _recs_c(int(g) - 1), _recs_c(int(g)), g)
                # v11.2.204 (SDOS-204), Optimized only: every frame is swapped while two faces touch (contact) or while a
                # face is turned more than about 40 degrees (side pose), whatever the swap interval.
                _sk = None
                if _smart_keys and (multi_face_safe or is_key):
                    _rs = _recs_c(int(g))
                    _sk = ("contact" if (multi_face_safe and _faces_touch(_rs)) else
                           "side" if _side_pose(_rs) else None)
                if not (is_key or forced or _sk):
                    continue
                visible = key_swap_ok.get(k) or {}
                recs = _records_at(gidx[k])
                if not recs:
                    continue
                # Do not skip a key just because the occlusion flag is False.
                # That left `_aligned_hist` empty and the renderer painted
                # the original clip.
                mclass = key_motion_map.get(k, "MEDIUM")
                gap = _adaptive_swap_gap(swap_gap_base, mclass, quality)
                _gap0 = gap
                if _sk:
                    gap = 1
                due = (is_key or bool(_sk)) and (g < initial_force_until or last_swap_g[0] <= -10**8 or (g - last_swap_g[0]) >= gap)
                if _sk and due and (g - last_swap_g[0]) < _gap0 and not forced:
                    stats[_sk + "_keys"] = int(stats.get(_sk + "_keys", 0)) + 1
                if due or forced:
                    selected.append(k)
                    last_swap_g[0] = g
                    if _fmk_on:
                        if forced and not due:
                            _FMK.commit(forced)
                        _FMK.mark_swap(recs, g)
            key_indices_for_swap = selected

            # ---------------------------------------------------------------
            # Phase 2a (parallel) — run ONLY the swap network on the selected
            # key frames and keep each identity's 128x128 aligned result.
            #
            # Compositing is deliberately NOT done here. The aligned crop is the
            # expensive part; placement, masking, background and colour match
            # are cheap, frame-specific, and must happen in strict frame order
            # so the mask and colour EMAs advance monotonically in time. Doing
            # them inside out-of-order workers is what let a frame be toned by
            # statistics belonging to a frame several tenths of a second away.
            # ---------------------------------------------------------------
            enh = cfg.get("enhancer") or "None"
            _gpen_prev = {}     # slot -> (frame, detail layer) of its last GPEN restore, for steady detail
            enh_scope = (cfg.get("enhance_scope") or "primary").lower()
            enh_all = enh_scope.startswith("all")

            def _aligned_post(is_primary):
                """Enhancer applied ONCE, to the aligned crop.

                Running an enhancer on the output frame meant only frames the
                swapper ran on were enhanced, so enhanced and unenhanced frames
                alternated at the swap cadence - the face pulsing in texture and
                tone several times a second. Enhancing the cached aligned crop
                means every frame that reuses it is enhanced identically, at a
                fraction of the cost (128x128 instead of a padded face ROI).
                """
                if not enh or enh == "None":
                    return None
                if not (enh_all or is_primary):
                    return None

                def _post(crop, target=None, key=None, frame=None):
                    try:
                        # GPEN first: "GPEN + Cinematic" also contains the word "cinematic"
                        if _is_gpen(enh):
                            prev, prev_b = None, None
                            if key is not None and frame is not None:
                                with _GPEN_LOCK:
                                    pk = _gpen_prev.get(key)
                                if pk is not None and 0 < frame - pk[0] <= 3:
                                    prev = pk[1]
                                    # v11.2.240: ...and how much of it was used, so the amount does not step about
                                    prev_b = pk[2] if len(pk) > 2 else None
                            out, det, bl = _gpen_restore(crop, target=target, prev_detail=prev, prev_blend=prev_b)
                            if out is not None and key is not None and frame is not None:
                                with _GPEN_LOCK:
                                    # a skipped frame keeps the amount it would have used, so the next frame eases from
                                    # it rather than starting again from the search's top step
                                    _gpen_prev[key] = (frame, det if det is not None else prev,
                                                       bl if bl is not None else prev_b)
                            if out is not None and "cinematic" in str(enh).lower():
                                # "GPEN + Cinematic": the restored face gets the subtle glow / HDR / vibrance on top
                                out = _soft_polish(out, "Cinematic (clarity + smooth)")
                            if out is None:
                                if not _GPEN["fallback_logged"]:
                                    _GPEN["fallback_logged"] = True
                                    logging.warning("GPEN unavailable - this job uses Cinematic instead")
                                return _soft_polish(crop, "Cinematic (clarity + smooth)")
                            stats["gfpgan_calls"] += 1
                            return out
                        if _is_soft_polish(enh):
                            return _soft_polish(crop, enh)
                        big = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_CUBIC)
                        out = _enhance(big, enh)
                        if out is None:
                            return None
                        stats["gfpgan_calls"] += 1
                        # Return the restored crop AT ITS OWN RESOLUTION.
                        # This used to resize straight back down to the
                        # swapper's 128, which threw away everything the
                        # restorer had just produced: measured on pore-level
                        # content, 85% of the restored detail was destroyed
                        # for a 400px on-screen face, and the paste then
                        # UP-sampled the 128 result back to ~400 - so the
                        # enhancer was paying full price for a result that
                        # was deleted before anyone saw it. The caller picks
                        # the size it actually needs (see choose_crop_size)
                        # and scales the affine to match.
                        return out
                    except Exception as e:
                        logging.debug("aligned enhancer skipped: %s", e)
                        return None
                return _post

            _erase_all = str(quality) in _ERASE_TIERS               # v11.2.214: these tiers look for an object at the mouth on every swap

            def swap_frame(k):
                """Produce the aligned swap crop for every slot on key frame k.

                Geometry comes from the SAME interpolated timeline the emission
                pass will use, not from whatever the tracker happened to be
                holding. Two reasons that matters:

                  * between two real detections, interpolation is exact for any
                    motion the tracker can model, while the tracker's own
                    forward prediction trails the subject - so a crop cut at
                    predicted keypoints is cut slightly off the face, and that
                    offset is then baked into every frame that reuses it;
                  * the crop and the composite that re-projects it are then
                    described by one and the same geometry, so the hand-over
                    between a freshly swapped frame and a reused one is exact.
                """
                frm = cframes[k]
                records = _records_at(gidx[k])
                if not records:
                    return k, []
                t_swap0 = time.perf_counter()

                # Largest face is the "primary" for enhancer scope.
                def _area_of(rec):
                    b = rec["bbox"]
                    return float(max(1.0, (b[2] - b[0]) * (b[3] - b[1])))
                primary_slot = max(records, key=lambda sl: _area_of(records[sl]))

                comp = _compositor()
                visible = key_swap_ok.get(k) or {}
                produced_crops = []
                seen_src = set()
                for slot, rec in records.items():
                    src = rec.get("src")
                    if src is None or id(src) in seen_src:
                        continue
                    seen_src.add(id(src))
                    _emb = getattr(src, "normed_embedding", None)
                    if _emb is None:
                        _emb = getattr(src, "embedding", None)
                    face = _E.PredictedFace(rec["bbox"], rec["kps"], rec["lmk"], _emb, 0.5)
                    face.predicted = not bool(rec.get("det", True))
                    # v11.2.247: the head's own turn, for the re-projection of the swapped face at the
                    # paste. Without it _turn_amount reads nothing and the re-projection added in
                    # 11.2.229 never fires: it was set on the REUSE path alone, and a job that reuses
                    # nothing (reused=0 on the profile clip) never reached it once.
                    face._turn_yaw_now = rec.get("turn_yaw")
                    # Cut a crop even when the visibility flag is stale. The
                    # flag is used for occlusion fade at composite time; it
                    # must not prevent the swap network from ever running.
                    try:
                        if comp is None:
                            raise RuntimeError(
                                "no compositor: the swapper model is not loaded")
                        # v11.2.214 (SDOS-214): the network is given the face WITHOUT an object held at the mouth (the lips are then
                        # drawn behind it, not around it); the paste, and the object's cut, are as before. Two faces in contact: the
                        # contact rules decide (the erase stands aside, see AlignedCompositor._erase_objects).
                        _rv, _frm_in = None, frm
                        if _erase_all:
                            try:
                                face._partners = _partner_info(records, slot)
                                _rv = _rival_landmarks(records, slot)
                            except Exception:
                                pass
                            _frm_in = comp._erase_objects(frm, frm, face, rec.get("track"), _rv, True)
                        fake, M = comp._raw_swap(_frm_in, face, src)
                    except Exception as e:
                        # debug level hid this completely at the default INFO
                        # setting, so a job that swapped NOTHING looked exactly
                        # like a job that worked. Say it once, loudly, then go
                        # back to debug so a genuine per-frame miss does not
                        # flood the log.
                        if not stats.get("swap_error_logged"):
                            stats["swap_error_logged"] = True
                            stats["swap_error"] = f"{type(e).__name__}: {e}"
                            logging.error("SWAP FAILED on slot %s: %s", slot, e)
                        else:
                            logging.debug("swap failed on slot %s: %s", slot, e)
                        fake, M = None, None
                    stats["swap_calls"] += 1
                    if fake is None or M is None:
                        if M is None:
                            _legacy_mode[0] = True
                        continue
                    # swap_calls counts ATTEMPTS, so it reads the same whether
                    # every swap worked or every one failed. This counts the
                    # ones that actually produced a face.
                    stats["swap_ok"] += 1
                    # Degenerate output (a solid or near-solid patch) is a
                    # property of the CROP, so test it once here rather than
                    # re-testing the composited frame every time the crop is
                    # reused - and judge it against the region it replaces, not
                    # an absolute floor. An absolute floor rejected legitimately
                    # low-detail faces: motion blur during exactly the fast
                    # movement this build has to handle, shallow depth of field,
                    # deep shadow. Every rejection put the real face back for a
                    # frame, converting a non-problem into a visible flick.
                    tgt = None
                    try:
                        tgt = cv2.warpAffine(frm, M, (fake.shape[1], fake.shape[0]),
                                             borderMode=cv2.BORDER_REPLICATE)
                        if not _face_region_ok(fake, (0, 0, fake.shape[1], fake.shape[0]),
                                               reference=tgt):
                            stats["swap_skips"] += 1
                            continue
                    except Exception:
                        pass
                    post = _aligned_post(slot == primary_slot)
                    if post is not None:
                        try:
                            tgt_hr = None
                            if _is_gpen(enh):
                                # the footage at the restorer's own 256, cut straight from the frame (an upscaled
                                # 128 crop cannot show any detail finer than 128 and would always hold GPEN back)
                                try:
                                    tgt_hr = cv2.warpAffine(frm, _E.scale_affine(M, 256.0 / float(fake.shape[0])),
                                                            (256, 256), borderMode=cv2.BORDER_REPLICATE)
                                except Exception:
                                    tgt_hr = tgt
                            pf = post(fake, target=tgt_hr if tgt_hr is not None else tgt, key=slot, frame=int(gidx[k]))
                            # Keep a LARGER restored crop instead of rejecting
                            # it. The old guard demanded an identical shape, so
                            # a 512 restoration was silently discarded and the
                            # 128 swapper output used in its place. Size the
                            # kept crop to the face's real on-screen span, and
                            # tell the affine the crop grew - every consumer
                            # downstream (aligned_correction, the mask, the
                            # colour match, paste_back, and the reuse path)
                            # is already size-parameterised, but they all
                            # resolve the size THROUGH this affine.
                            if pf is not None and getattr(pf, "ndim", 0) == 3 \
                                    and pf.shape[0] == pf.shape[1] \
                                    and pf.shape[0] >= fake.shape[0]:
                                base = int(fake.shape[0])
                                want = _E.choose_crop_size(M, base, int(pf.shape[0]))
                                if want != int(pf.shape[0]):
                                    pf = cv2.resize(pf, (want, want),
                                                    interpolation=cv2.INTER_AREA)
                                if want != base:
                                    M = _E.scale_affine(M, float(want) / float(base))
                                fake = pf
                            elif pf is not None and pf.shape == fake.shape:
                                fake = pf
                        except Exception:
                            pass
                    corr = _E.aligned_correction(rec["kps"], M, int(fake.shape[0]))
                    produced_crops.append((slot, fake, corr))

                stats["swap_times"].append((time.perf_counter() - t_swap0) * 1000)
                return k, produced_crops

            todo = list(key_indices_for_swap)
            if not todo:
                # Guarantee at least one neural swap on any clip that has
                # geometry. Zero swap keys was the "Done · original face"
                # job: detection ran, paint never did.
                for k in key_indices:
                    if _records_at(gidx[k]):
                        todo.append(k)
                        if len(todo) >= 3:
                            break
            keys_done += max(0, len(key_indices) - len(todo))
            _tick()

            pending = {ex.submit(swap_frame, k) for k in todo}
            while pending:
                if _cxl():
                    for fut in pending:
                        fut.cancel()
                    ex.shutdown(wait=False, cancel_futures=True)
                    raise _CancelledJob()
                done_futs, pending = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
                if not done_futs:
                    _tick()
                    continue
                for fut in done_futs:
                    try:
                        k, crops = fut.result()
                        for slot, fake, corr in crops:
                            if slot in _aligned_hist:
                                _aligned_hist[slot].append((int(gidx[k]), fake, corr))
                    except Exception as e:
                        logging.warning("swap worker failed: %s", e)
                    keys_done += 1
                    _tick()
            for slot in _aligned_hist:
                _aligned_hist[slot].sort(key=lambda t: t[0])

            def _safe_result_put(item):
                while True:
                    if _cxl(): raise _CancelledJob()
                    try:
                        result_q.put(item, timeout=8.0)
                        return True
                    except queue.Full:
                        if not writer_t.is_alive():
                            logging.error("Writer thread died — aborting result_q puts")
                            return False
                        continue

            # ---------------------------------------------------------------
            # Phase 2b (sequential, strict frame order) — composite every
            # output frame.
            #
            # This is the change that removes the flicker family. Previously
            # only key frames were composited and the frames between them were
            # filled by copying a face ROI out of a neighbouring frame, cross-
            # fading two whole frames, or - in several branches - emitting the
            # untouched original. Now every frame gets a real composite: the
            # aligned swap texture is reused, but the placement, the mask, the
            # background and the colour match are this frame's own. The face
            # therefore tracks the head continuously through fast movement,
            # never carries a neighbouring frame's exposure, and the original
            # face is never re-exposed mid-shot.
            # ---------------------------------------------------------------
            emit_upto = n - 1
            # No more input can arrive, so nothing is left to bracket toward:
            # emit everything now instead of deferring it forever.
            if not (eof or produced >= lim):
                last_key_g = max((gidx[k] for k in key_indices), default=None)
                if last_key_g is not None:
                    # Frames past the last key frame have nothing to interpolate
                    # toward yet. Hand them to the next chunk rather than
                    # guessing - guessing here is what produced the periodic
                    # original-face flash at every chunk boundary.
                    emit_upto = max(-1, max((k for k in range(n) if gidx[k] <= last_key_g),
                                            default=-1))
                    _pending_tail = [(gidx[k], cframes[k]) for k in range(emit_upto + 1, n)]

            def _nearest_aligned(slot, g):
                """Nearest cached aligned crop - bounded in time, and never
                from before the last cut.

                This used to return the temporally nearest entry however far
                away it was. Combined with the chunk-boundary trim (which
                keeps a single entry), one crop could be stamped onto a second
                or more of output, and - before the barrier above - onto a
                different shot entirely. Both are the reported "the pasted
                face holds".
                """
                hist = _aligned_hist.get(slot) or []
                if not hist:
                    return None
                lo, hi = _shot_lo(g), _shot_hi(g)
                best, bd = None, None
                for gi, fake, corr in hist:
                    if _cut_list and not (lo <= gi < hi):
                        continue          # a crop from a different shot
                    d = abs(gi - g)
                    if d > _ALIGNED_MAX_AGE:
                        continue          # too stale to still be this face
                    if bd is None or d < bd:
                        best, bd = (fake, corr), d
                return best

            swap_keys = set(key_indices_for_swap)
            writer_ok = True
            for k in range(emit_upto + 1):
                if not writer_ok: break
                if _cxl(): raise _CancelledJob()
                g = gidx[k]
                frm = cframes[k]

                # Emission crosses the cut here. _nearest_aligned already
                # refuses a crop from the other side of it, but _reuse_one
                # falls back to whatever track.fake still holds when there is
                # no cached crop - and emission walks forward, so on the first
                # frame of the new shot that fallback is the LAST frame of the
                # old one. Null it, and null the fade with it: an opacity
                # slewing down from the previous shot has nothing to do with
                # this one.
                if int(g) in _cut_gs:
                    for _tr in _tracker.tracks.values():
                        if _tr is None:
                            continue
                        _tr.fake = None
                        _tr.fake_corr = None
                        _tr.fake_size = 0
                    try:
                        for _sl in list(_paint_alpha.keys()):
                            _paint_alpha[_sl] = 0.0
                    except Exception:
                        pass

                records = _records_at(g)
                for _rs in records:
                    stats["slot_recorded"][_rs] = stats["slot_recorded"].get(_rs, 0) + 1
                if _in_blind_span(g):
                    stats["blind_frames"] += 1
                _active_fade = any(a > 0.02 for a in _paint_alpha.values())
                if not records and not _active_fade:
                    stats["revert_frames"] += 1
                    stats["tl"].append(0)
                    # Genuinely nothing tracked here (before the first face
                    # appears, or long after the last one left), and nothing
                    # still fading out either.
                    writer_ok = _safe_result_put(frm if _skin is None else
                                                 _skin.apply(frm, frm, {}, cut=int(g) in _cut_gs))
                    if writer_ok: stats["frames_out"] += 1
                    continue

                orig = frm
                out = frm.copy()
                # Painter's order: furthest (smallest) first, nearest last, so
                # the nearer person wins the contested pixels where two faces
                # touch.
                # ------------------------------------------------------------
                # Decide what each slot WANTS to paint this frame, then slew
                # the opacity toward it. Every "do not paint" decision below
                # used to cut straight to the untouched original in a single
                # frame - that hard step is what a brief gate flip showed as a
                # flash of the real face, and a sustained one as a revert.
                # Suppression is continuous here instead: a one-frame flip now
                # costs a few percent of opacity, while a sustained one still
                # reaches zero, just smoothly. See PASTE_FADE_SEC in config.py.
                #
                # `hard` marks the paths that are positive evidence the subject
                # has LEFT the frame rather than merely evidence that this
                # frame's read is unreliable. Those keep the original instant
                # behaviour: fading a face out over half a second onto the
                # background someone has already walked off is the v11.1.1
                # defect, not a smoothing improvement.
                # ------------------------------------------------------------
                _want = {}
                for slot in set(records.keys()) | {s for s, a in _paint_alpha.items() if a > 0.02}:
                    _r = records.get(slot)
                    if _r is None:
                        _want[slot] = (None, 0.0, False)
                        continue
                    if not _r.get("det"):
                        _keep = _frame_containment(_r["bbox"], frm.shape)
                        _edge = (_touches_frame_edge(_r.get("hit_bbox"), frm.shape)
                                 or _touches_frame_edge(_r["bbox"], frm.shape))
                        # Hard cut only when the face has actually left.
                        # A one-frame edge touch during a fast move was
                        # zeroing the paste and showing the original face.
                        if _keep < 0.35 or (_edge and _keep < 0.45):
                            _want[slot] = (None, 0.0, True)
                            continue
                        if _keep < 0.85:
                            _r = dict(_r)
                            # Stay mostly painted. A dip to a low alpha here
                            # is the original face showing through for a frame.
                            _r["alpha"] *= max(0.82, (_keep - 0.35) / 0.50)
                    _want[slot] = (_r, float(_r.get("alpha", 1.0) or 0.0), False)

                _fade_step = 1.0 / max(1.0, float(out_fps) * max(0.05, PASTE_FADE_SEC))
                _paint = {}
                # v11.2.215 (SDOS-215): faces touching another face (a kiss) - the turn rule of 11.2.213 stands aside for them
                _tc_on = bool(int(_E._P.get("turn_contact", 1)))
                if _tc_on:
                    try:
                        for _s_tc in _touching_slots(records):
                            _turn_contact_g[_s_tc] = int(g)
                    except Exception:
                        pass
                _tc_hold = int(round(float(out_fps) * float(_E._P.get("turn_contact_hold", 0.5))))
                for slot, (_r, _target, _hard) in _want.items():
                    _prev = float(_paint_alpha.get(slot, 0.0) or 0.0)
                    if _hard:
                        _a = 0.0
                    elif _target >= _prev:
                        # Upward is instant, per v11.2.1 SolidFace: a face
                        # appearing is never itself a flash of the original.
                        _a = _target
                    else:
                        _a = max(_target, _prev - _fade_step)
                    _paint_alpha[slot] = _a
                    if _a <= 0.02:
                        _held_rec[slot] = None
                        continue
                    # During a fade the current record may be gone entirely
                    # (taper expired). Fall back to the last record that
                    # actually composited, frozen - never extrapolated, so a
                    # fading face cannot drift away from where it really was.
                    _use = _r if _r is not None else _held_rec.get(slot)
                    if _use is None:
                        continue
                    _use = dict(_use)
                    _use["alpha"] = _a
                    # v11.2.213 (SDOS-213): a head turned beyond what the swap can draw gives way to its own face - on top of the
                    # paint's own fade, which is left as it is (the turn's reading is itself smoothed)
                    _tw = float(_use.get("turn_w", 1.0) if _use.get("turn_w", 1.0) is not None else 1.0)
                    # v11.2.215 (SDOS-215): not on a face in contact with another (or that was, under turn_contact_hold s ago): the
                    # 3D-landmark model reads a kissing face 8-15 deg more turned than it is (the other face hides its far side),
                    # so at a real 57-77 deg it read 78-86 and the replacement gave way and came back - the original face showing
                    # in and out through the kiss
                    _touch_now = _tc_on and (int(g) - int(_turn_contact_g.get(slot, -10 ** 9))) <= _tc_hold
                    if bool(int(_E._P.get("turn_fade", 1))) and bool(int(_E._P.get("turn_steady", 1))):
                        _tl_g = _geom_hist.get(slot) or []
                        if _cut_list:
                            _tl_g = [(gg, rr) for (gg, rr) in _tl_g if _shot_lo(g) <= gg < _shot_hi(g)]
                        if _touch_now and _tw < 0.999:
                            _TURN_STATS["contact_kept"] += 1
                        _tw = _turn_gate(slot, g, _tl_g, out_fps, stay=_touch_now)          # v11.2.231
                    elif _tw < 0.999 and _touch_now:
                        _tw = 1.0
                        _TURN_STATS["contact_kept"] += 1
                    if _tw < 0.999:
                        _use["alpha"] = _a * _tw
                        if _use["alpha"] <= 0.02:
                            _TURN_STATS["frames_given_back"] += 1
                            continue
                        _TURN_STATS["frames_partly"] += 1
                    if _r is None:
                        _use["det"] = False
                    _paint[slot] = _use

                _FRONT_NOW.clear()
                try:
                    if bool(_E._P.get("contact_follow", 1)):
                        # v11.2.176: steady front / behind (v11.2.210: decided on the job's own geometry, as before - not
                        # on the carried position of a hidden face)
                        _FRONT_NOW.update(_front_relations(
                            _records_raw(g) if ((_hh_on and int(g) in _HH.over) or (_sh_on and int(g) in _SH.over)) else records, g))
                except Exception as _fe:
                    _FRONT_NOW.clear()
                    logging.debug("front order skipped: %s", _fe)

                def _ahead(sl):
                    return sum(1 for (_a, _b), _lo_front in _FRONT_NOW.items()
                               if (sl == _a and _lo_front) or (sl == _b and not _lo_front))
                order = sorted(_paint.keys(),
                               key=lambda sl: (_ahead(sl), float((_paint[sl]["bbox"][2] - _paint[sl]["bbox"][0]) *
                                                                 (_paint[sl]["bbox"][3] - _paint[sl]["bbox"][1]))))
                any_ok = False
                _pn = set()
                for slot in order:
                    # Whether this face is SEEN or merely held, and whether a
                    # held one is still substantially inside the frame, was
                    # already decided when `_want` was built above - along with
                    # the containment opacity ramp. All that survives here is
                    # the compositing itself.
                    rec = _paint[slot]
                    rivals = _rival_landmarks(records, slot)
                    partners = _partner_info(records, slot)                  # v11.2.210
                    cached = _nearest_aligned(slot, g)
                    if cached is not None:
                        trial, ok = _reuse_one(out, orig, rec, quality,
                                               scene_faces=len(records or ()),
                                               rivals=rivals, cached=cached, partners=partners)
                    else:
                        # Cache miss: _swap_one tries aligned crop, then the
                        # existing legacy paste-back. Do not call legacy twice.
                        _src = rec.get("src")
                        _emb = None
                        if _src is not None:
                            _emb = getattr(_src, "normed_embedding", None)
                            if _emb is None:
                                _emb = getattr(_src, "embedding", None)
                        face = _E.PredictedFace(rec["bbox"], rec["kps"], rec["lmk"], _emb, 0.5)
                        face.predicted = not bool(rec.get("det", True))
                        face._turn_yaw_now = rec.get("turn_yaw")   # v11.2.247: see the note above
                        face._partners = partners
                        face._scene_faces = len(records or ())   # v11.2.246: see mask_ema_free
                        face._hid = bool(rec.get("hid"))
                        trial, ok = _swap_one(out, orig, face, _src, quality,
                                              alpha=rec["alpha"], rivals=rivals)
                    if not ok or trial is None:
                        # A compositing failure is evidence about THIS frame,
                        # not about whether the subject is still there, so it
                        # decays like any other soft suppression rather than
                        # holding the opacity where it was and re-trying at
                        # full strength next frame.
                        _paint_alpha[slot] = max(0.0, float(_paint_alpha.get(slot, 0.0)) - _fade_step)
                        continue
                    out = trial
                    any_ok = True
                    stats["slot_painted"][slot] = stats["slot_painted"].get(slot, 0) + 1
                    stats.setdefault("painted_g", {}).setdefault(slot, set()).add(int(g))   # v11.2.176 (log)
                    _pn.add(slot)
                    # Remember the geometry that actually composited, so if this
                    # slot is suppressed later there is something frozen to fade
                    # out from.
                    _held_rec[slot] = rec

                if not any_ok:
                    stats["swap_skips"] += 1
                    out = frm
                elif k not in swap_keys:
                    stats["frames_filled"] += 1
                # The number that actually answers "did it work": how many
                # OUTPUT frames carry a swapped face. Everything else in this
                # stats block counts work ATTEMPTED - detector probes, swap
                # calls, reuses - and a job can rack up hundreds of those while
                # painting almost nothing, which is exactly the case that kept
                # being reported as "the original face only" and kept being
                # invisible in the log.
                if any_ok:
                    stats["frames_painted"] += 1

                try:
                    _amax = max(_paint_alpha.values()) if _paint_alpha else 0.0
                    if 0.02 < _amax < 0.5:
                        stats["faint_frames"] += 1
                except Exception:
                    pass
                stats["tl"].append(sum(1 << int(_s) for _s in _pn))
                if _skin is not None:                                        # v11.2.205
                    out = _skin.apply(out, frm, records, cut=int(g) in _cut_gs)
                writer_ok = _safe_result_put(out)
                if writer_ok: stats["frames_out"] += 1

                # Drop aligned crops that no later frame can still be nearest
                # to, so peak memory stays a few crops rather than one per
                # swapped frame in the chunk.
                horizon = g - 2 * max(1, skip_n, swap_gap_base)
                for _sl, _h in _aligned_hist.items():
                    if len(_h) > 2:
                        _aligned_hist[_sl] = [e for e in _h if e[0] >= horizon] or _h[-1:]

            # Trim history: keep the last anchor on each side of the boundary so
            # the next chunk's leading frames are still bracketed.
            keep_from = None
            if _pending_tail:
                keep_from = _pending_tail[0][0]
            elif gidx:
                keep_from = gidx[-1]
            if keep_from is not None:
                for slot in _geom_hist:
                    h = _geom_hist[slot]
                    idx = max((i for i, (gi, _r) in enumerate(h) if gi <= keep_from), default=None)
                    trimmed = h[idx:] if idx is not None else h[-1:]
                    # ALWAYS keep the single most recent REAL (det=True) entry
                    # too, however far back it falls, even once everything
                    # else around it has been trimmed away. Without this, a
                    # long run of carried/predicted entries (a subject turned
                    # away for longer than one chunk) leaves the most recent
                    # survivor of the trim above as a CARRIED entry, and the
                    # last real sighting is discarded entirely. The next
                    # chunk's _geom_for_frame then has no "observed" anchor to
                    # measure staleness against, falls through to its
                    # cold-start fallback, and can bracket that stale carried
                    # position against a distant FUTURE real detection -
                    # interpolating confidently across the whole remaining
                    # gap. That is the same reported "ghost face" defect
                    # re-entering through the one boundary the render-time fix
                    # (_geom_for_frame's real_dist check) cannot see across,
                    # because by then the real anchor it depends on is simply
                    # gone. A single retained dict per slot costs nothing.
                    last_real_idx = max(
                        (i for i, (_gi, r) in enumerate(h) if r.get("det")), default=None)
                    if last_real_idx is not None and (
                            not trimmed or h[last_real_idx][0] < trimmed[0][0]):
                        trimmed = [h[last_real_idx]] + trimmed
                    _geom_hist[slot] = trimmed
                for slot in _aligned_hist:
                    _aligned_hist[slot] = (_aligned_hist[slot] or [])[-1:]

            if not writer_ok:
                logging.error("Writer failed mid-job — stopping further chunks")
                break

        stop_io.set()
        try: result_q.put(None, timeout=5)
        except Exception: pass
        try: reader_t.join(timeout=8)
        except Exception: pass
        try: writer_t.join(timeout=60)
        except Exception: pass

        if ex: ex.shutdown(wait=True)
        try:
            if wr is not None: wr.release()
        except Exception: pass
        try: cap.release()
        except Exception: pass

        frame_total = time.time() - t0
        logging.info(f"Frame processing complete in {frame_total:.1f}s — processed {stats['frames_out']} frames; finalizing FFmpeg")

        with _lock:
            if jid in jobs:
                jobs[jid]["eta_seconds"] = None
                _persist_job(jid)
        # IMPORTANT: do not kill FFmpeg here. The writer has finished feeding
        # frames, so closing stdin signals EOF and lets the encoder flush/finalize
        # the MP4. The previous V4 cleanup killed a still-running encoder and then
        # waited on the already-killed process, which surfaced as
        # "FFmpeg encoding failed" even when the frames themselves were valid.
        u(99, "Processing complete · finalizing video…")
        enc_t0 = time.time()
        try:
            if enc_proc.stdin is not None:
                enc_proc.stdin.close()
        except Exception:
            pass
        try:
            enc_rc = enc_proc.wait(timeout=max(60, int(trim_duration_sec * 20)))
        except subprocess.TimeoutExpired:
            try: enc_proc.kill()
            except Exception: pass
            try: enc_proc.wait(timeout=10)
            except Exception: pass
            raise RuntimeError("FFmpeg encoding timed out")
        try:
            if _enc_log is not None:
                _enc_log.close()
        except Exception:
            pass
        try:
            with open(_enc_log_path, "rb") as _ef:
                enc_err = _ef.read()[-4000:].decode("utf-8", "replace")
        except Exception:
            enc_err = ""
        stats["encode_seconds"] = max(0.0, time.time() - enc_t0)
        if enc_rc != 0:
            raise RuntimeError("FFmpeg encoding failed" + (f" (exit={enc_rc}): {enc_err.strip()}" if enc_err.strip() else f" (exit={enc_rc})"))
        if not os.path.isfile(final) or os.path.getsize(final) < 1000:
            raise RuntimeError("Output video invalid or empty")
        try:
            os.remove(_enc_log_path)
        except Exception:
            pass
        try:    # v11.2.176 (log): contact decisions, refusals, and the frames each person was NOT painted on
            _n_out = int(stats.get("frames_out", 0))
            _tk = _tracker if "_tracker" in dir() else None
            logging.info("CONTACT: partly hidden faces kept %d, kept by elimination (2 people) %d, kept apart from the "
                         "de-duplication %d", int(getattr(_tk, "partner_side_n", 0) or 0), int(getattr(_tk, "elim_n", 0) or 0),
                         int(getattr(_tk, "contact_apart_n", 0) or 0))
            logging.info("SPEED: ArcFace passes skipped %d (two people far apart, identity reused; every 3rd call still checked; "
                         "skip stopped after a disagreeing check %d times)", int(_ARC_STATS.get("reused", 0)),
                         int(_ARC_STATS.get("blocked", 0)))
            logging.info("FRONT/BEHIND: decided by identity on %d face-pair frames, by sight on %d, by size (held) on %d; changes %d",
                         _FRONT_STATS["identity"], _FRONT_STATS["seen"], _FRONT_STATS["size"], _FRONT_STATS["changes"])
            # v11.2.210 (SDOS-210): faces in contact
            _ss = _SH.stats
            logging.info("SIDE-HOLD: two faces in side view touching on %d frames; each placed by its own visible pixels (%d face-frames followed, %d moved with the "
                         "partner); the detector's reading was up to %.2f face widths off; handed back %d times, let go at once because the face was elsewhere %d, because it was not seen %d (SDOS-231/232)", _ss["frames"], _ss["flow"], _ss["with_partner"], _ss["max_off"], _ss["handed"], _ss["let_go"], _ss["unseen"])
            logging.info("CONTINUITY: faces that could not be recognised (side view, bent, blurred) kept as the person they were a moment ago %d times (SDOS-231)",
                         int(getattr(_tracker, "cont_n", 0) or 0))
            logging.info("HEAD-FOLLOW: a face the detector lost was followed by its own pixels on %d face-frames (%d times, longest %d frames); "
                         "found again %d times, let go when nothing of it could be followed %d, because it was turning away %d, faults %d; placed from both ends "
                         "of the hole on %d, only from where it was seen again on %d (SDOS-254)",
                         *(_HF.stats[k_] for k_ in ("frames", "runs", "longest", "returned", "lost", "turned", "faults", "joined", "backwards")))
            logging.info("ANGLES: %d looks at a turned picture gave %d better readings of faces, %d of them of somebody not seen at all on the picture as it is; "
                         "%d looks where a lying person was last seen gave %d (SDOS-255)", *(_AS.stats[k_] for k_ in ("passes", "faces", "only", "crops", "crop_faces")))
            logging.info("COVERED: skin that was face a moment ago and had not changed was kept painted on %d of %d pictures of a face, where the face map had lost it (SDOS-255)",
                         _E.KNOWN_STATS["filled"], _E.KNOWN_STATS["frames"])
            logging.info("READINGS: %d folded face outlines replaced by their neighbours', %d readings dropped that jumped off the face and back (SDOS-255)",
                         _CLEAN_STATS["outline"], _CLEAN_STATS["jump"])
            if max_faces == 1:
                logging.info("ONE-PERSON: frames on which no detected face was accepted as them %d; side views kept because they continue the "
                             "head being painted %d; somebody else's face kept from taking their place %d (%d looks of other people known) (SDOS-254)",
                             _ONE_STATS["refused"], _ONE_STATS["side_kept"], _ONE_STATS["partner"], len(_ONE_OTHERS))
            _hs = _HH.stats
            if int(_hs.get("frames", 0)) > 0 or int(_E.SIDE_STATS.get("frames", 0)) > 0:
                logging.info(
                    "TOUCH: a face partly behind another was placed by its own visible part on %d face-frames (%d times: "
                    "found by its reference on %d frames, by its last motion on %d; handed back to the detector %d times, "
                    "let go when nothing of it was left to follow %d, found again elsewhere %d). Side-view pairs: %d "
                    "face-frames painted on their own side of the line between the faces (face map held over from an "
                    "earlier frame %d, landmark outline %d)",
                    int(_hs.get("frames", 0)), int(_hs.get("entered", 0)), int(_hs.get("ref", 0)),
                    int(_hs.get("coast", 0)), int(_hs.get("handed", 0)), int(_hs.get("lost", 0)), int(_hs.get("jumped", 0)),
                    int(_E.SIDE_STATS.get("frames", 0)), int(_E.SIDE_STATS.get("held", 0)), int(_E.SIDE_STATS.get("outline", 0)))
            _ms = _E.MOUTH_STATS
            logging.info("OPEN MOUTH: the person's own open mouth, taken for an object by the occlusion net, was kept as face on %d of %d looks (SDOS-232); "
                         "the mouth-or-object answer changed %d times and was ignored as a one-off %d, the last mouth reused %d frames, a new mouth waited %d (SDOS-241)",
                         _ms["own"], _ms["looks"], int(_ms.get("changed", 0)), int(_ms.get("ignored", 0)),
                         int(_ms.get("held", 0)), int(_ms.get("waiting", 0)))
            _ls = _E.LIMIT_STATS
            logging.info("FACE-EDGE: paint kept on the visible face on %d face-frames (its shape held over from an earlier frame %d, landmark outline %d, errors %d); taken off beside it: "
                         "%.1f%% of the face crop on average (SDOS-234)", _ls["frames"], _ls["held"], _ls["outline"], _ls["err"], 100.0 * _ls["cut"] / max(1, _ls["frames"]))
            _ss = _E.STEADY_STATS
            if int(_ss.get("frames", 0)) or int(_ss.get("shape", 0)):
                logging.info("STEADY: something over the face held its placement still on %d face-frames (mean hold %.2f of the frame before); a side "
                             "view's painted shape eased on %d (mean %.2f); its face map trusted %d times, held over from an earlier frame %d (SDOS-239)",
                             int(_ss.get("frames", 0)), float(_ss.get("w_sum", 0.0)) / max(1, int(_ss.get("frames", 0))),
                             int(_ss.get("shape", 0)), float(_ss.get("shape_w", 0.0)) / max(1, int(_ss.get("shape", 0))),
                             int(_ss.get("trust", 0)), int(_ss.get("held", 0)))
            _es = _E.ERASE_STATS
            logging.info("ERASE: an object at the mouth or chin was taken out of the swap's input (so the lips are drawn behind it, not around "
                         "it) on %d of %d face-frames looked at (mean %.1f%% of the face crop); %.0f ms per face-frame looked at; the paste left it "
                         "alone on %d composited frames (SDOS-214)",
                         int(_es.get("erased", 0)), int(_es.get("frames", 0)),
                         100.0 * float(_es.get("area_sum", 0.0)) / max(1, int(_es.get("erased", 0))),
                         float(_es.get("ms", 0.0)) / max(1, int(_es.get("frames", 0))), int(_es.get("cut", 0)))
            logging.info("TURN: heads read for their turn %d times (past profile %d); frames where a head turned beyond what the "
                         "swap can draw was given back to its own face %d, partly %d (SDOS-213); kept painted as it touched another face %d "
                         "(SDOS-215)", int(_TURN_STATS.get("read", 0)),
                         int(_TURN_STATS.get("past", 0)), int(_TURN_STATS.get("frames_given_back", 0)),
                         int(_TURN_STATS.get("frames_partly", 0)), int(_TURN_STATS.get("contact_kept", 0)))
            _tws = getattr(_E, "TURNWARP_STATS", {}) or {}
            logging.info("TURN-WARP: the swapped face re-projected for a head turned beyond what the swap network draws on %d paintings (mean %.1f deg, most %.1f deg; %d of them cut back to keep the lips inside the paint, %d left as they were because the lips would be cut off, %d with no distinct lips to judge by; %d not touched because the face was touching another) (SDOS-229)",
                         int(_tws.get("warped", 0)), float(_tws.get("deg_sum", 0.0)) / max(1, int(_tws.get("warped", 0))), float(_tws.get("max", 0.0)),
                         int(_tws.get("reduced", 0)), int(_tws.get("dropped", 0)), int(_tws.get("no_lips", 0)), int(_tws.get("contact", 0)))
            logging.info("EYE-GAP: the eyes' distance read on %d far side views (%d crops, %d without a reading); once they change over, the head is past "
                         "profile and the swap fades out (SDOS-259)", _E.EYEGAP_STATS["read"], _E.EYEGAP_STATS["crops"], _E.EYEGAP_STATS["missed"])
            _us = getattr(_E, "UPRIGHT_STATS", {}) or {}
            logging.info("UPRIGHT: faces lying on their side (or in a wide box) looked at on a picture turned upright %d, read from there %d; "
                         "turns read on the upright picture %d (SDOS-215)", int(_us.get("looked", 0)), int(_us.get("refined", 0)),
                         int(_us.get("turn_upright", 0)))
            if getattr(_tk, "person_gender", None):
                logging.info("GENDER: faces refused for a person because they read (or looked) like the other gender %d; "
                             "bound people let go for it %d", int(getattr(_tk, "gender_refused_n", 0) or 0),
                             int(getattr(_tk, "gender_unbound_n", 0) or 0))
            logging.info("ID-WHY refusals per slot: %s", {k: dict(v) for k, v in sorted((getattr(_tk, "why_counts", None) or {}).items())})
            # v11.2.209 (SDOS-209): the identity decisions of this job, in plain words
            try:
                _rfb = int(getattr(_tk, "ref_fallback_n", 0) or 0)
                if _rfb:
                    logging.info("IDENTITY: %d face(s) given to a person by elimination because their Detect picture matched "
                                 "no face, with the other person identified in the same frame", _rfb)
                _vh = int(getattr(_tk, "virgin_held_n", 0) or 0)
                if _vh:
                    logging.info("IDENTITY: %d time(s) a person not found yet was NOT given a face that could have been "
                                 "someone already found (that person was not identified elsewhere in the frame)", _vh)
                # (v11.2.207 counted refusals per person here; that count includes every correct refusal of the OTHER
                # person's face, so it said nothing. What matters: looks at the video where faces were found and none was used.)
                _vr, _dc = int(stats.get("vis_reject_calls", 0) or 0), int(stats.get("detector_calls", 0) or 0)
                if _vr >= 60 and _vr * 10 >= max(1, _dc):
                    logging.warning(
                        "IDENTITY: on %d of %d looks at the video, faces were found but none was close enough to a person's "
                        "Detect picture or first sighting to be sure who it is; those frames stay original (see UNPAINTED "
                        "below). Usual causes: side views or a new scene, or other people on screen.", _vr, _dc)
            except Exception as _ie:
                logging.debug("identity summary skipped: %s", _ie)
            for _s, _gs in sorted((stats.get("painted_g") or {}).items()):
                _miss = [x for x in range(_n_out) if x not in _gs]
                _runs, _a = [], None
                for x in _miss + [None]:
                    if _a is None:
                        _a = _b = x
                    elif x is not None and x == _b + 1:
                        _b = x
                    else:
                        if _a is not None:
                            _runs.append("%d" % _a if _a == _b else "%d-%d" % (_a, _b))
                        _a = _b = x
                logging.info("UNPAINTED person %d: %d frames %s", int(_s) + 1, len(_miss), ", ".join(_runs[:40]) if _runs else "none")
        except Exception as _e:
            logging.debug("contact log skipped: %s", _e)
        stats["processing_seconds"] = max(0.0, time.time() - t0 - stats["encode_seconds"])
        # Keep the final output path explicit before optional encryption/autosave.
        # The previous V4 runtime referenced `res` before assigning it, which
        # caused the otherwise successful job to emit:
        # "local variable 'res' referenced before assignment".
        res = final
        logging.info(
            "Done in %.1fs — frames=%d; FACE PAINTED ON %d/%d FRAMES (%.0f%%); "
            "detector_calls=%d (empty=%d); swap_calls=%d; detector_avg=%.1fms; swap_avg=%.1fms; encode=%.1fs; reused=%d; kps_rejected=%d; det_faces_avg=%.2f max=%d; "
            "det_passes=%d raw_faces=%d embeds=%d (%.2f embeds per raw face%s); "
            "shot_cuts=%d; "
            "REVERTS=%d blind=%d faint=%d vis_rejected_calls=%d occ_cut=%d/%d; "
            "geom_errors=%d; "
            "PER-PERSON painted=%s recorded=%s picker_calls=%d picker_dropped_ref=%d; "
            "weak_kept=%d weak_dropped=%d; ID-GATE %s",
            time.time() - t0, stats["frames_out"],
            stats["frames_painted"], stats["frames_out"],
            100.0 * stats["frames_painted"] / max(1, stats["frames_out"]),
            stats["detector_calls"], stats["det_empty"], stats["swap_calls"],
            (sum(stats["det_times"]) / len(stats["det_times"])) if stats["det_times"] else 0.0,
            (sum(stats["swap_times"]) / len(stats["swap_times"])) if stats["swap_times"] else 0.0,
            stats["encode_seconds"], stats["frames_filled"], stats["kps_rejected"],
            (stats.get("det_faces_sum", 0) / max(1, stats["detector_calls"])),
            stats.get("det_faces_max", 0),
            _DET_COUNTERS["passes"], _DET_COUNTERS["raw_faces"],
            _DET_COUNTERS["embeds"],
            (_DET_COUNTERS["embeds"] / max(1, _DET_COUNTERS["raw_faces"])),
            "" if _DEFER_EMB_ON else " · deferral OFF",
            _CUT_STATS["cuts"],
            stats.get("revert_frames", 0), stats.get("blind_frames", 0),
            stats.get("faint_frames", 0), stats.get("vis_reject_calls", 0),
            _E.OCC_STATS.get("cut_frames", 0), _E.OCC_STATS.get("frames", 0),
            stats.get("record_geom_errors", 0),
            dict(sorted((stats.get("slot_painted") or {}).items())),
            dict(sorted((stats.get("slot_recorded") or {}).items())),
            _PICK_STATS["calls"], _PICK_STATS["dropped_ref"],
            int(stats.get("weak_kept", 0)), int(stats.get("weak_dropped", 0)),
            {k: dict(v) for k, v in sorted(getattr(_tracker, "diag", {}).items())},
        )
        try:
            if stats.get("face_luma_n"):
                logging.info("LIGHT: %d of %d detected faces were dark (mean luma under 45 of 255); mean face luma %.0f",
                             int(stats.get("dark_faces", 0)), int(stats["face_luma_n"]),
                             float(stats["face_luma_sum"]) / max(1, int(stats["face_luma_n"])))
            _on = _E.OCCNET_STATS
            if _E._OCCNET.get("sess") is not None and float(_E._P.get("occ_net", 0.0) or 0.0) > 0.0:
                logging.info("OCCLUSION-NET: something in front of the face was cut on %d of %d face-frames (mean %.1f%% of the face crop; "
                             "away from the mouth: %d pieces, %d held while leaving); %.0f ms per face-frame",
                             int(_on["cut_frames"]), int(_on["frames"]),
                             100.0 * float(_on["cut_area_sum"]) / max(1, int(_on["cut_frames"])),
                             int(_on.get("wide", 0)), int(_on.get("held", 0)),
                             float(_on["ms"]) / max(1, int(_on["frames"])))
            elif float(_E._P.get("occ_net", 0.0) or 0.0) > 0.0:
                logging.info("OCCLUSION-NET: not available on this run (%s)", _E._OCCNET.get("error") or "model not loaded")
            logging.info("SIDE-VIEW: outline mask used on %d face-frames (mean weight %.2f); EATING: the footage's own lips "
                         "shown around an object on %d face-frames (mean weight %.2f)",
                         int(_E.PROFILE_STATS["frames"]),
                         float(_E.PROFILE_STATS["w_sum"]) / max(1, int(_E.PROFILE_STATS["frames"])),
                         int(_E.EAT_STATS["frames"]),
                         float(_E.EAT_STATS["w_sum"]) / max(1, int(_E.EAT_STATS["frames"])))
            if _is_gpen(cfg.get("enhancer")):
                if _GPEN["calls"] or _GPEN.get("skipped"):
                    logging.info("RESTORE: GPEN (fast restore) on %d swapped face crops; %.0f ms each; mean strength %.2f "
                                 "(lowered where the footage is soft); %d crops skipped (footage no sharper than the swap)",
                                 int(_GPEN["calls"]), float(_GPEN["ms"]) / max(1, int(_GPEN["calls"])),
                                 float(_GPEN.get("blend_sum", 0.0)) / max(1, int(_GPEN["calls"])),
                                 int(_GPEN.get("skipped", 0)))
                else:
                    logging.info("RESTORE: GPEN not used on this run (%s)", _GPEN.get("error") or "no swapped faces")
            if _FMK.enabled():
                logging.info("MOTION-KEYS: %d extra swaps for fast motion (%d for travel, %d for change of look) out of %d frames checked; "
                             "peak change per frame %.2f",
                             int(_FMK.extra), int(_FMK.by_move), int(_FMK.by_change), int(_FMK.seen), float(_FMK.peak_change))
            if _skin is not None:
                logging.info(_skin.summary())
            if quality == "Optimized":
                logging.info("SMART-KEYS (Optimized): %d extra swaps because two faces touched, %d because a face was turned "
                             "more than about 40 degrees (every frame is swapped then); one face: %d chunks detected and "
                             "swapped on every frame for a side pose", int(stats.get("contact_keys", 0)),
                             int(stats.get("side_keys", 0)), int(stats.get("side_chunks", 0)))
        except Exception:
            pass
        try:
            logging.info("TIMELINE (2 s per char; . none, a=person 1, b=person 2, #=both): %s",
                         _timeline_strip(stats.get("tl", []), out_fps, len(smap)))
        except Exception:
            pass

        # v11.2.217 (SDOS-217): the 3D look (the app's "3D effect", Ultra only) - a pass over the finished video (depth3d.py).
        # Any failure leaves the video as it was and says so in the job's message.
        _fx3d_note = ""
        try:
            import depth3d as _D3
            _fx3d = _D3.parse_mode(cfg.get("effect_3d"))
            if _fx3d != "none":
                if quality != "Ultra":
                    logging.info("3D: '%s' asked on %s - the 3D effect is offered on Ultra only; not applied", _fx3d, quality)
                    _fx3d_note = " · 3D effect: Ultra only, not applied"
                else:
                    u(99, "Adding the 3D effect…")
                    _out3 = res[:-4] + "_3d.mp4"

                    def _p3(done, total):
                        u(99, "Adding the 3D effect… %d%%" % int(100 * done / max(1, total)))
                    _r3 = _D3.apply_file(res, _out3, _fx3d, cancel=_cxl, progress=_p3,
                                         strength=cfg.get("effect_3d_strength") or "normal",      # v11.2.220
                                         blur=cfg.get("effect_3d_blur") or "light",               # v11.2.221
                                         ai=cfg.get("effect_3d_ai") or False,                     # v11.2.224
                                         motion=cfg.get("effect_3d_motion") or "sway")            # v11.2.226
                    os.replace(_out3, res)
                    logging.info("%s (%.1f s)", _r3["summary"], float(_r3["seconds"]))
                    _fx3d_note = " · 3D: " + {"popout": "pop-out", "depth": "depth motion",
                                              "popout_depth": "pop-out + depth motion", "look": "depth look",
                                              "look_depth": "depth look + motion", "anaglyph": "for red-cyan glasses",
                                              "sbs": "for a 3D screen, side by side", "tb": "for a 3D screen, top and bottom"}.get(_fx3d, _fx3d)
                    # v11.2.224 (SDOS-224): Extra strong / AI scene depth, and whether the AI depth could be used
                    _fx3d_note += (" (extra strong)" if _r3.get("extra") else "") + (" (AI depth)" if _r3.get("ai") else "") + (" (camera orbit)" if _r3.get("orbit") else "")
                    if _r3.get("ai_asked") and not _r3.get("ai"):
                        _fx3d_note += " · ⚠ AI depth not available (%s) - made without it" % str(_r3.get("ai_error") or "?")[:60]
        except Exception as _e3:
            logging.warning("3D effect not applied: %s", _e3)
            _fx3d_note = " · ⚠ 3D effect not applied (%s)" % str(_e3)[:80]

        pw = (cfg.get('password') or "").strip()
        enc_note = ""
        if pw:
            zpath = f"/tmp/result_{jid}.zip"
            try:
                _encrypt_zip(res, pw, zpath)
                try: os.remove(res)
                except: pass
                res = zpath
                enc_note = " · 🔒 encrypted"
            except Exception as e:
                raise RuntimeError(f"Encryption failed: {e}")
        el = int(time.time() - t0)
        m, s = el // 60, el % 60
        # AUTHORITATIVE SERVER SAVE — must succeed before status=done.
        server_path, expires_at = _server_save_result(jid, res)
        # The temporary processing copy is no longer needed; keep the server
        # copy as the canonical result. Android may download it whenever it
        # becomes active again, including after a process/app restart.
        if os.path.abspath(server_path) != os.path.abspath(res):
            try: os.remove(res)
            except Exception: pass
        res = server_path
        save_note = f" · ☁ server saved · expires {time.strftime('%H:%M:%S', time.localtime(expires_at))}" + _fx3d_note
        try:
            # Optional encrypted autosave remains supplementary, never authoritative.
            extra = _auto_save_result(jid, res, password=pw)
            if extra: save_note += extra
        except Exception as e:
            logging.warning("optional auto-save: %s", e)
        # A job that detected faces and swapped NONE of them has not finished,
        # it has failed - and reporting "Done" for it is how a broken swapper
        # model stayed invisible. The output video in that case is the input
        # video, so say so instead of handing back a success message and a
        # swaps= count that only ever counted attempts.
        # Coverage, not attempts, decides whether this job did its job. A run
        # that painted 87 of 451 frames is not a success with a caveat - it is
        # four fifths of a video showing the original face, which is what was
        # reported and what no counter here could previously express.
        _painted = int(stats.get("frames_painted", 0))
        _outn = max(1, int(stats.get("frames_out", 0)))
        _cover = 100.0 * _painted / _outn
        _swapped_none = (int(stats.get("swap_ok", 0)) == 0
                         and int(stats.get("detector_calls", 0)) > 0)
        # Low coverage is NOT by itself a fault. A subject who walks out of
        # frame, or stands behind someone for half the clip, SHOULD leave most
        # frames unpainted - that is the engine working. Warning on coverage
        # alone fired on exactly those cases in the regression suite, and in one
        # of them announced "the detector found nothing" over a clip where the
        # detector found a face in every single probe. A message that can say
        # something false is worse than no message.
        #
        # The unambiguous signal is the detector going blind: it was asked, and
        # it came back empty, on the overwhelming majority of probes. Nothing a
        # subject can legitimately do produces that - if they leave, detection
        # stops being attempted at that cadence.
        _dc0 = int(stats.get("detector_calls", 0))
        _de0 = int(stats.get("det_empty", 0))
        _blind = (not _swapped_none) and _dc0 >= 10 and _de0 >= 0.70 * _dc0
        if _swapped_none:
            # Name the cause instead of just the symptom. The two produce very
            # different numbers and need very different fixes: a detector that
            # never found the face at all, versus a swapper that was handed
            # faces and produced nothing from them.
            _dc = int(stats.get("detector_calls", 0))
            _de = int(stats.get("det_empty", 0))
            if stats.get("swap_error"):
                _why = stats["swap_error"]
            elif _dc and _de >= int(_dc * 0.8):
                _why = (f"the face detector found nothing in {_de} of {_dc} "
                        f"probes, so there was never a face to swap. The most "
                        f"common cause is a video whose frames reach the "
                        f"detector rotated (a portrait phone clip), followed by "
                        f"a face too small or too far from camera.")
            else:
                _why = (f"faces were detected ({_dc - _de} of {_dc} probes) but "
                        f"none was ever confirmed as the locked identity, so no "
                        f"swap was scheduled.")
            _warn = (f"⚠ NO FACES WERE SWAPPED — the output is your original "
                     f"video. {_why}")
        elif _blind:
            logging.error("job %s: the detector found nothing in %d of %d probes; "
                          "face painted on %d/%d frames (%.0f%%)",
                          jid, _de0, _dc0, _painted, _outn, _cover)
        if _swapped_none:
            logging.error("job %s: %s | detector_calls=%d empty=%d "
                          "kps_rejected=%d swap_attempts=%d",
                          jid, _warn, _dc, _de,
                          int(stats.get("kps_rejected", 0)),
                          int(stats.get("swap_calls", 0)))
        # Per-PERSON coverage. "face on 96%" is an OR across people, so one
        # swapped person and one untouched person still reads as a great job.
        # Report each identity on its own, and flag a lopsided result in the
        # message itself, where it is seen the moment the job finishes.
        _slot_txt, _slot_flag = "", ""
        try:
            _sp = stats.get("slot_painted", {}) or {}
            _sr = stats.get("slot_recorded", {}) or {}
            _slots_all = sorted(set(_sp) | set(_sr) | set(smap.keys()))
            if len(_slots_all) >= 2 and _outn > 0:
                # v11.2.252: a person's share was measured against EVERY frame of the video, so
                # somebody who is only in a little of it read as a lopsided result however well they
                # were swapped. Four real jobs were flagged this way - 13 %, 1 %, 8 % and 33 % of the
                # video - and in all four the person was painted on 100, 100, 100 and 99 % of the
                # frames they were actually recorded on. The share of the video is still reported,
                # because it is worth knowing; the WARNING now asks the only question that is a
                # fault: was somebody who was there left unpainted?
                _pcs = {sl: 100.0 * _sp.get(sl, 0) / _outn for sl in _slots_all}
                # capped at 100: painting carries on through a detector gap, so a slot can be
                # painted on more frames than the tracker RECORDED it present, and "105 %" reads
                # like an error rather than "on all of them".
                _seen = {sl: min(100.0, 100.0 * _sp.get(sl, 0) / _sr[sl]) if _sr.get(sl) else None
                         for sl in _slots_all}
                _slot_txt = " · people: " + " · ".join(
                    (f"#{sl + 1} {_pcs[sl]:.0f}% of the video"
                     + (f" ({_seen[sl]:.0f}% of the frames they are in)" if _seen[sl] is not None else ""))
                    for sl in _slots_all)
                _weak = [sl + 1 for sl in _slots_all
                         if _sr.get(sl, 0) >= _LOPSIDED_MIN_SEEN
                         and _seen[sl] is not None and _seen[sl] < _LOPSIDED_MIN_HIT]
                if _weak:
                    _slot_flag = (f" ⚠ person {', '.join(map(str, _weak))} was found in the video but "
                                  f"left unswapped on many of those frames - see the log line "
                                  f"'PER-PERSON' for why")
                    logging.warning(
                        "job %s: LOPSIDED RESULT - %s | recorded(frames the tracker "
                        "thought they were present)=%s painted=%s | picker_calls=%d "
                        "picker_dropped_referenced_face=%d",
                        jid, _slot_txt.strip(" ·"), dict(sorted(_sr.items())),
                        dict(sorted(_sp.items())), _PICK_STATS["calls"],
                        _PICK_STATS["dropped_ref"])
            try:
                _mr = [sl for sl in sorted(smap.keys()) if sl >= len(refs) or refs[sl] is None]
                if _mr and len(smap) >= 2:
                    _slot_flag += (f" ℹ person {', '.join(str(m + 1) for m in _mr)} had no "
                                   f"Detect-frame reference (matched by elimination) - "
                                   f"capture everyone in the Detect frame for a firmer match")
            except Exception:
                pass
        except Exception as _pe:
            logging.debug("per-person summary skipped: %s", _pe)
        with _lock:
            if jid in jobs:
                jobs[jid].update(
                    status='done', result_path=res, server_result_path=res, progress=100, done_at=time.time(), expires_at=expires_at, eta_seconds=None,
                    message=(_warn if _swapped_none else
                             (f"⚠ The face detector came back empty on {_de0} of {_dc0} "
                              f"probes, so the face was painted on only {_painted}/{_outn} "
                              f"frames ({_cover:.0f}%) and the rest show the original. The "
                              f"detector is not seeing the face in this clip — usual causes "
                              f"are a portrait video reaching it rotated, a face too small or "
                              f"far from camera, heavy motion blur, or very low light."
                              f"{save_note}"
                              if _blind else
                              f"Done — {produced} frames · face on {_painted}/{_outn} ({_cover:.0f}%){_slot_txt}{_slot_flag} · swaps={stats['swap_ok']}/{stats['swap_calls']} · detects={stats['detector_calls']} · {ow}×{oh} · {quality} · "
                              f"{f'{m}m {s}s' if m else f'{s}s'} · CPU V4{enc_note}{save_note}"))
                )
        _persist_job(jid, force=True)
        _touch_session_expiry()
    except _CancelledJob:
        try: stop_io.set()
        except Exception: pass
        try:
            if ex: ex.shutdown(wait=False, cancel_futures=True)
        except Exception: pass
        try:
            if result_q is not None: result_q.put(None, timeout=1)
        except Exception: pass
        try: wr.release()
        except Exception: pass
        try: cap.release()
        except Exception: pass
        with _lock:
            if jid in jobs:
                jobs[jid].update(status='cancelled', done_at=time.time(), message="✋ Cancelled")
                _persist_job(jid, force=True)
    except Exception as e:
        logging.exception("JOB CRASH %s", jid)
        try: stop_io.set()
        except Exception: pass
        try:
            if enc_proc is not None:
                if enc_proc.stdin is not None:
                    enc_proc.stdin.close()
                if enc_proc.poll() is None:
                    enc_proc.kill()
                    enc_proc.wait(timeout=10)
        except Exception: pass
        with _lock:
            if jid in jobs:
                jobs[jid].update(status='error', message=str(e)[:90], done_at=time.time())
                _persist_job(jid, force=True)
    finally:
        try: stop_io.set()
        except Exception: pass
        if ex:
            try: ex.shutdown(wait=True)
            except: pass
        for p in list(src_paths.values()) + [vp]:
            try:
                if "inputs" in str(p):
                    continue
                os.remove(p)
            except Exception:
                pass
        with _lock:
            st = (jobs.get(jid) or {}).get("status")
        if st == "done":
            _drop_job_inputs(jid)
        # v11.2.203: the decrypted copies of a resumed job, and this job's painted patch frames, are not kept after it
        shutil.rmtree(Path(tempfile.gettempdir()) / "phoenix_resume" / str(jid), ignore_errors=True)
        for _it in (cfg.get("patches") or []) if isinstance(cfg, dict) else []:
            try:
                _pd = Path(str((_it or {}).get("image") or "")).parent
                if _pd.name and "phoenix_patches" in str(_pd.parent):
                    shutil.rmtree(_pd, ignore_errors=True)
            except Exception:
                pass

def _age(ts):
    a = int(time.time() - ts)
    return f"{a}s ago" if a < 60 else (f"{a//60}m ago" if a < 3600 else f"{a//3600}h ago")


def _eta_str(j):
    try:
        p = int(j.get("progress") or 0)
        if p <= 0 or p >= 100:
            return ""
        eta = j.get("eta_seconds")
        if eta is None:
            return ""
        eta = max(0.0, float(eta))
        m, s = int(eta) // 60, int(eta) % 60
        if m >= 60:
            h, m = divmod(m, 60)
            return f"ETA {h}h {m}m"
        if m:
            return f"ETA {m}m {s}s"
        return f"ETA {s}s"
    except Exception:
        return ""


def _owned_job_ids(session_id=None):
    """Return all Phoenix jobs visible to this private Space UI.

    Gradio session ids change on browser refresh. Jobs therefore must not be
    hidden merely because the browser received a new session id. The session
    id is retained on each job for diagnostics/future multi-user isolation.
    """
    with _lock:
        return list(jobs.keys())


def _hist_html(session_id=None):
    ids = _owned_job_ids(session_id)
    if not ids:
        return '<div class="empty"><p class="emoji">📭</p><p>No jobs yet</p></div>'
    rows = []
    for jid in reversed(ids):
        with _lock:
            if jid not in jobs: continue
            j = jobs[jid].copy()
        s, p, msg, ts = j['status'], j['progress'], j.get('message',''), j.get('created_at', time.time())
        if s == 'done':
            badge = '<span class="bdg bdg-ok">✓ Done</span>'; edge = '#10B981'
        elif s == 'error':
            badge = '<span class="bdg bdg-err">✗ Error</span>'; edge = '#EF4444'
        elif s == 'cancelled':
            badge = '<span class="bdg bdg-err" style="background:#F59E0B">✋ Cancelled</span>'; edge = '#F59E0B'
        else:
            eta = _eta_str(j)
            eta_bit = f" · {eta}" if eta else ""
            badge = f'<span class="bdg bdg-run">⏳ {p}%{eta_bit}</span>'; edge = '#1558B0'
        rows.append(f'<div class="hcard" style="border-left-color:{edge}"><div class="hrow"><code class="hid">{jid}</code>{badge}'
                    f'<span class="hage">{_age(ts)}</span></div><div class="hmsg">{msg}</div></div>')
    return '<div>' + ''.join(rows) + '</div>'

def _get_done_choices(session_id=None):
    ids = _owned_job_ids(session_id)
    with _lock:
        return [jid for jid in ids if jobs.get(jid, {}).get('status') == 'done' and jobs.get(jid, {}).get('result_path')]

def load_result(jid):
    hide = gr.update(visible=False)
    if not jid: return hide, hide, "Select a job"
    with _lock:
        if jid not in jobs: return hide, hide, "Not found"
        j = jobs[jid].copy()
    if j['status'] == 'done':
        rp = j.get('result_path')
        if not rp or not os.path.exists(rp): return hide, hide, "File deleted"
        if rp.endswith('.zip'):
            return hide, gr.update(value=rp, visible=True), j.get('message', 'Ready to download')
        else:
            return (
                gr.update(value=rp, visible=True),
                gr.update(value=rp, visible=True),
                j.get('message', 'Video loaded — use the Download button below')
            )
    return hide, hide, f"{j['status']}"

def _running_job_ids():
    with _lock:
        return [jid for jid, j in jobs.items() if j.get("status") not in ("done", "error", "cancelled")]


def _running_job_choices(session_id=None):
    out = []
    for jid in _owned_job_ids(session_id):
        with _lock:
            j = jobs.get(jid) or {}
        if j.get("status") in ("done", "error", "cancelled"):
            continue
        p = int(j.get("progress", 0))
        msg = (j.get("message") or "")[:40]
        out.append(f"{jid} · {p}% · {msg}")
    return out


def _ids_from_cancel_selection(selected):
    if not selected: return []
    if isinstance(selected, str): selected = [selected]
    ids = []
    for item in selected:
        s = str(item).strip()
        if not s: continue
        jid = s.split("·")[0].strip().split()[0].strip()
        if jid: ids.append(jid)
    return ids


def cancel_running(selected=None, session_id=None):
    want = _ids_from_cancel_selection(selected)
    n = 0
    owned = set(_owned_job_ids(session_id))
    with _lock:
        targets = want if want else list(owned)
        for jid in targets:
            if jid not in owned:
                continue
            j = jobs.get(jid)
            if not j:
                continue
            if j.get("status") not in ("done", "error", "cancelled"):
                j["cancel"] = True
                j["message"] = "Cancel requested…"
                n += 1
    choices = _running_job_choices()
    msg = f"✋ Cancel requested for {n} job(s)" if n else ("No matching running job" if want else "No running job")
    return (msg, _hist_html(), _video_progress_html(), _status_banner_html(), gr.update(choices=choices, value=[]))


def cancel_all_running(): return cancel_running(None)

def delete_now(jid, session_id=None):
    if not jid:
        return "Select a job", _hist_html(session_id), gr.update(choices=_get_done_choices(session_id)), gr.update(visible=False), _video_progress_html()
    owned = set(_owned_job_ids(session_id))
    if jid not in owned:
        return "Job not found", _hist_html(session_id), gr.update(choices=_get_done_choices(session_id)), gr.update(visible=False), _video_progress_html()
    with _lock:
        j = jobs.pop(jid, None)
        _remove_job_snapshot(jid)
        _JOB_PERSIST_LAST.pop(jid, None)
        if j and j.get('result_path'):
            try:
                os.remove(j['result_path'])
            except Exception:
                pass
    return f"Deleted {jid}", _hist_html(session_id), gr.update(choices=_get_done_choices(session_id)), gr.update(visible=False), _video_progress_html()

def clear_history(session_id=None):
    removed = 0
    owned = set(_owned_job_ids(session_id))
    with _lock:
        for k in list(owned):
            j = jobs.get(k)
            if not j:
                continue
            if j['status'] in ('done', 'error', 'cancelled'):
                rp = j.get('result_path')
                if rp:
                    try:
                        os.remove(rp)
                    except Exception:
                        pass
                del jobs[k]
                _remove_job_snapshot(k)
                removed += 1
    return f"Cleared {removed} jobs", _hist_html(session_id), gr.update(choices=_get_done_choices(session_id)), _video_progress_html()

def _pick_focus_job(session_id=None):
    ids = _owned_job_ids(session_id)
    with _lock:
        if not ids: return None, {}
        for jid in reversed(ids):
            j = jobs.get(jid) or {}
            if j.get("status") not in ("done", "error", "cancelled"):
                return jid, j.copy()
        jid = ids[-1]
        return jid, (jobs.get(jid) or {}).copy()


def _status_banner_html(session_id=None):
    jid, j = _pick_focus_job(session_id)
    if not jid:
        return (
            '<div class="stat-banner idle">'
            '<div class="sb-left"><span class="sb-pct">Idle</span>'
            '<span class="sb-msg">No active job</span></div></div>'
        )
    s = j.get("status")
    p = int(j.get("progress", 0))
    msg = (j.get("message") or "").replace("<", "&lt;")
    if len(msg) > 64: msg = msg[:61] + "…"
    if s == "done":
        pct, fill, badge = "100%", "width:100%;background:linear-gradient(90deg,#10B981,#34D399)", "✓ Done"
    elif s == "error":
        pct, fill, badge = "—", "width:100%;background:#EF4444", "✗ Error"
    elif s == "cancelled":
        pct, fill, badge = "—", "width:100%;background:#F59E0B", "✋ Cancelled"
    else:
        eta = _eta_str(j)
        pct = f"{p}%" + (f" · {eta}" if eta else "")
        fill, badge = f"width:{max(p, 3)}%", "Processing"
    return (
        f'<div class="stat-banner">'
        f'<div class="sb-left">'
        f'<span class="sb-pct">{pct}</span>'
        f'<span class="sb-id">{jid}</span>'
        f'<span class="bdg bdg-run">{badge}</span>'
        f'</div>'
        f'<span class="sb-msg">{msg}</span>'
        f'<div class="sb-bar"><div class="sb-fill" style="{fill}"></div></div>'
        f'</div>'
    )


def _video_progress_html(session_id=None):
    jid, j = _pick_focus_job(session_id)
    if not jid:
        return '<div class="vprog idle"><span class="vp-dot"></span> Idle — no jobs</div>'
    s, p, msg = j.get("status"), int(j.get("progress", 0)), (j.get("message") or "").replace("<", "&lt;")
    if len(msg) > 72: msg = msg[:69] + "…"
    if s == "done":
        head = f'<span class="vp-id">{jid}</span><span class="bdg bdg-ok">✓ Done</span>'
        fill = "width:100%;background:linear-gradient(90deg,#10B981,#34D399)"
        pct = "100%"
    elif s == "error":
        head = f'<span class="vp-id">{jid}</span><span class="bdg bdg-err">✗ Error</span>'
        fill = "width:100%;background:#EF4444"
        pct = "ERR"
    elif s == "cancelled":
        head = f'<span class="vp-id">{jid}</span><span class="bdg bdg-err" style="background:#F59E0B">✋ Cancelled</span>'
        fill = "width:100%;background:#F59E0B"
        pct = "STOP"
    else:
        eta = _eta_str(j)
        head = f'<span class="vp-id">{jid}</span><span class="bdg bdg-run">Processing</span>'
        fill = f"width:{max(p, 3)}%"
        pct = f"{p}%" + (f" · {eta}" if eta else "")
    return (
        f'<div class="vprog"><div class="vp-head">{head}</div>'
        f'<div class="vp-pct">{pct}</div>'
        f'<div class="vprog-bar"><div class="vprog-fill" style="{fill}"></div></div>'
        f'<div class="vp-msg">{msg}</div></div>'
    )


SESSION_ROOT = Path("/tmp/swamitech_sessions")
_SESSION_TTL_SEC = 86400

def _safe_session_id(request=None) -> str:
    """Isolate users by Gradio session_hash when available."""
    import re as _re
    sid = None
    if request is not None:
        sid = getattr(request, "session_hash", None) or getattr(request, "session_id", None)
    if not sid:
        sid = "anon"
    return _re.sub(r"[^A-Za-z0-9_-]", "_", str(sid))[:80]


def _session_dir(request=None) -> Path:
    path = SESSION_ROOT / _safe_session_id(request)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


def _session_json(request=None) -> Path:
    return _session_dir(request) / "session.json"


def _touch_session_expiry(request=None, extra=None):
    data = {}
    sj = _session_json(request)
    try:
        if sj.is_file():
            import json
            with open(sj, "r") as f:
                data = json.load(f)
    except Exception:
        data = {}
    if extra:
        data.update(extra)
    data["expires_at"] = time.time() + _SESSION_TTL_SEC
    data["saved_at"] = time.time()
    try:
        import json
        with open(sj, "w") as f:
            json.dump(data, f)
    except Exception as e:
        logging.warning("session save failed: %s", e)


def _save_ui_session(vid, s1, s2, s3, s4, settings: dict, request=None):
    try:
        import json
        session_dir = _session_dir(request)
        media = {}
        if vid is not None and isinstance(vid, str) and os.path.isfile(vid):
            dest = str(session_dir / "target_video.mp4")
            # v11.2.253: the upload does not change while the job runs, so a hard link on the
            # same filesystem keeps session recovery working without copying a file that can be
            # several GB. copy2 stays as the fallback (another filesystem, or a link refused).
            try:
                if os.path.exists(dest):
                    os.remove(dest)
                os.link(vid, dest)
            except OSError:
                shutil.copy2(vid, dest)
            media["video"] = dest
        for i, im in enumerate([s1, s2, s3, s4]):
            if im is None:
                continue
            dest = str(session_dir / f"face_{i}.jpg")
            try:
                if isinstance(im, str) and os.path.isfile(im):
                    try:                                  # v11.2.253: as for the video above
                        if os.path.exists(dest):
                            os.remove(dest)
                        os.link(im, dest)
                    except OSError:
                        shutil.copy2(im, dest)
                else:
                    arr = im
                    if isinstance(arr, np.ndarray):
                        if arr.dtype != np.uint8:
                            arr = np.clip(arr, 0, 255).astype(np.uint8)
                        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if (arr.ndim == 3 and arr.shape[2] == 3) else arr
                        cv2.imwrite(dest, bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                media[f"face_{i}"] = dest
            except Exception as e:
                logging.warning("session face %s save failed: %s", i, e)
        payload = {
            "settings": settings,
            "media": media,
            "saved_at": time.time(),
            "expires_at": time.time() + _SESSION_TTL_SEC,
            "session_id": _safe_session_id(request),
        }
        with open(_session_json(request), "w") as f:
            json.dump(payload, f)
    except Exception as e:
        logging.warning("_save_ui_session: %s", e)


def _load_ui_session(request=None):
    import json
    empty = (None, None, None, None, None, {})
    try:
        sj = _session_json(request)
        if not sj.is_file():
            return empty
        with open(sj, "r") as f:
            data = json.load(f)
        if time.time() > float(data.get("expires_at") or 0):
            # Expired — delete session media (audit NSDOS-016)
            try:
                shutil.rmtree(_session_dir(request), ignore_errors=True)
            except Exception:
                pass
            return empty
        media = data.get("media") or {}
        settings = data.get("settings") or {}
        vid = media.get("video") if media.get("video") and os.path.isfile(media["video"]) else None
        faces = []
        for i in range(4):
            pth = media.get(f"face_{i}")
            if pth and os.path.isfile(pth):
                img = cv2.imread(pth)
                faces.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else None)
            else:
                faces.append(None)
        return vid, faces[0], faces[1], faces[2], faces[3], settings
    except Exception as e:
        logging.warning("_load_ui_session: %s", e)
        return empty


def _parse_device_mode(mode):
    s = (mode or "").lower()
    return "cpu" if ("cpu only" in s or s.strip() == "cpu") else "gpu"


def submit_video(s1, s2, s3, s4, vid, secs, fps, res, quality, enhancer, swap_n, det_n, det_int, password, refs, trim_start, trim_end, face_mode, enhance_scope, device_mode, face_enhance=False, request: gr.Request = None, smooth_motion: str = "Fast (blend)", patches=None, skin_tone=None, person_gender=None, effect_3d=None, effect_3d_strength=None, effect_3d_blur=None, effect_3d_ai=None, effect_3d_motion=None):
    if vid is None:
        return "❌ Upload a target video", _hist_html(), gr.update(choices=_get_done_choices()), _video_progress_html(), _device_status_text()
    if s1 is None and s2 is None and s3 is None and s4 is None:
        return "❌ Upload at least one replacement face", _hist_html(), gr.update(choices=_get_done_choices()), _video_progress_html(), _device_status_text()

    faces_bgr = [_as_bgr_image(im) for im in (s1, s2, s3, s4)]
    n_src = sum(im is not None for im in faces_bgr)
    parsed_faces = _parse_face_mode(face_mode)
    if n_src >= 2:
        face_mode = "2 faces" if n_src == 2 else "Multiple faces"
        logging.info("slots from photos: %d replacements → %s (dropdown was %s)", n_src, face_mode, parsed_faces)
    if not face_mode:
        face_mode = "2 faces"

    pref = _parse_device_mode(device_mode)
    _device_pref[0] = pref
    want_gpu = pref == "gpu"
    use_gpu = _gpu_worth_trying(want_gpu)

    if not use_gpu:
        try: MODELS.get(prefer_gpu=False)
        except Exception as e:
            return f"❌ Model load failed: {e}", _hist_html(), gr.update(choices=_get_done_choices()), _video_progress_html(), _device_status_text()

    jid = str(uuid.uuid4())[:8].upper()
    src_paths = {}
    for idx, im in enumerate(faces_bgr):
        if im is not None:
            p = f"/tmp/src_{jid}_{idx}.jpg"
            cv2.imwrite(p, im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            src_paths[idx] = p
            logging.info("saved replacement slot %s → %s %s", idx + 1, p, im.shape)
    vp = f"/tmp/vid_{jid}.mp4"
    shutil.copy(vid, vp)
    sid = _safe_session_id(request)
    with _lock:
        jobs[jid] = dict(
            status='processing', progress=0, message='Queued…',
            result_path=None, created_at=time.time(), cancel=False, eta_seconds=None,
            session_id=sid,
        )
    _persist_job(jid)
    scope = "all" if enhance_scope and str(enhance_scope).lower().startswith("all") else (
        "all" if not enhance_scope else "primary"
    )
    if isinstance(face_enhance, str):
        face_enhance = face_enhance.strip().lower() in ("1", "true", "on", "yes", "gfpgan")
    if face_enhance:
        enhancer = "GFPGAN"
        scope = "all"
        logging.info("face enhancer ON — GFPGAN on the swapped face only")
    cfg = dict(max_seconds=int(secs), fps=int(fps), resolution=res or "720p (HD)", quality=quality or "Ultra",
               enhancer=enhancer or "Cinematic (clarity + smooth)",
               enhance_scope=scope,
               refs=refs or [], swap_n=swap_n or "1", det_n=det_n or "1", det_int=det_int or 1,
               password=(password or "").strip(),
               trim_start=float(trim_start or 0),
               trim_end=float(trim_end or 100),
               face_mode=face_mode or "2 faces",
               device_mode=pref,
               use_gpu=use_gpu,
               smooth_motion=(smooth_motion or "Fast (blend)"),
               patches=patches or None,
               skin_tone=skin_tone or None,                      # v11.2.205 (SDOS-205)
               person_gender=_parse_person_gender(person_gender) if person_gender is not None else None,   # v11.2.212 (SDOS-212)
               effect_3d=(str(effect_3d) if effect_3d not in (None, "") else None),                         # v11.2.217 (SDOS-217)
               effect_3d_strength=(str(effect_3d_strength) if effect_3d_strength not in (None, "") else None),   # v11.2.220
               effect_3d_blur=(str(effect_3d_blur) if effect_3d_blur not in (None, "") else None),   # v11.2.221
               effect_3d_ai=(str(effect_3d_ai) if effect_3d_ai not in (None, "") else None),         # v11.2.224
               effect_3d_motion=(str(effect_3d_motion) if effect_3d_motion not in (None, "") else None))   # v11.2.226

    try:
        _save_ui_session(
            vid, s1, s2, s3, s4,
            dict(
                secs=int(secs), fps=int(fps), res=res, quality=quality,
                enhancer=enhancer or "Cinematic (clarity + smooth)", swap_n=str(swap_n or "1"), det_n=str(det_n or "1"),
                det_int=str(det_int or 1), face_mode=face_mode or "2 faces",
                enhance_scope=enhance_scope or "All faces",
                device_mode=device_mode or "CPU only",
                trim_start=float(trim_start or 0), trim_end=float(trim_end or 100),
            ),
            request=request,
        )
    except Exception as e:
        logging.warning(f"session persist: {e}")

    _keep_job_inputs(jid, src_paths, vp, cfg)
    if use_gpu and HAS_SPACES and _is_zerogpu_space():
        try:
            _run_job_on_gpu(jid, src_paths, vp, cfg)
            _gpu_try_cached[0] = True
            with _lock: j = jobs.get(jid, {})
            msg = j.get("message") or f"✓ Job {jid} finished on GPU"
            st = j.get("status", "done")
            return (
                f"{'✓' if st == 'done' else '✗'} {msg}",
                _hist_html(),
                gr.update(choices=_get_done_choices()),
                _video_progress_html(),
                _device_status_text(),
            )
        except Exception as e:
            err = str(e)
            if any(x in err.lower() for x in ("not supported", "no gpu", "cpu only", "not a zero")):
                _gpu_try_cached[0] = False
            cfg = dict(cfg)
            cfg["use_gpu"] = False
            with _lock:
                if jid in jobs:
                    jobs[jid].update(status="processing", message=f"GPU failed — continuing on CPU…", progress=1)
            VIDEO_EXECUTOR.submit(_run_job_body, jid, src_paths, vp, cfg)
            return (
                f"✓ Job {jid} on CPU · {face_mode}",
                _hist_html(),
                gr.update(choices=_get_done_choices()),
                _video_progress_html(),
                _device_status_text(),
            )

    VIDEO_EXECUTOR.submit(_run_job_body, jid, src_paths, vp, cfg)
    dev = "GPU" if use_gpu else "CPU"
    return (
        f"✓ Job {jid} started · {face_mode} · enhance={scope} · device={dev}",
        _hist_html(),
        gr.update(choices=_get_done_choices()),
        _video_progress_html(),
        _device_status_text(),
    )


if HAS_SPACES:
    @_spaces.GPU(duration=600)
    def _run_job_on_gpu(jid, src_paths, vp, cfg):
        cfg = dict(cfg)
        cfg["use_gpu"] = True
        return _run_job_body(jid, src_paths, vp, cfg)
else:
    def _run_job_on_gpu(jid, src_paths, vp, cfg):
        return _run_job_body(jid, src_paths, vp, cfg)


def _start_saved_jobs():
    for jid in list(_RESUME):
        spec = _resume_spec(jid)
        if not spec:
            continue
        src_paths, vp, cfg = spec
        cfg = dict(cfg)
        cfg["use_gpu"] = False
        logging.info("RESUMED job %s started again from the saved video", jid)
        VIDEO_EXECUTOR.submit(_run_job_body, jid, src_paths, vp, cfg)


threading.Thread(target=_start_saved_jobs, daemon=True).start()
