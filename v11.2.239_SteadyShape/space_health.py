"""v11.2.223 (SDOS-223): the Space's own memory and disk, for the app and the log, and a disk guard.

A job "not visible now" on the app means the Space restarted and forgot it (a free Space has no persistent disk). Hugging Face
restarts a Space that runs out of memory (16 GB on the free CPU tier) or of disk (its temporary storage, about 50 GB); once it is
running again its own error message is gone. So the Space now reports, in every job-status reply, how much memory and disk it is
using; the app keeps the last reading and shows it on a card whose job was lost ("last seen: memory 15.2 of 16 GB ..."). Each job's
log also ends with its peak memory and its lowest free disk.

The disk guard: when free disk falls under LOW_DISK_GB, uploads (the videos and faces the app sends) older than 2 hours and not
in use by a running job, and finished results older than 3 hours, are deleted - oldest first - until it is over LOW_DISK_GB + 5 GB
again. Normally uploads stay 24 hours and results 12 hours (config.py), and nothing changes."""
import logging
import os
import shutil
import threading
import time

LOW_DISK_GB = 10.0
_CACHE = {"t": 0.0, "v": None}
_PEAK = {}             # job id -> {"mem_mb": peak, "disk_gb": lowest free, "t0": start}
_LOCK = threading.Lock()


def _read(p):
    try:
        with open(p) as f:
            return f.read().strip()
    except Exception:
        return None


def memory():
    """(used_mb, limit_mb or None): the container's (cgroup v2, then v1), else the machine's."""
    used, lim = _read("/sys/fs/cgroup/memory.current"), _read("/sys/fs/cgroup/memory.max")
    if used is None:
        used, lim = _read("/sys/fs/cgroup/memory/memory.usage_in_bytes"), _read("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    try:
        u = int(used) / 1048576.0 if used is not None else None
    except Exception:
        u = None
    try:
        l = int(lim) / 1048576.0 if lim not in (None, "max") else None
        if l is not None and l > 1e7:            # (no limit set: a huge number)
            l = None
    except Exception:
        l = None
    if u is None or l is None:
        mt = ma = None
        for line in (_read("/proc/meminfo") or "").splitlines():
            if line.startswith("MemTotal:"):
                mt = int(line.split()[1]) / 1024.0
            elif line.startswith("MemAvailable:"):
                ma = int(line.split()[1]) / 1024.0
        if u is None and mt is not None and ma is not None:
            u = mt - ma
        if l is None:
            l = mt
    return u, l


def disk(path="/tmp"):
    """(free_gb, total_gb) of the disk the jobs write to."""
    try:
        d = shutil.disk_usage(path)
        return d.free / 1073741824.0, d.total / 1073741824.0
    except Exception:
        return None, None


def snapshot():
    """{mem_used_mb, mem_limit_mb, disk_free_gb, disk_total_gb} - cached 2 s (the status endpoint is asked often)."""
    now = time.time()
    if _CACHE["v"] is not None and now - _CACHE["t"] < 2.0:
        return dict(_CACHE["v"])
    u, l = memory()
    f, t = disk()
    v = {"mem_used_mb": None if u is None else int(u), "mem_limit_mb": None if l is None else int(l),
         "disk_free_gb": None if f is None else round(f, 1), "disk_total_gb": None if t is None else round(t, 1)}
    _CACHE.update(t=now, v=v)
    return dict(v)


def _fold(p, s):
    if s.get("mem_used_mb") is not None:
        p["mem_mb"] = max(p["mem_mb"], float(s["mem_used_mb"]))
    if s.get("disk_free_gb") is not None:
        p["disk_gb"] = s["disk_free_gb"] if p["disk_gb"] is None else min(p["disk_gb"], s["disk_free_gb"])


def job_started(jid):
    p = {"mem_mb": 0.0, "disk_gb": None, "t0": time.time()}
    try:
        _fold(p, snapshot())
    except Exception:
        pass
    with _LOCK:
        _PEAK[jid] = p


def job_finished(jid):
    """The job's peak memory and lowest free disk, as a log line; forgotten afterwards."""
    with _LOCK:
        p = _PEAK.pop(jid, None)
    if not p:
        return ""
    s = snapshot()
    _fold(p, s)
    return ("RESOURCES: peak memory %.1f GB%s; lowest free disk %s GB%s (SDOS-223)" % (
        p["mem_mb"] / 1024.0, "" if not s.get("mem_limit_mb") else " of %.1f GB" % (s["mem_limit_mb"] / 1024.0),
        "?" if p["disk_gb"] is None else "%.1f" % p["disk_gb"],
        "" if not s.get("disk_total_gb") else " of %.0f GB" % s["disk_total_gb"]))


def _free_disk(in_use, upload_dirs, result_dirs):
    """Oldest first: uploads over 2 h old not in use, then results over 3 h old, until LOW_DISK_GB + 5 GB are free."""
    now = time.time()
    target = LOW_DISK_GB + 5.0
    cands = []
    for root, age in [(d, 2 * 3600) for d in upload_dirs] + [(d, 3 * 3600) for d in result_dirs]:
        try:
            for dirpath, _dn, files in os.walk(root):
                for fn in files:
                    fp = os.path.join(dirpath, fn)
                    try:
                        st = os.stat(fp)
                    except Exception:
                        continue
                    if now - st.st_mtime > age and os.path.realpath(fp) not in in_use:
                        cands.append((st.st_mtime, fp, st.st_size))
        except Exception:
            pass
    freed = 0
    for _mt, fp, sz in sorted(cands):
        f, _t = disk()
        if f is not None and f >= target:
            break
        try:
            os.remove(fp)
            freed += sz
        except Exception:
            pass
    if freed:
        logging.warning("DISK GUARD: free disk was under %.0f GB - deleted %.1f GB of old uploads / results (now %.1f GB free)",
                        LOW_DISK_GB, freed / 1073741824.0, disk()[0] or -1)
    return freed


def start(running_inputs, upload_dirs, result_dirs, every=5.0):
    """The sampler: every few seconds the running jobs' peak memory / lowest free disk, and the disk guard.
    running_inputs() -> (running job ids, set of input file paths in use)."""
    def loop():
        last_guard = 0.0
        while True:
            try:
                u, _l = memory()
                f, _t = disk()
                ids, in_use = running_inputs()
                with _LOCK:
                    for jid in ids:
                        p = _PEAK.get(jid)          # created by job_started; never re-created after job_finished
                        if p is None:
                            continue
                        if u is not None:
                            p["mem_mb"] = max(p["mem_mb"], u)
                        if f is not None:
                            p["disk_gb"] = f if p["disk_gb"] is None else min(p["disk_gb"], f)
                if f is not None and f < LOW_DISK_GB and time.time() - last_guard > 60:
                    last_guard = time.time()
                    _free_disk({os.path.realpath(x) for x in in_use}, upload_dirs, result_dirs)
            except Exception as e:
                logging.debug("space health sampler: %s", e)
            time.sleep(every)
    t = threading.Thread(target=loop, daemon=True, name="space-health")
    t.start()
    return t
