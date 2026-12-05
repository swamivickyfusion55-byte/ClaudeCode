import sys, os, time, tempfile
sys.path.insert(0, "/home/user/ClaudeCode/v11.2.223_SpaceHealth")
import space_health as H
def check(n, ok, x=None): print(("PASS " if ok else "FAIL ") + n + ("  [%s]" % (x,) if x is not None else ""))
s = H.snapshot()
check("snapshot: memory used and limit, disk free and total", all(s.get(k) is not None for k in ("mem_used_mb", "mem_limit_mb", "disk_free_gb", "disk_total_gb")), s)
check("snapshot is cached (2 s)", H.snapshot() == s)
H.job_started("J1")
with H._LOCK: H._PEAK["J1"].update(mem_mb=15565.0, disk_gb=7.25)
line = H.job_finished("J1")
check("the job's log line: peak memory and lowest free disk", "peak memory 15.2 GB" in line and "lowest free disk 7.2" in line, line)
check("a job finished twice / never started: no line", H.job_finished("J1") == "" and H.job_finished("nope") == "")
# the disk guard: pretend free disk is low, with old and new files, one of them in use
root = tempfile.mkdtemp(); up = os.path.join(root, "gradio"); res = os.path.join(root, "results"); os.makedirs(up); os.makedirs(res)
def mk(p, age_h, size=1024):
    with open(p, "wb") as f: f.write(b"x" * size)
    t = time.time() - age_h * 3600; os.utime(p, (t, t)); return p
old_up = mk(os.path.join(up, "old.mp4"), 5); new_up = mk(os.path.join(up, "new.mp4"), 1); used_up = mk(os.path.join(up, "used.mp4"), 9)
old_res = mk(os.path.join(res, "r_old.mp4"), 4); new_res = mk(os.path.join(res, "r_new.mp4"), 2)
calls = {"n": 0}
real_disk = H.disk
def fake_disk(path="/tmp"):
    calls["n"] += 1
    return (1.0, 50.0)                      # always low: everything allowed goes
H.disk = fake_disk
freed = H._free_disk({os.path.realpath(used_up)}, [up], [res])
H.disk = real_disk
check("guard deletes: uploads over 2 h (not in use), results over 3 h", not os.path.exists(old_up) and not os.path.exists(old_res), freed)
check("guard keeps: an upload in use by a running job, an upload under 2 h, a result under 3 h",
      os.path.exists(used_up) and os.path.exists(new_up) and os.path.exists(new_res))
# stops as soon as enough is free
old2 = mk(os.path.join(up, "a.mp4"), 6); old3 = mk(os.path.join(up, "b.mp4"), 7)
seq = iter([(1.0, 50.0), (40.0, 50.0), (40.0, 50.0), (40.0, 50.0)])
H.disk = lambda path="/tmp": next(seq)
H._free_disk({os.path.realpath(used_up)}, [up], [res]); H.disk = real_disk
check("guard stops once LOW_DISK_GB + 5 GB are free (oldest first)", not os.path.exists(old3) and os.path.exists(old2))
# the sampler: peak per running job
H._PEAK.clear()
H.job_started("J2")          # the real order: the job registers itself, then the sampler updates it
H.start(lambda: (["J2"], set()), [up], [res], every=0.2); time.sleep(0.7)
with H._LOCK: p = dict(H._PEAK.get("J2", {}))
check("sampler records the running job's memory and free disk", p.get("mem_mb", 0) > 0 and p.get("disk_gb") is not None, p)
# 223 fix: the sampler never re-creates a job after job_finished (no slow leak), and the line is real without the sampler
H.job_finished("J2"); time.sleep(0.4)
with H._LOCK: gone = "J2" not in H._PEAK
check("a finished job is not re-created by the sampler", gone)
H.job_started("J3"); ln = H.job_finished("J3")
check("the RESOURCES line has real numbers even without a sampler pass", "peak memory 0.0" not in ln and "free disk ?" not in ln, ln)
