"""e2e.py VIDEO FACE_A FACE_B OUT.mp4: one whole job against a RUNNING Space (http://127.0.0.1:7860), as the app does it: resumable upload in pieces (one piece sent twice, as after a lost
connection), face detection, submit through the Gradio HTTP call, the same submit again (must not start a second job), status without a session, download in two ranges."""
import sys, os, json, time, uuid, hashlib, urllib.request as U
B = "http://127.0.0.1:7860"; V, FA, FB, OUT = sys.argv[1:5]; op = U.build_opener(U.ProxyHandler({})); fails = 0
def check(n, ok, i=None):
    global fails; print(("PASS " if ok else "FAIL ") + n + ("  [%s]" % (i,) if i is not None else ""), flush=True); fails += (not ok)
def req(m, p, body=None, hd=None, raw=False):
    h = dict(hd or {}); d = body
    if isinstance(body, (dict, list)): d = json.dumps(body).encode(); h["Content-Type"] = "application/json"
    try: r = op.open(U.Request(B + p, data=d, headers=h, method=m), timeout=300); b = r.read(); return r.status, (b if raw else json.loads(b)), r.headers
    except U.HTTPError as e: return e.code, e.read()[:300], e.headers
def upload(f):
    b = open(f, "rb").read(); s, j, _ = req("POST", "/phoenix/upload/init", {"name": os.path.basename(f), "size": len(b), "token": "tst_" + uuid.uuid4().hex, "sha256": hashlib.sha256(b).hexdigest()}); i = j.get("upload_id") or j.get("id"); n = max(1, len(b) // 3 + 1); o = 0; k = 0
    while o < len(b):
        s, r, _ = req("PUT", "/phoenix/upload/" + i, b[o:o + n], {"Upload-Offset": str(o)}); k += 1
        if k == 1: s2, r2, _ = req("PUT", "/phoenix/upload/" + i, b[:n], {"Upload-Offset": "0"})                  # the same piece again
        s, r, _ = req("GET", "/phoenix/upload/" + i); o = int(r.get("offset", r.get("received", len(b))))
        if k > 12: break
    return r
def call(api, data):
    s, j, _ = req("POST", "/call/" + api, {"data": data}); t = req("GET", "/call/%s/%s" % (api, j["event_id"]), raw=True)[1].decode(); L = [x[6:] for x in t.splitlines() if x.startswith("data: ")]; return json.loads(L[-1])
fd = lambda p: {"path": p, "meta": {"_type": "gradio.FileData"}}
r = upload(V); vp = r.get("path"); check("video uploaded in pieces, one piece sent twice", bool(vp), {k: r[k] for k in r if k in ("size", "offset", "complete", "done")}); fa, fb = upload(FA)["path"], upload(FB)["path"]
d = call("phoenix_detect_video_frame", [fd(vp), 0]); n = sum(1 for x in d[2:6] if x); check("detect: both people found", n >= 2, str(d[1])[:120])
st = {"client_token": "job_" + uuid.uuid4().hex, "quality": "Ultra", "fps": 30, "resolution": "720p (HD)", "enhancer": "GPEN (fast restore)", "effect_3d": "look", "trim_start": 0, "trim_end": 0}
data = [fd(vp), fd(fa), fd(fb), None, None, json.dumps(st)]; a = call("phoenix_submit_video", data)[0]; a = json.loads(a) if isinstance(a, str) else a; jid = a.get("job_id") or a.get("id"); check("job accepted", bool(jid), {k: a[k] for k in list(a)[:6]})
b = call("phoenix_submit_video", data)[0]; b = json.loads(b) if isinstance(b, str) else b; check("the same submit again gives the same job", (b.get("job_id") or b.get("id")) == jid); check("the Space says it is busy", req("GET", "/phoenix/busy")[1].get("busy") is True)
t0 = time.time(); last = ""
while time.time() - t0 < 560:
    s, j, _ = req("GET", "/phoenix/status/" + jid)
    if j.get("status") not in ("processing", "queued", "running", "pending"): break
    time.sleep(3)
check("job finished", j.get("status") in ("done", "completed"), "%s in %.0f s: %s" % (j.get("status"), time.time() - t0, str(j.get("message"))[:110])); check("status carries memory and disk", any("mem" in k or "health" in k for k in j), [k for k in j if "mem" in k or "health" in k or "space" in k])
s1, p1, h1 = req("GET", "/phoenix/download/" + jid, hd={"Range": "bytes=0-49999"}, raw=True); tot = int(h1.get("Content-Range", "/0").split("/")[1]); s2, p2, _ = req("GET", "/phoenix/download/" + jid, hd={"Range": "bytes=50000-"}, raw=True); open(OUT, "wb").write(p1 + p2); check("result downloaded in two parts", s1 == 206 and len(p1) + len(p2) == tot, "%d bytes" % tot); check("the Space is free again", req("GET", "/phoenix/busy")[1].get("busy") is False)
print("%d failed" % fails)
