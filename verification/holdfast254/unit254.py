"""unit254.py PACK [OLDPACK]: the one-person slot and the head follower (SDOS-254), without any model."""
import sys, os, types
g = types.ModuleType("gradio"); g.Request = type("Request", (), {}); g.update = lambda **k: k; g.Error = Exception; sys.modules["gradio"] = g
h = types.ModuleType("huggingface_hub"); h.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = h
os.environ.setdefault("PHOENIX_PERSISTENT_OUTPUT_DIR", "/tmp/claude-0/hf_o"); os.environ.setdefault("PHOENIX_PERSISTENT_JOB_STATE_DIR", "/tmp/claude-0/hf_j")
sys.path.insert(0, sys.argv[1])
import numpy as np, cv2, core_pipeline as cp, config
bad = 0
def ok(name, v):
    global bad; bad += (not v); print(("ok    " if v else "FAIL  ") + name)
ver = tuple(int(x) for x in config.VERSION.lstrip("v").split(".")); ok("version is 11.2.254 or later", ver >= (11, 2, 254))
# --- one replacement in slot 2
ref = np.ones(512, np.float32) / 22.6; F = object()
c, m = cp._lone_slot_first({"refs": [None, ref, None, None], "person_gender": [None, 1, None, None], "skin_tone": [0, 0.5, 0, 0]}, {1: F})
ok("lone slot 2 becomes slot 1", list(m) == [0] and m[0] is F)
ok("its Detect picture, gender and skin tone move with it", c["refs"][0] is ref and c["person_gender"][0] == 1 and c["skin_tone"][0] == 0.5)
c, m = cp._lone_slot_first({"refs": [], "skin_tone": '{"3": 0.4}'}, {2: F}); ok("no picture and text settings survive", list(m) == [0] and abs(c["skin_tone"][0] - 0.4) < 1e-6)
c0 = {"refs": [None, ref]}; cp._lone_slot_first(c0, {1: F}); ok("the caller's own settings are not changed", c0["refs"][0] is None)
# --- a side view that continues the head being painted
def face(x, side, emb, w=100):
    f = types.SimpleNamespace(); f.bbox = np.float32([x, 100, x + w, 230]); s = side
    f.kps = np.float32([[x + 40, 140], [x + 65, 140], [x + 52 + 25 * s, 165], [x + 45, 195], [x + 65, 195]]); f.normed_embedding = emb; f.det_score = 0.8; return f
e1 = np.zeros(512, np.float32); e1[0] = 1.0
def emb(sim): v = np.zeros(512, np.float32); v[0] = sim; v[1] = np.sqrt(1 - sim * sim); return v
last = face(200, 1.0, e1); P = lambda fs, k=last.kps: cp._pairs_for_frame(fs, {0: F}, [e1], max_faces=1, prev_bbox=last.bbox, locked_emb=e1, prev_kps=k)
same = face(204, 1.0, emb(0.12)); ok("side view, same head, similarity 0.12: kept", len(P([same])) == 1)
ok("...the partner's face, looking the other way, is not taken", P([face(215, -1.0, emb(0.12))]) == [])
ok("...a stranger (0.00) is not taken", P([face(204, 1.0, emb(0.0))]) == [])
ok("...a frontal face at 0.12 is not taken", P([face(204, 0.0, emb(0.12))]) == [])
ok("...somewhere else is not taken", P([face(420, 1.0, emb(0.12))]) == [])
ok("...after a longer gap (no last pose) it is not taken", P([same], None) == [])
far = face(420, 0.0, emb(0.7)); r = P([same, far]); ok("the person clearly recognised elsewhere wins over the side view", len(r) == 1 and r[0][0] is far)
cp._E._P["one_partner_out"] = 1; cp._ONE_OTHERS.clear(); ok("in a kiss the partner (0.35 to the chosen one, looking the other way) is refused", P([face(215, -1.0, emb(0.35))]) == [])
r = P([face(215, -1.0, emb(0.35)), face(204, 1.0, emb(0.15))]); ok("...and the chosen one beside them (0.15) is kept", len(r) == 1 and r[0][0].kps[2][0] > r[0][0].kps[1][0])
ok("...a face clearly recognised (0.5) is taken whichever way it looks", len(P([face(215, -1.0, emb(0.5))])) == 1)
v = np.zeros(512, np.float32); v[5] = 1.0; other = face(500, 0.0, v); chosen = face(204, 0.0, emb(0.8)); P([chosen, other]); ok("the look of a person beside them is learnt", len(cp._ONE_OTHERS) == 1)
u = np.zeros(512, np.float32); u[0], u[5], u[1] = 0.34, 0.6, np.sqrt(1 - 0.34 ** 2 - 0.36); ok("...and keeps that person from taking the place at 0.34", P([face(206, 0.0, u)]) == []); cp._ONE_OTHERS.clear(); cp._E._P["one_partner_out"] = 0
# --- the front face's real profile
import swap_engine as E
lb = np.float32([[60, 40], [58, 60], [62, 80], [84, 100], [70, 112], [76, 122], [70, 130], [72, 150], [20, 60], [15, 100], [30, 150]]); yy, xx = np.mgrid[0:200, 0:200].astype(np.float32)
w = E._profile_side(lb, np.float32([1, 0]), np.float32([0, -1]), xx, xx, yy, 200); ok("beside the nose tip: blocked, beside the brow at the same place: painted", w[100, 78] < 0.1 and w[55, 78] > 0.9)
# --- remembered skin
T_ = types.SimpleNamespace(); im = np.full((128, 128, 3), 120, np.uint8); one = np.ones((128, 128), np.float32); E._face_memory(im, one, one, 128, T_, False)
hole = one.copy(); hole[60:, :] = 0; o = E._face_memory(im, hole, one, 128, T_, True); ok("the map loses the cheek, the picture is the same: still face", o[90, 64] > 0.9)
im2 = im.copy(); im2[60:] = (60, 160, 90); o = E._face_memory(im2, hole, one, 128, T_, True); ok("...something else is there now: not painted over", o[90, 64] < 0.1)
# --- the follower: a textured head moving, turning and growing over a textured background
rng = np.random.default_rng(3)
def tex(n, m, s): return cv2.normalize(cv2.GaussianBlur(rng.random((n, m, 3)).astype(np.float32), (0, 0), s), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
bg, hd = tex(360, 640, 4), tex(200, 200, 3); an = np.linspace(0, 2 * np.pi, 106, endpoint=False)
L0 = np.float32([[100 + 60 * np.cos(a), 100 + 80 * np.sin(a)] for a in an]); K0 = np.float32([[78, 80], [122, 80], [100, 104], [84, 132], [116, 132]])
def scene(i, gone=False, cut=False):
    a, s = np.radians(0.5 * i), 1.0 + 0.004 * i; R = s * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); c = np.array([200 + 4.0 * i, 180 + 10 * np.sin(i / 6)])
    M = np.hstack([R, (c - R @ [100, 100]).reshape(2, 1)]).astype(np.float32); im = bg.copy() if not cut else bg[::-1, ::-1].copy()
    if not gone:
        w = cv2.warpAffine(hd, M, (640, 360)); al = np.zeros((200, 200), np.uint8); cv2.ellipse(al, (100, 95), (70, 95), 0, 0, 360, 255, -1); al = cv2.warpAffine(al, M, (640, 360)) > 127; im[al] = w[al]
    t = lambda q: q @ M[:, :2].T + M[:, 2]
    k, l = t(K0).astype(np.float32), t(L0).astype(np.float32)
    return im, dict(kps=k, lmk=l, bbox=np.float32([*l.min(0), *l.max(0)]), alpha=1.0, guard=0.0, src=None, track=None, det=True, turn_w=1.0)
def run(lost, n=60, gone=(), cut=None, close=True, sure_from=0):
    H = cp._HeadFollow(); S = [scene(i, i in gone, cut is not None and i >= cut) for i in range(n)]; seen = {i: ({} if (i in lost or i in gone or i < sure_from) else {0: S[i][1]}) for i in range(n)}
    for i in range(n): H.step(i, S[i][0], seen[i], set(), 30.0, is_cut=(i == cut))
    if close: H.close(range(n), [s[0] for s in S], lambda q: seen[q], lambda q: (), 30.0, {cut} if cut is not None else set(), n - 1)
    return H, S, {i: (H.apply(seen[i], i).get(0)) for i in range(n)}
err = lambda S, R, i: float(np.linalg.norm(R[i]["kps"] - S[i][1]["kps"], axis=1).max())
lost = set(range(15, 45)); H, S, R = run(lost); ok("30 lost frames: held on every one", all(R[i] is not None for i in lost))
ok("...within 2 px though it moved %d px and turned 15 deg (worst %.2f)" % (30 * 4, max(err(S, R, i) for i in lost)), max(err(S, R, i) for i in lost) < 2.0)
ok("...at full strength", all(R[i]["alpha"] == 1.0 for i in lost)); ok("frames with a detection are left as they are", all(err(S, R, i) < 1e-3 for i in range(15)) and all(err(S, R, i) < 0.7 for i in range(45, 60)))
H, S, R = run(set(), sure_from=10); print("      errors", [None if R[i] is None else round(err(S, R, i), 1) for i in range(10)]); ok("first seen on frame 10: painted from frame 0", all(R[i] is not None and err(S, R, i) < 2 for i in range(10)))
H, S, R = run(set(range(15, 60)), gone=set(range(25, 60))); on = [i for i in range(25, 60) if R[i] is not None]; ok("the head leaves the picture on frame 25: paint let go within 9 frames (last on %s)" % (on[-1] if on else "-"), len(on) <= 9)
H, S, R = run(set(range(15, 60)), gone=set(), cut=25, n=60); ok("nothing is carried over a cut", all(R[i] is None for i in range(25, 60)) and R[24] is not None)
cp._E._P["head_follow"] = 0; ok("switch: head_follow 0 turns it off", not cp._HeadFollow.enabled()); cp._E._P["head_follow"] = 1
print("%d check(s) failed" % bad if bad else "all checks passed"); sys.exit(bool(bad))
