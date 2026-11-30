"""v11.2.215 (SDOS-215) unit checks: a face lying on its side is found and read on a picture turned upright. Stand-in detector and
models (no models loaded, no user media); with HEAD=1 also the real detector, 106-point and 3D-landmark models on the rendered test
head lying on its side (make_turn.py rollbase=90; the public Lee Perry-Smith scan).
usage: unit215.py PACK214 PACK215 [LIE_CLIP.mp4]"""
import sys, os, types
P214, P215 = sys.argv[1:3]
CLIP = sys.argv[3] if len(sys.argv) > 3 else None
import numpy as np
import cv2
import logging
logging.disable(logging.CRITICAL)
g_ = types.ModuleType("gradio"); g_.Request = type("Request", (), {}); g_.update = lambda **k: k; g_.Error = Exception
sys.modules["gradio"] = g_
hf = types.ModuleType("huggingface_hub"); hf.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = hf
sys.path.insert(0, P215)
import core_pipeline as cp
E = cp._E
from insightface.app.common import Face as IFace
fails = 0


def check(name, ok, extra=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + ("  [" + extra + "]" if extra else ""), flush=True); fails += 0 if ok else 1


def kps_upright(cx=300.0, cy=300.0, ed=60.0):
    return np.array([[cx - ed / 2, cy - 20], [cx + ed / 2, cy - 20], [cx, cy + 10], [cx - 22, cy + 40], [cx + 22, cy + 40]], np.float32)


def rot_pts(p, ang, c):
    t = np.radians(ang); R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]], np.float32)
    return (p - c) @ R.T + c


# 1. the turn in the picture from the 5 points
k0 = kps_upright()
c0 = k0.mean(0)
r = [E.face_roll(rot_pts(k0, a, c0)) for a in (0, 30, 90, -90, 180)]
check("face_roll: 0 upright, +-90 on its side, 180 upside down", abs(r[0]) < 1 and abs(abs(r[1]) - 30) < 1 and abs(abs(r[2]) - 90) < 1
      and abs(abs(r[3]) - 90) < 1 and abs(abs(r[4]) - 180) < 1 and np.sign(r[2]) != np.sign(r[3]), str([round(x, 1) for x in r]))
check("face_roll: no points, None", E.face_roll(None) is None)

# 2. the upright affine
bb = np.array([200, 180, 400, 420], np.float32)
check("upright_affine: an upright face (and one turned 30 deg) needs none", E.upright_affine(k0, bb) is None and E.upright_affine(rot_pts(k0, 30, c0), bb) is None)
ok_all = True; worst = 0.0
for a in (60, 90, -90, 135, 180):
    kk = rot_pts(k0, a, c0)
    A = E.upright_affine(kk, bb)
    if A is None:
        ok_all = False; continue
    M, S = A
    q = kk @ M[:, 2 - 2:2].T + M[:, 2]
    d = (q[3] + q[4]) / 2 - (q[0] + q[1]) / 2
    worst = max(worst, abs(float(np.degrees(np.arctan2(d[0], d[1])))))
    ok_all &= abs(float(q.mean(0)[0]) - S / 2) < 2 and abs(float(q.mean(0)[1]) - S / 2) < 2
check("upright_affine: a face turned 60, 90, -90, 135, 180 deg comes out upright and centred", ok_all and worst < 1.0, "worst %.2f deg" % worst)
A = E.upright_affine(rot_pts(k0, 90, c0), np.array([0, 0, 4000, 4000], np.float32))
check("upright_affine: the picture it cuts is at most 640 px (a 4K face costs no more)", A is not None and A[1] <= 640)
E._P["upright"] = 0
check("upright = 0 (11.2.214): no affine", E.upright_affine(rot_pts(k0, 90, c0), bb) is None)
E._P["upright"] = 1

# 3. the refinement in the job's detection (_upright_refine) with a stand-in detector
img = np.zeros((600, 600, 3), np.uint8)


class Det:
    """finds one face in the middle of the picture it is given - upright - with a score that depends on how the picture was turned"""
    def __init__(self, score_upright=0.8, found=True):
        self.su = score_upright; self.found = found; self.calls = 0; self.sizes = []
    def detect(self, im, input_size=None, max_num=0, metric="default"):
        self.calls += 1; self.sizes.append(None if input_size is None else int(input_size[0]))
        if not self.found:
            return np.zeros((0, 5), np.float32), None
        S = im.shape[0]
        k = kps_upright(S / 2, S / 2, S / 8)
        b = np.array([[S / 2 - S / 6, S / 2 - S / 5, S / 2 + S / 6, S / 2 + S / 5, self.su]], np.float32)
        return b, k[None]


class Lmk:
    def get(self, im, f):
        S = im.shape[0]; f.landmark_2d_106 = np.tile(np.array([[S / 2, S / 2]], np.float32), (106, 1)) + np.random.default_rng(0).normal(0, 3, (106, 2)).astype(np.float32)
        f.gender = 0


lying = rot_pts(kps_upright(), 90, c0)
f = IFace(bbox=np.array([180, 200, 420, 400], np.float32), kps=lying.copy(), det_score=0.5)
det = Det()
ok = cp._upright_refine(img, f, det, {"detection": det, "landmark_2d_106": Lmk()})
check("a face lying on its side: refined (5 points, outline and attributes from the upright picture)",
      ok and getattr(f, "_upright", False) and f.landmark_2d_106 is not None and f.landmark_2d_106.shape == (106, 2) and f.gender == 0,
      "refined %s, detector asked %d times" % (ok, det.calls))
check("...the turns tried compared on the small picture (320), the face read once on the detector's full input",
      det.sizes.count(320) >= 1 and det.sizes.count(None) == 1 and det.sizes[-1] is None, str(det.sizes))
class OldDet(Det):
    def detect(self, im, max_num=0, metric="default"):
        self.calls += 1; return Det.detect(self, im, max_num=max_num, metric=metric)
fo = IFace(bbox=np.array([180, 200, 420, 400], np.float32), kps=lying.copy(), det_score=0.5)
check("a detector that takes no input size: everything at its own size (still refined)",
      cp._upright_refine(img, fo, OldDet(), {"landmark_2d_106": Lmk()}))
rr = E.face_roll(f.kps)
check("...its 5 points turned back into the picture: still lying (about +-90 deg), round the same centre",
      rr is not None and abs(abs(rr) - 90) < 15 and float(np.linalg.norm(f.kps.mean(0) - lying.mean(0))) < 40, "roll %.1f" % (rr or 0))
fu = IFace(bbox=np.array([200, 180, 400, 420], np.float32), kps=kps_upright().copy(), det_score=0.8)
det2 = Det()
check("an upright face (taller box): not looked at, the detector not asked", not cp._upright_refine(img, fu, det2, {"detection": det2}) and det2.calls == 0)
fw = IFace(bbox=np.array([150, 230, 450, 370], np.float32), kps=kps_upright().copy(), det_score=0.9)
det3 = Det(score_upright=0.7)
check("an upright-looking face in a wide box that reads BETTER as it is (0.9 against 0.7 turned): left as it is",
      not cp._upright_refine(img, fw, det3, {"detection": det3, "landmark_2d_106": Lmk()}) and det3.calls >= 1)
fw2 = IFace(bbox=np.array([150, 230, 450, 370], np.float32), kps=kps_upright().copy(), det_score=0.4)
det4 = Det(score_upright=0.8)
check("a wide box whose points look upright but read much better turned +-90 (0.8 against 0.4): refined",
      cp._upright_refine(img, fw2, det4, {"detection": det4, "landmark_2d_106": Lmk()}))
fl = IFace(bbox=np.array([180, 200, 420, 400], np.float32), kps=lying.copy(), det_score=0.5)
check("nothing found on the upright picture: left as it is", not cp._upright_refine(img, fl, Det(found=False), {"detection": Det(found=False)})
      and np.allclose(fl.kps, lying))
fl2 = IFace(bbox=np.array([180, 200, 420, 400], np.float32), kps=lying.copy(), det_score=0.5)
check("found, but scoring under upright_score (0.30): left as it is", not cp._upright_refine(img, fl2, Det(score_upright=0.2), {"detection": Det(score_upright=0.2)}))
E._P["upright"] = 0
fl3 = IFace(bbox=np.array([180, 200, 420, 400], np.float32), kps=lying.copy(), det_score=0.5)
det5 = Det()
check("upright = 0: not looked at (11.2.214)", not cp._upright_refine(img, fl3, det5, {"detection": det5}) and det5.calls == 0)
E._P["upright"] = 1
class Boom:
    def detect(self, *a, **k): raise RuntimeError("x")
fl4 = IFace(bbox=np.array([180, 200, 420, 400], np.float32), kps=lying.copy(), det_score=0.5)
check("a failing detector never reaches the job (left as it is)", not cp._upright_refine(img, fl4, Boom(), {}) and np.allclose(fl4.kps, lying))

# 3b. a kiss: the turn rule stands aside for faces in contact (SDOS-215 §2)
recs = {0: {"bbox": np.array([100, 100, 300, 340], np.float32)}, 1: {"bbox": np.array([290, 110, 490, 350], np.float32)},
        2: {"bbox": np.array([1000, 100, 1200, 340], np.float32)}}
check("touching faces: the two in contact, not the one far away", cp._touching_slots(recs) == {0, 1}, str(cp._touching_slots(recs)))
check("touching faces: one face alone, none", cp._touching_slots({0: recs[0]}) == set() and cp._touching_slots({}) == set())
check("the turn rule's contact switch and hold are set (turn_contact 1, 0.5 s)", int(E._P.get("turn_contact", 0)) == 1
      and abs(float(E._P.get("turn_contact_hold", 0)) - 0.5) < 1e-9)
src0 = open(os.path.join(P215, "core_pipeline.py")).read()
check("the paint keeps a face in contact (or within the hold) at its full opacity whatever its turn reading",
      "if _tw < 0.999 and _tc_on and (int(g) - int(_turn_contact_g.get(slot, -10 ** 9))) <= _tc_hold:" in src0
      and "for _s_tc in _touching_slots(records):" in src0)

# 4. _fa_get: the refined face's own outline is kept (the 106-point model is not run again on the picture as it is)
src = open(os.path.join(P215, "core_pipeline.py")).read()
check("_fa_get: refined faces skip the as-is landmark pass", "_up = kps is not None and _upright_refine(img, f, det, models)" in src
      and "for _name, _model in ({} if _up else models).items():" in src)

# 5. turn_pose on a picture turned upright
seen = {}
class M3:
    def get(self, im, f):
        seen["shape"] = im.shape; seen["bbox"] = np.asarray(f.bbox, np.float32).copy(); f.pose = np.array([5.0, 40.0, 3.0], np.float32)
E._TURN["m"] = M3()
fp = IFace(bbox=np.array([180, 200, 420, 400], np.float32), kps=lying.copy())
fp.landmark_2d_106 = rot_pts(np.random.default_rng(1).uniform(240, 360, (106, 2)).astype(np.float32), 90, c0)
r = E.turn_pose(np.zeros((600, 600, 3), np.uint8), fp)
check("turn_pose: a lying face is read on the upright picture (its own size), its box from its outline there",
      r is not None and abs(r[0] - 40) < 1e-6 and seen["shape"][0] == seen["shape"][1] and seen["shape"][0] <= 640
      and E.UPRIGHT_STATS["turn_upright"] >= 1)
seen.clear()
fq = IFace(bbox=np.array([200, 180, 400, 420], np.float32), kps=kps_upright())
E.turn_pose(np.zeros((600, 600, 3), np.uint8), fq)
check("turn_pose: an upright face is read on the picture as it is (11.2.214)", seen.get("shape") == (600, 600, 3))

# 6. the real models on the rendered head lying on its side (optional)
if CLIP and os.path.exists(CLIP):
    from insightface.app import FaceAnalysis
    fa = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"], allowed_modules=["detection", "recognition", "landmark_2d_106"])
    fa.prepare(ctx_id=-1, det_size=(640, 640))
    for m in fa.models.values():
        if getattr(m, "taskname", "") == "detection": m.det_thresh = 0.28
    cp._fa = fa
    E._TURN["m"] = None                     # (the stand-in of section 5 out; the real 3D-landmark model in)
    E.turn_model_load(None, "/root/.insightface/models/buffalo_l/1k3d68.onnx")
    g = np.load(CLIP[:-4] + "_gt.npz"); KP = g["kps"]; Y = g["yaw"]
    cap = cv2.VideoCapture(CLIP); errs, dyaw, i = [], [], 0
    while True:
        okf, fr = cap.read()
        if not okf: break
        if i % 15 == 0 and abs(Y[i]) <= 75:
            fs = cp._fa_get(fr)
            if fs:
                b = min(fs, key=lambda q: float(np.linalg.norm(q.kps.mean(0) - KP[i].mean(0))))
                errs.append(float(np.linalg.norm(b.kps - KP[i], axis=1).mean()) / float(np.linalg.norm(KP[i][0] - KP[i][1])))
                tp = E.turn_pose(fr, b)
                if tp: dyaw.append(abs(tp[0] - abs(Y[i])))
        i += 1
    check("real models, a head lying on its side turned up to 75 deg: 5 points within 0.25 eye distances on average, 0.4 on every "
          "frame looked at (as it is, 11.2.214: 0.14-3.5)",
          len(errs) > 3 and np.mean(errs) < 0.25 and max(errs) < 0.4, "mean %.2f, worst %.2f over %d frames" % (np.mean(errs or [9]), max(errs or [9]), len(errs)))
    check("real models: its turn read within 12 deg (it read as turned away, nod and tilt wild, on the picture as it is)",
          len(dyaw) > 3 and max(dyaw) < 12, "mean %.1f, worst %.1f" % (np.mean(dyaw or [99]), max(dyaw or [99])))
print("\n%s" % ("all checks passed" if fails == 0 else "%d check(s) failed" % fails))
