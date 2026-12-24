"""mouth_probe.py PACK CLIP.mp4 [k=v ...] [sheet=OUT.jpg]: a mouth that opens with NOTHING in it: what the engine takes out of the swap's input as "an object" (obj_erase), and
what it cuts from the paint, over the true mouth, lower lip and chin. Detection, alignment, mask: the engine's own; no job, no swap network."""
import warnings; warnings.filterwarnings("ignore")
import sys, types, numpy as np, cv2, logging; logging.disable(50)
PACK, CLIP = sys.argv[1:3]
g_ = types.ModuleType("gradio"); g_.Request = type("R", (), {}); g_.update = lambda **k: k; g_.Error = Exception; sys.modules["gradio"] = g_
hf = types.ModuleType("huggingface_hub"); hf.hf_hub_download = lambda *a, **k: ""; sys.modules["huggingface_hub"] = hf
sys.path.insert(0, PACK); import swap_engine as E; from insightface.app import FaceAnalysis; import glob
E.occ_net_load(glob.glob("/tmp/claude-0/s/646435861116/scratchpad/models/**/xseg_2.onnx", recursive=True)[0], threads=2)
# the detections and the net's answers are the same for every version: kept next to the clip (CLIP_cache.pkl)
import pickle, os, hashlib; CF = CLIP[:-4] + "_cache.pkl"; DET, NET = pickle.load(open(CF, "rb")) if os.path.exists(CF) else ({}, {}); N0 = (len(DET), len(NET))
class _Net:
    def __init__(s, q): s.q = q
    def get_inputs(s): return s.q.get_inputs()
    def run(s, a, d):
        x = next(iter(d.values())); k = hashlib.md5(np.ascontiguousarray(x)).hexdigest()
        if k not in NET: NET[k] = np.float16(s.q.run(a, d)[0])
        return [NET[k].astype(np.float32)]
E._OCCNET["sess"] = _Net(E._OCCNET["sess"])
sheet = None
for a in sys.argv[3:]:
    k, v = a.split("=")
    if k == "sheet": sheet = v
    else: E._P[k] = float(v)
fa = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "landmark_2d_106"], providers=["CPUExecutionProvider"]); fa.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=0.28)
g = np.load(CLIP[:-4] + "_gt.npz"); cap = cv2.VideoCapture(CLIP); tr = E.TrackState(0); comp = E.AlignedCompositor.__new__(E.AlignedCompositor); R = []; T = []; SP = []; i = -1
while True:
    ok, f = cap.read(); i += 1
    if not ok: break
    if i in DET: q = DET[i]
    else: fs = fa.get(f); q = max(fs, key=lambda q: q.det_score) if fs else None; q = DET[i] = types.SimpleNamespace(bbox=np.array(q.bbox), kps=np.array(q.kps), landmark_2d_106=np.array(q.landmark_2d_106)) if q is not None else None
    if q is None: continue
    M = E.estimate_norm(q.kps, 128); al = cv2.warpAffine(f, M, (128, 128), borderMode=cv2.BORDER_REPLICATE); fw = (f.shape[1], f.shape[0])
    face = E.PredictedFace(q.bbox, q.kps, q.landmark_2d_106, None, .7); face._track = tr; face._erase_on = True; pts = E._landmarks_to_aligned(q.landmark_2d_106, M, 128)
    er = E.object_erase_mask(al, pts, 128, M=M, frame_wh=fw); m = comp.build_mask(face, M, 128, track=tr, occlusion_guard=0.0, aligned_target=al, rivals=[], frame_wh=fw)
    A = np.vstack([M, [0, 0, 1]]) @ np.diag([2, 2, 1]); gt = {k: cv2.warpAffine(v, A[:2].astype(np.float32), (128, 128)) > 127 for k, v in (("lip", g["lip"][i]), ("cav", g["cav"][i]), ("a", g["a"][i][0]), ("bar", g["bar"][i] if "bar" in g.files else g["cav"][i] * 0))}
    e = er[0] if er is not None else np.zeros((128, 128), bool); c = lambda k, z: float(z[gt[k]].mean()) if gt[k].sum() > 20 else np.nan
    R.append([g["gap"][i], er is not None, e.mean(), c("lip", e), c("cav", e), 1 - c("lip", 1 - np.clip(m, 0, 1)), 1 - c("cav", 1 - np.clip(m, 0, 1)), c("bar", e), 1 - c("bar", 1 - np.clip(m, 0, 1))]); lz = cv2.dilate((gt["lip"] | gt["cav"]).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0; SP.append(float(np.clip(m, 0, 1)[lz & ~cv2.dilate(gt["a"].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)].sum()))
    if sheet and i in (18, 24, 27, 30, 33, 39): T.append(np.vstack([cv2.resize(x.astype(np.uint8), (230, 230)) for x in (al, np.where(e[..., None], np.uint8([40, 40, 230]), al), al * np.clip(m, .15, 1)[..., None], np.repeat(E.occ_net_raw(al)[::2, ::2, None] * 255, 3, 2))]))
R = np.array(R); print(CLIP.split("/")[-1], "| mouth | frames | taken for an object | share of crop | of the lower lip / of the mouth | paint kept on the lower lip (mean, lowest) | on the mouth (mean, lowest)")
for lo, hi, n in ((-1, .02, "shut"), (.02, .2, "a little open"), (.2, .42, "open"), (.42, 1, "wide open")):
    r = R[(R[:, 0] >= lo) & (R[:, 0] < hi)]
    if len(r): print("%-14s | %2d | %3.0f%% | %.2f | %.2f / %.2f | %.2f %.2f | %.2f %.2f" % (n, len(r), 100 * r[:, 1].mean(), r[:, 2].mean(), np.nanmean(r[:, 3]), np.nanmean(r[:, 4]), np.nanmean(r[:, 5]), np.nanmin(r[:, 5]), np.nanmean(r[:, 6]) if np.isfinite(r[:, 6]).any() else 1, np.nanmin(r[:, 6]) if np.isfinite(r[:, 6]).any() else 1))
if np.isfinite(R[:, 7]).any(): print("THE BAR: taken out of the swap's input: %.2f of it (lowest %.2f) on %d of %d frames | painted over: %.2f of it (worst %.2f)" % (np.nanmean(R[:, 7]), np.nanmin(R[:, 7]), R[:, 1].sum(), len(R), np.nanmean(R[:, 8]), np.nanmax(R[:, 8])))
print("SPILL: paint next to the mouth that is not on the face: mean %.1f px of the 128 crop, worst %.1f" % (np.mean(SP), max(SP))); print("flicker: frame-to-frame change of the paint on the lower lip: mean %.3f, worst %.2f; the object rule switched %d times" % (np.nanmean(np.abs(np.diff(R[:, 5]))), np.nanmax(np.abs(np.diff(R[:, 5]))), int(np.abs(np.diff(R[:, 1])).sum())))
if sheet and T: cv2.imwrite(sheet, np.hstack(T))
if (len(DET), len(NET)) != N0: pickle.dump((DET, NET), open(CF, "wb"))
