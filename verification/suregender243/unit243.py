"""unit243.py PACK: the gender gate asks for better evidence, and the gallery tells two faces apart by pairing."""
import sys, os, numpy as np, cv2
sys.path.insert(0, sys.argv[1])
os.environ.setdefault("PHOENIX_FAST_SWAP", "0")
import swap_engine as E
import identity_gallery as G

ok = [0, 0]
def check(name, cond, info=""):
    ok[1] += 1; ok[0] += bool(cond)
    print(("  PASS  " if cond else "  FAIL  ") + name + (" | " + info if info else ""))

# ---- 1. a gender reading is not taken on a face blurred below its own frame ----
rng = np.random.default_rng(11)
W, H = 640, 360
sharp = np.clip(rng.normal(128, 45, (H, W)), 0, 255).astype(np.uint8)       # a detailed frame
box = np.float32([200, 100, 360, 300])                                       # the face, in full-frame coordinates

class F:
    def __init__(self, frame_gray, lap, kps, det=0.9):
        self.bbox, self.det_score, self.kps = box.copy(), det, kps
        self._frame_gray, self._frame_lap = frame_gray, lap
        self.normed_embedding = None
    def get(self, k, d=None):
        return d

kps = np.float32([[240, 170], [320, 170], [280, 215], [250, 255], [310, 255]])   # a front view
half = cv2.resize(sharp, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
lap_all = float(cv2.Laplacian(half, cv2.CV_32F).var())

def p_male_of(frame_half, lap):
    tr = E.MultiFaceTracker([0, 1])
    f = F(frame_half, lap, kps)
    old = E._gender_p_male
    E._gender_p_male = lambda q: 0.97
    try:
        return tr._clean_male_p(0, [f])
    finally:
        E._gender_p_male = old

E.configure(id_gender_sharp=0.35)
r_sharp = p_male_of(half, lap_all)
check("a sharp face is still read", r_sharp is not None, "reading %s" % (r_sharp,))

blurred = half.copy()
y1, x1, y2, x2 = int(box[1] * 0.5), int(box[0] * 0.5), int(box[3] * 0.5), int(box[2] * 0.5)
blurred[y1:y2, x1:x2] = cv2.GaussianBlur(blurred[y1:y2, x1:x2], (0, 0), 6.0)
r_blur = p_male_of(blurred, lap_all)
check("a face blurred far below its own frame is NOT read (11.2.242 read it and refused her)",
      r_blur is None, "reading %s" % (r_blur,))

E.configure(id_gender_sharp=0.0)
check("id_gender_sharp=0 restores 11.2.242 (read regardless)", p_male_of(blurred, lap_all) is not None)
E.configure(id_gender_sharp=0.35)

check("the settings are there", all(k in E._P for k in ("id_gender_sharp", "id_gender_agree_n")))
check("one frame alone may no longer refuse a person", int(E._P["id_gender_agree_n"]) >= 2,
      "frames needed: %s" % E._P["id_gender_agree_n"])

# ---- 2. the gallery tells two faces apart by which pairing fits better --------
def unit(v):
    v = np.asarray(v, np.float32); return v / (np.linalg.norm(v) + 1e-9)
d = 512
A, B = unit(rng.normal(0, 1, d)), unit(rng.normal(0, 1, d))
def like(v, k):
    return unit(v * k + unit(rng.normal(0, 1, d)) * (1 - k))
def face(e, det=0.8, x=100, p_male=None):
    return {"emb": e, "det": det, "box": [x, 50, x + 120, 200], "p_male": p_male}

# both Detect pictures are WEAK - neither face clears the 0.40 anchor on its own
weakA, weakB = like(A, 0.28), like(B, 0.28)   # ~0.31-0.34 against the faces: under the 0.40 anchor, over the 0.26 floor
V = [[face(like(A, 0.92), x=100), face(like(B, 0.92), x=400)] for _ in range(20)]
gal, aside, best, paired = G.build(V, {0: weakA, 1: weakB}, {0: None, 1: None})
check("neither picture anchors on its own", max(best.values()) < G.ANCHOR, "best %.2f / %.2f" % (best[0], best[1]))
check("the two faces are still told apart, by which pairing fits better",
      sum(paired.values()) > 0, "frames told apart by pairing: %s" % dict(paired))
check("...and both people end up with views collected",
      gal.get(0) is not None and gal.get(1) is not None,
      "views: %s" % {k: (len(v) if v is not None else None) for k, v in gal.items()})

# two people who look alike must NOT be told apart by a coin toss
C = like(A, 0.99)
V2 = [[face(like(A, 0.9), x=100), face(like(C, 0.9), x=400)] for _ in range(20)]
_, _, _, paired2 = G.build(V2, {0: like(A, 0.28), 1: like(C, 0.28)}, {0: None, 1: None})
check("two people who read alike are NOT split by the margin rule",
      sum(paired2.values()) == 0, "frames told apart: %s" % dict(paired2))

check("the floor stays clear of where different people start to score alike",
      G.PAIR_FLOOR >= 0.257, "floor %.3f against 0.257 (one in ten thousand)" % G.PAIR_FLOOR)

print("\n%d of %d checks pass" % (ok[0], ok[1]))
sys.exit(0 if ok[0] == ok[1] else 1)
