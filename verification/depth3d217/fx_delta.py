import sys, subprocess, numpy as np
def rd(p):
    raw = subprocess.run(["ffmpeg","-v","error","-i",p,"-vf","scale=in_color_matrix=bt709:in_range=tv:flags=accurate_rnd+full_chroma_int,format=gray","-f","rawvideo","-pix_fmt","gray","pipe:1"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 720, 1280).astype(np.float32)
A, B = rd(sys.argv[1]), rd(sys.argv[2]); n = min(len(A), len(B))
d = np.array([np.abs(B[i] - A[i]).mean() for i in range(n)])
j = np.abs(np.diff(d))
print("effect size per frame (mean |out-in|):", " ".join("%d:%.1f" % (i, d[i]) for i in range(0, n, 5)))
print("largest frame-to-frame change of the effect: %.2f at frame %d" % (j.max(), int(j.argmax()) + 1))
