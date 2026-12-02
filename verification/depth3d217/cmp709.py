import sys, subprocess, numpy as np
def rd(p, w, h):
    raw = subprocess.run(["ffmpeg","-v","error","-i",p,"-map","0:v:0","-vf","scale=in_color_matrix=bt709:in_range=tv,format=bgr24","-f","rawvideo","-pix_fmt","bgr24","pipe:1"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).astype(np.float32)
w, h = int(sys.argv[3]), int(sys.argv[4])
A, B = rd(sys.argv[1], w, h), rd(sys.argv[2], w, h); n = min(len(A), len(B))
d = (B[:n] - A[:n]).reshape(n, -1, 3).mean(1)
print("frames %d | mean signed B,G,R %s | mean abs %.2f" % (n, np.round(d.mean(0), 2), float(np.abs(B[:n] - A[:n]).mean())))
