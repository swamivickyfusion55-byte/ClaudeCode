"""lie.py IN.mp4 OUT.mp4: a clip and its truth turned a quarter (people lying on their side)."""
import sys, subprocess, numpy as np, cv2
i, o = sys.argv[1:3]; subprocess.run(["/tmp/claude-0/bin/ffmpeg", "-y", "-loglevel", "error", "-i", i, "-vf", "transpose=2", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", o], check=True)
z = dict(np.load(i[:-4] + "_gt.npz", allow_pickle=True)); W = 1280; k = z["kps"]; z["kps"] = np.stack([k[..., 1], W - 1 - k[..., 0]], -1); z["a"] = np.ascontiguousarray(np.rot90(z["a"], axes=(2, 3)))
if "o" in z: z["o"] = np.ascontiguousarray(np.rot90(z["o"], axes=(1, 2)))
np.savez_compressed(o[:-4] + "_gt.npz", **z)
