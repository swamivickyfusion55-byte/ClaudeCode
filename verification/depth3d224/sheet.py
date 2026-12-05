import sys, cv2, numpy as np
rows = []
for clip in ("room", "scene_pan"):
    for fr in (30, 90):
        tiles = []
        for lab, p in (("original", "%s/clips/%s.mp4" % (sys.argv[1], clip)), ("normal", "%s_normal224.mp4" % clip), ("extra", "%s_extra.mp4" % clip), ("extra + AI depth", "%s_extra_ai.mp4" % clip)):
            c = cv2.VideoCapture(p); c.set(cv2.CAP_PROP_POS_FRAMES, fr); ok, f = c.read()
            f = cv2.resize(f, (480, 270)); cv2.putText(f, "%s f%d" % (lab, fr), (6, 20), 0, 0.6, (0, 0, 255), 2); tiles.append(f)
        rows.append(np.hstack(tiles))
cv2.imwrite(sys.argv[2], np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
