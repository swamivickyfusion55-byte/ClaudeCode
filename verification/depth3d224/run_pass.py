"""run_pass.py PACK SRC DST MODE [strength] [blur] [ai]: the PACK's depth3d.apply_file on SRC (a test clip), prints its summary."""
import sys, json
sys.path.insert(0, sys.argv[1])
import logging; logging.basicConfig(level=logging.WARNING)
import depth3d as D
a = sys.argv[2:]
kw = {"ai": a[5]} if len(a) > 5 else {}                 # (older packs have no ai)
r = D.apply_file(a[0], a[1], a[2], strength=a[3] if len(a) > 3 else "normal", blur=a[4] if len(a) > 4 else "light", **kw)
print(json.dumps(r))
