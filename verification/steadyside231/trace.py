# bench plugin (BENCH_PLUGIN=trace.py): what was painted, how strongly and why, per output frame and person -> WORK/trace.npz + trace.json
import atexit as _ax, json as _js
_TR = {"paint": [], "assign": []}; _MK = {}; _gn = [-1]; _cur = [None]
_fr0 = cp._front_relations
def _fr1(records, g):
    _gn[0] = int(g); return _fr0(records, g)
cp._front_relations = _fr1
_ru0 = cp._reuse_one
def _ru1(work, orig, rec, quality, **kw):
    t = rec.get("track"); _cur[0] = dict(g=_gn[0], slot=int(getattr(t, "slot", -1)), alpha=float(rec["alpha"]), det=bool(rec.get("det")), yaw=rec.get("turn_yaw"),
        tw=rec.get("turn_w"), partners=len(kw.get("partners") or []), rivals=len(kw.get("rivals") or []), hid=bool(rec.get("hid")), bbox=[round(float(v), 1) for v in rec["bbox"]],
        kps=np.asarray(rec["kps"], float).round(1).tolist())
    st0 = dict(getattr(swap_engine, "TURNWARP_STATS", {})); r = _ru0(work, orig, rec, quality, **kw); st1 = getattr(swap_engine, "TURNWARP_STATS", {})
    _cur[0]["warp"] = round(float(st1.get("deg_sum", 0) - st0.get("deg_sum", 0)), 2); _TR["paint"].append(_cur[0]); _cur[0] = None
    return r
cp._reuse_one = _ru1
_pb0 = swap_engine.AlignedCompositor.paste_back
def _pb1(img, fake, mask, M, alpha=1.0, orig=None, track=None):
    if _cur[0] is not None:
        H, W = img.shape[:2]; IM = cv2.invertAffineTransform(np.asarray(M, np.float32).reshape(2, 3)) * 0.5
        w = cv2.warpAffine(mask.astype(np.float32), IM, (W // 2, H // 2)) * float(alpha)
        _MK["%d_%d" % (_cur[0]["g"], _cur[0]["slot"])] = np.clip(w * 255, 0, 255).astype(np.uint8); _cur[0]["mask"] = round(float(mask.mean()), 4)
    return _pb0(img, fake, mask, M, alpha=alpha, orig=orig, track=track)
swap_engine.AlignedCompositor.paste_back = staticmethod(_pb1)
_as0 = swap_engine.MultiFaceTracker.assign
def _as1(self, faces, refs, dt_frames=1.0):
    fl = list(faces or []); sims = {int(s): [round(float(self._identity(f, self.tracks[s], refs.get(s) if refs else None)), 2) for f in fl] for s in self.tracks} if fl else {}
    r = _as0(self, faces, refs, dt_frames=dt_frames)
    _TR["assign"].append(dict(n=len(fl), box=[[int(v) for v in f.bbox] for f in fl], weak=[bool(getattr(f, "_kps_weak", False)) for f in fl], ty=[getattr(f, "_turn_yaw", None) for f in fl],
        sims=sims, got={int(s): next((i for i, f in enumerate(fl) if f is x), -1) for s, x in r.items()}, missed={int(s): int(t.missed) for s, t in self.tracks.items()}))
    return r
swap_engine.MultiFaceTracker.assign = _as1
_ax.register(lambda: (_js.dump(_TR, open(WORK + "/trace.json", "w"), default=lambda o: float(o)), np.savez_compressed(WORK + "/trace.npz", **_MK)))
if os.environ.get("FAST_SWAP"):            # the swap network replaced by the footage's own aligned crop, tinted: tracking, masks and fades are exactly the job's, a run takes a third of the time
    def _rs_fast(self, img, face, src_face):
        M = swap_engine.estimate_norm(face.kps, 128)
        if M is None: return None, None
        a = cv2.warpAffine(img, M, (128, 128), borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        return np.clip(a * np.array([1.0, 1.12, 0.94], np.float32), 0, 255).astype(np.uint8), M
    swap_engine.AlignedCompositor._raw_swap = _rs_fast
