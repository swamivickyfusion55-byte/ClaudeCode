"""v11.2.236 (SDOS-236): before the job starts, what each person looks like in THIS video.

A person is recognised by comparing each face with their Detect picture. One picture is one angle, one light, one moment: in a kiss or a side view the same face reads so
low against it that the person was not swapped at all - and a stale picture (the app keeps them per slot, across videos) kept a person locked out for the first minute of a
video. So the job looks at some frames spread over the whole video first and collects, for each person, views of them that are PROVEN by the other person being recognised
on another face in the same frame. These views (the gallery) are compared as well as the Detect picture. A Detect picture that matches nobody in the video is set aside and
the person is found like one without a picture, instead of only after 45 sightings in a row.

It only helps when at least one person's picture is found in the video; with two or more people. It never gives a person a face that another person's gallery matches."""
import logging
from collections import defaultdict

import numpy as np

ANCHOR = 0.40        # a face this like a Detect picture (and 0.10 above every other one) is that person, for certain
# v11.2.243 (SDOS-243): when NOBODY clears that bar, two faces in one frame are still told apart by which PAIRING of the
# two people to the two faces fits better. On a real job one person's Detect picture matched them at only 0.34, so they
# never anchored, so the other person could never be proven by them and collected NO views at all - both people were
# then identified from one weak picture each for the whole video. A best-of-pair with a margin needs no new model and no
# extra pass: both faces are already measured against both pictures. The floor is kept well clear of where two
# different people start to score alike (measured on this exact model: 0.203 is a one-in-a-thousand false match, 0.257
# one in ten thousand), and the margin is what the trackers that do this use.
PAIR_FLOOR = 0.26    # ...neither face is taken for a person below this
PAIR_MARGIN = 0.08   # ...and the better pairing must beat the other by this much
OTHER = 0.30         # ...and a face this unlike the recognised person in the same frame is somebody else
SAME = 0.30          # two views of one person read at least this alike (chains through in-between angles)
MIN_VIEWS = 3        # a gallery needs this many views agreeing, and they must be most of the candidates
MAJORITY = 0.60
ABSENT = 0.25        # a Detect picture whose best face anywhere reads under this matches nobody in this video
MAX_VIEWS = 10
GAL_MIN = 0.40       # in the job a gallery view counts only from this likeness up (strangers read under 0.35)


def _unit(v):
    v = np.asarray(v, np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else v


def _components(E, th):
    n = len(E)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    S = E @ E.T
    for i in range(n):
        for j in range(i + 1, n):
            if S[i, j] >= th:
                parent[root(i)] = root(j)
    groups = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    return sorted(groups.values(), key=len, reverse=True)


def _spread(E, idx, k):
    """Up to k of the views, each as unlike those already taken as possible."""
    if len(idx) <= k:
        return list(idx)
    mean = _unit(E[idx].mean(0))
    take = [max(idx, key=lambda i: float(E[i] @ mean))]
    while len(take) < k:
        take.append(min((i for i in idx if i not in take), key=lambda i: max(float(E[i] @ E[t]) for t in take)))
    return take


def build(frames, refs, genders):
    """frames: [[face, ...], ...] per sampled frame, face = dict(emb, det, box (x1 y1 x2 y2), p_male or None).
    refs: {slot: embedding or None}. genders: {slot: 0 woman / 1 man / None}.
    Returns (gallery {slot: (k, 512) array}, set aside [slot, ...], {slot: best likeness of the Detect picture anywhere})."""
    slots = sorted(refs)
    faces, fr = [], []
    for n, fs in enumerate(frames):
        for f in fs:
            if f.get("emb") is None or float(f.get("det", 0.0)) < 0.5:
                continue
            faces.append(dict(f, emb=_unit(f["emb"])))
            fr.append(n)
    best = {s: -1.0 for s in slots}
    if not faces or len(slots) < 2:
        return {}, [], best, {s: 0 for s in slots}
    E = np.stack([f["emb"] for f in faces])
    # Build frame indexes once. The previous implementation repeatedly scanned
    # every face with fr.count() and a full-frame list comprehension inside the
    # candidate loop. On longer gallery samples this made the preparation pass
    # quadratic in the number of faces even though frame membership is fixed.
    frame_faces = defaultdict(list)
    for i, frame_id in enumerate(fr):
        frame_faces[frame_id].append(i)
    frame_counts = {frame_id: len(indices) for frame_id, indices in frame_faces.items()}
    R = {s: (E @ _unit(refs[s]) if refs[s] is not None else np.full(len(faces), -1.0)) for s in slots}
    for s in slots:
        best[s] = float(R[s].max())
    anchors = {s: [i for i in range(len(faces)) if R[s][i] >= ANCHOR and all(R[s][i] - R[t][i] >= 0.10 for t in slots if t != s)] for s in slots}
    anchor_sets = {s: set(v) for s, v in anchors.items()}

    def width(i):
        b = faces[i]["box"]
        return float(b[2] - b[0])

    def apart(i):
        a = np.asarray(faces[i]["box"], np.float32)
        for j in frame_faces[fr[i]]:
            if j != i:
                b = np.asarray(faces[j]["box"], np.float32)
                w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
                if w > 0 and h > 0 and w * h > 0.15 * min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])):
                    return False
        return True

    # v11.2.243 (SDOS-243): the best-of-pair fallback, for a person no picture anchors on its own
    paired = {s: 0 for s in slots}
    if len(slots) == 2 and any(not anchors[s] for s in slots):
        _a, _b = slots
        for _f0 in sorted(set(fr)):
            _ix = frame_faces[_f0]
            if len(_ix) != 2 or not (apart(_ix[0]) and apart(_ix[1])):
                continue
            _i, _j = _ix
            _d1, _d2 = R[_a][_i] + R[_b][_j], R[_a][_j] + R[_b][_i]
            if abs(_d1 - _d2) < PAIR_MARGIN:
                continue                                     # the two pairings fit alike: nothing is told apart here
            _pa, _pb = (_i, _j) if _d1 > _d2 else (_j, _i)
            for _s, _p in ((_a, _pa), (_b, _pb)):
                if R[_s][_p] >= PAIR_FLOOR and _p not in anchors[_s]:
                    anchors[_s].append(_p)
                    paired[_s] += 1

    gallery = {}
    for s in slots:
        others = [t for t in slots if t != s]
        known = {t: (np.stack([E[i] for i in anchors[t]]) if anchors[t] else None) for t in others}
        if len(others) > 1:                                  # (three or more people: who the unrecognised face is stays open)
            continue
        t = others[0]
        if known[t] is None:
            continue
        cand = []
        for i in range(len(faces)):
            mate = [j for j in frame_faces[fr[i]] if j in anchor_sets[t] and j != i]
            if not mate or i in anchor_sets[t] or frame_counts[fr[i]] != 2 or not apart(i):  # (a third face on screen: nothing is proven)
                continue
            if float((known[t] @ E[i]).max()) >= OTHER or R[t][i] >= OTHER or width(i) < 0.4 * width(mate[0]):
                continue
            g, p = genders.get(s), faces[i].get("p_male")
            if g in (0, 1) and p is not None and (p if g == 1 else 1.0 - p) <= 0.10:
                continue
            cand.append(i)
        views = []
        if len(cand) >= MIN_VIEWS:
            group = [cand[k] for k in _components(E[cand], SAME)[0]]
            # (and seen with them often: someone who passes by twice is not a person of the video)
            seen_t = len({fr[j] for j in anchors[t]})
            if len(group) >= MIN_VIEWS and len(group) >= MAJORITY * len(cand) and len({fr[i] for i in group}) >= 0.25 * seen_t:
                # a picture that is found well often enough must be linked to the group (else the group may be a third person standing about)
                if len(anchors[s]) < 5 or float((E[group] @ E[anchors[s]].T).max()) >= ABSENT:
                    views = group
        views = list(views) + [i for i in anchors[s] if i not in views]
        if views:
            gallery[s] = np.stack([E[i] for i in _spread(E, views, MAX_VIEWS)])
    # v11.2.238 (SDOS-238): a picture that matches NO face anywhere in the video is set aside even when no views of that person could be collected.
    # v11.2.236 set one aside only when a gallery had been built for them - but a person who is rarely on screen, or never on screen together with the
    # other one, gets no gallery, so their stale picture was kept and they were never swapped at all (measured: 1 % of the frames on a real job, 0 of
    # 150 on the clip that reproduces it). Without a gallery it is set aside only where it is clear WHO the person must be: the sample really saw
    # faces, and the faces no picture explains are all one person, whose gender does not contradict this one. Three faces on screen, or a face that is
    # plainly the other gender, leave the picture alone (it is then the only thing keeping a stranger out of this person's slot).
    seen = sum(1 for fs in frames if any(f.get("emb") is not None and float(f.get("det", 0.0)) >= 0.5 for f in fs))
    have = [s for s in slots if refs[s] is not None]
    enough = seen >= max(5, int(0.34 * len(frames)))
    known = set()
    for t in have:
        known |= {i for i in range(len(faces)) if R[t][i] >= ANCHOR}
    rest = [i for i in range(len(faces)) if i not in known]
    one = len(_components(E[rest], SAME)) == 1 if rest else False

    def gender_says_no(s):
        g = genders.get(s)
        if g not in (0, 1):
            return False
        p = [faces[i].get("p_male") for i in rest]
        p = [x for x in p if x is not None]
        return bool(p) and all((x if g == 1 else 1.0 - x) <= 0.10 for x in p)
    aside = [s for s in have if best[s] < ABSENT and (s in gallery or (enough and len(have) >= 2 and one and not gender_says_no(s)))]
    # ... and when EVERY picture matches nobody (all of them from another video) they go together: no person can then be proven by another, so no
    # gallery is built and none of the rules above fires - and the job painted nothing at all, on every frame (v11.2.237).
    if not aside and len(have) >= 2 and enough and all(best[s] < ABSENT for s in have):
        aside = list(have)
    return gallery, aside, best, paired


def log_result(gallery, aside, best, refs, n_frames, paired=None):
    name = lambda s: s + 1 if isinstance(s, int) else s
    for s in sorted(refs):
        v = gallery.get(s)
        logging.info("IDENTITY-GALLERY: person %s: %s · %s (from %d frames spread over the video, SDOS-236)", name(s),
                     "%d views of them collected" % len(v) if v is not None else "no extra views (not proven by the other person)",
                     "Detect picture matches them at best %.2f" % best[s] if refs[s] is not None else "no Detect picture", n_frames)
        if paired and int(paired.get(s, 0) or 0):            # v11.2.243 (SDOS-243)
            logging.info("IDENTITY-GALLERY: person %s: %d of those frames were told apart by which pairing of the two "
                         "people to the two faces fits better, because no picture matched well enough on its own (SDOS-243)",
                         name(s), int(paired[s]))
    for s in aside:
        logging.warning("person %s: the Detect picture matches nobody in this video (best %.2f) - set aside; they are found like a person without a picture. "
                        "Capture them again from THIS video in Detect for a firmer match.", name(s), best[s])
