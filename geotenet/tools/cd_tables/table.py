"""Stage 5: the building table of one pair from the maps of stages 1-4 (numpy, SciPy, scikit-image, OpenCV; no GPU).

  loc   = 0.25 x xView2 1st place + 0.75 x (0.5 x 2nd place + 0.5 x 2nd place on the 2x zoom); building mask loc > 0.4
  C     = 1.5 x dinov3-hot boundary; watershed seeds ((loc > 0.9) & C < 0.3) eroded 2 px; watershed on -loc + C
  split with the SAM 3 outlines (a border is kept when either draws it; parts under 20 % of their piece join a
  neighbour); large-roof guard (neighbours both >= 2.5 x the median piece, border mean loc >= 0.8 and C < 0.5 are merged)
  hard damage vote of the 12 xView2 1st-place damage models; filters: post-image no-data, building probability >= 0.5,
  damaged buildings >= 20 px.
The operations and their order are those of the tables in benchmarks/openearthagent/data/building_tables.json (several thresholds are
sensitive to rounding, e.g. the 0.3 seed cut): keep them as they are.

Maps read from <work> (pair = file name stem):
  <model>/<pair>_pre_disaster_part{1,2}.png.png    xView2 1st place (upstream predict scripts)
  second_place_loc/<pair>.png, second_place_loc_zoom2x/<pair>.png, dinov3hot_maps/<pair>.png,
  sam3_buildings/<pair>.{png,json}, test/images/<pair>_post_disaster.png
"""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from skimage.morphology import dilation, square
from skimage.segmentation import watershed

DAMAGE = {1: "no-damage", 2: "minor-damage", 3: "major-damage", 4: "destroyed"}
INVERSE = {v: k for k, v in DAMAGE.items()}
CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
# The 4 localisation and 12 damage prediction folders of the xView2 1st place (create_submission.py, all weights 1.0).
LOC = ["pred50_loc_tuned", "pred92_loc_tuned", "pred34_loc", "pred154_loc"]
CLS = ([f"dpn92cls_cce_{s}_tuned" for s in range(3)] + [f"res34cls2_{s}_tuned" for s in range(3)]
       + [f"res50cls_cce_{s}_tuned" for s in range(3)] + [f"se154cls_{s}_tuned" for s in range(3)])
THRESHOLDS = [0.38, 0.13, 0.14]  # create_submission.py _thr
SAM3 = dict(s=0.3, o=0.5)        # SAM 3 instances: score >= s, at least a fraction o on the building mask
STEP2 = dict(use_nodata=True, p=0.5, a=20)


# ------------------------------------------------------------------ xView2 1st-place maps (create_submission.py)
def load_maps(run, pair):
    """Return building prob (HxW), damage probs (4xHxW), final building mask, final damage mask."""
    name = f"{pair}_pre_disaster_part1.png.png"
    preds = []
    for folder in CLS:
        part1 = cv2.imread(str(run / folder / name), cv2.IMREAD_UNCHANGED)
        part2 = cv2.imread(str(run / folder / name.replace("_part1", "_part2")), cv2.IMREAD_UNCHANGED)
        preds.append(np.concatenate([part1, part2[..., 1:]], axis=2))
    # Same arithmetic as create_submission.process_image (all coefficients are 1.0).
    preds = np.asarray(preds).astype("float").sum(axis=0) / float(len(CLS)) / 255
    loc = np.asarray([cv2.imread(str(run / f / name), cv2.IMREAD_UNCHANGED) for f in LOC])
    loc = loc.astype("float").sum(axis=0) / float(len(LOC)) / 255
    msk_loc, msk_dmg = published_masks(loc, np.moveaxis(preds[..., 1:5], 2, 0))
    return loc, np.moveaxis(preds[..., 1:5], 2, 0), msk_loc.astype(bool), msk_dmg


def published_masks(loc, dmg_probs, thresholds=THRESHOLDS):
    """create_submission.process_image: final building mask (uint8 0/1) and damage mask (uint8 0-4).
    thresholds=(t, t, t) gives a plain loc > t mask with the same damage rule."""
    msk_dmg = dmg_probs.argmax(axis=0) + 1
    t = thresholds
    msk_loc = (1 * ((loc > t[0]) | ((loc > t[1]) & (msk_dmg > 1) & (msk_dmg < 4)) | ((loc > t[2]) & (msk_dmg > 1)))).astype("uint8")
    msk_dmg = msk_dmg * msk_loc
    _msk = (msk_dmg == 2)
    if _msk.sum() > 0:
        _msk = dilation(_msk, square(5))
        msk_dmg[_msk & msk_dmg == 1] = 2  # published line, kept verbatim (operator precedence included)
    return msk_loc, msk_dmg.astype("uint8")


# ------------------------------------------------------------------ instances
def _relabel_small(labels, min_area):
    areas = np.bincount(labels.ravel())
    keep = areas >= min_area
    keep[0] = False
    lut = np.zeros(len(areas), dtype=np.int32)
    lut[keep] = np.arange(1, keep.sum() + 1)
    return lut[labels]


def _fill_unseeded(labels, mask):
    """Mask components that got no seed keep their connected-component identity."""
    rest = mask & (labels == 0)
    if rest.any():
        extra, n = ndimage.label(rest, structure=np.ones((3, 3)))
        labels = labels.copy()
        labels[extra > 0] = extra[extra > 0] + labels.max()
    return labels


def combine_sam3(ctx, base, mask, frac):
    """SAM 3 outlines split the watershed pieces they cover (a border is kept when either draws it); parts under
    `frac` of their piece (or 20 px) join the nearest kept part."""
    sam, scores = ctx["sam"], np.asarray([0.0] + list(ctx["sam_scores"]))
    inside = np.bincount(sam.ravel(), weights=mask.ravel(), minlength=len(scores))
    size = np.maximum(np.bincount(sam.ravel(), minlength=len(scores)), 1)
    ok = (scores >= SAM3["s"]) & (inside / size >= SAM3["o"]); ok[0] = False
    covered = mask & ok[sam]
    out = np.zeros_like(base); nxt = 1
    for b, sl in enumerate(ndimage.find_objects(base), start=1):
        if sl is None:
            continue
        blob = base[sl] == b
        cov = covered[sl] & blob
        crop = out[sl]
        if not cov.any():
            crop[blob] = nxt; nxt += 1
            continue
        part = np.where(cov, sam[sl], 0)
        _, (iy, ix) = ndimage.distance_transform_edt(~cov, return_indices=True)
        part = np.where(blob, part[iy, ix], 0)
        ids, areas = np.unique(part[blob], return_counts=True)
        big = [i for i, a in zip(ids, areas) if a >= max(20, frac * blob.sum())] or [ids[np.argmax(areas)]]
        keep = np.isin(part, big) & blob
        _, (iy, ix) = ndimage.distance_transform_edt(~keep, return_indices=True)
        part = np.where(blob, part[iy, ix], 0)  # small parts join the nearest kept part
        for i in np.unique(part[blob]):
            crop[blob & (part == i)] = nxt; nxt += 1
    return _relabel_small(out, 20)


def border_stats(labels, maps):
    """Touching label pairs (a < b): border length and the mean of each map on the border pixels."""
    n = int(labels.max())
    keys, vals = [], []
    for a, b, sl in ((labels[:, :-1], labels[:, 1:], np.s_[:, :-1]), (labels[:-1, :], labels[1:, :], np.s_[:-1, :])):
        edge = (a > 0) & (b > 0) & (a != b)
        keys.append(np.minimum(a[edge], b[edge]).astype(np.int64) * (n + 1) + np.maximum(a[edge], b[edge]))
        vals.append(np.stack([m[sl][edge] for m in maps], 1))
    keys, vals = np.concatenate(keys), np.concatenate(vals)
    if not len(keys):
        return {}
    uniq, inv = np.unique(keys, return_inverse=True)
    length = np.bincount(inv)
    means = np.stack([np.bincount(inv, weights=vals[:, k]) / length for k in range(len(maps))], 1)
    return {(int(k // (n + 1)), int(k % (n + 1))): (int(l), *map(float, m)) for k, l, m in zip(uniq, length, means)}


def relabel_roots(labels, parent):
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    roots = np.array([find(i) for i in range(len(parent))])
    return _relabel_small(roots[labels].astype(np.int32), 20)


def guard(labels, stats, b, a, c):
    """Large-roof guard: neighbouring pieces are merged back when their shared border has no probability valley (mean
    loc >= b), both pieces are at least a x the image's median piece area and the mean border map on it is below c."""
    n = int(labels.max())
    area = np.bincount(labels.ravel(), minlength=n + 1)
    med = float(np.median(area[1:][area[1:] > 0])) if n else 0.0
    parent = list(range(n + 1))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for (i, j), (length, lmean, cmean) in sorted(stats.items(), key=lambda kv: -kv[1][1]):
        if lmean >= b and cmean < c and min(area[i], area[j]) >= a * med:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
    return relabel_roots(labels, parent)


def separate(ctx, loc, C, mask, r):
    mk, _ = ndimage.label(ndimage.binary_erosion((loc > 0.9) & mask & (C < 0.3), iterations=2), structure=np.ones((3, 3)))
    base = _relabel_small(_fill_unseeded(watershed(-loc + r * C, mk, mask=mask), mask).astype(np.int32), 20)
    lab = combine_sam3(ctx, base, mask, 0.2)
    return guard(lab, border_stats(lab, [loc, C]), 0.8, 2.5, 0.5)


# ------------------------------------------------------------------ table
def building_table(labels, msk_dmg, dmg_probs, loc, vote):
    """One row per building: box (x1, y1, x2, y2 exclusive), centroid (x, y), area, damage, probabilities."""
    n = int(labels.max())
    if n == 0:
        return []
    flat = labels.ravel()
    area = np.bincount(flat, minlength=n + 1)
    ys, xs = np.indices(labels.shape)
    cy = np.bincount(flat, weights=ys.ravel(), minlength=n + 1)
    cx = np.bincount(flat, weights=xs.ravel(), minlength=n + 1)
    prob_sums = np.stack([np.bincount(flat, weights=p.ravel(), minlength=n + 1) for p in dmg_probs])
    loc_sum = np.bincount(flat, weights=loc.ravel(), minlength=n + 1)
    hard = np.stack([np.bincount(flat, weights=(msk_dmg.ravel() == c), minlength=n + 1) for c in (1, 2, 3, 4)])
    boxes = ndimage.find_objects(labels)
    height, width = labels.shape
    rows = []
    for i in range(1, n + 1):
        sl = boxes[i - 1]
        if sl is None:
            continue
        mean_probs = prob_sums[:, i] / area[i]
        cls = int(np.argmax(mean_probs if vote == "soft" else hard[:, i])) + 1
        y1, y2, x1, x2 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        rows.append(dict(id=i, box=[int(x1), int(y1), int(x2), int(y2)],
                         centroid=[round(float(cx[i] / area[i]), 1), round(float(cy[i] / area[i]), 1)],
                         area_px=int(area[i]), damage=DAMAGE[cls],
                         confidence=round(float(mean_probs[cls - 1]), 4),
                         damage_probs={DAMAGE[c]: round(float(mean_probs[c - 1]), 4) for c in (1, 2, 3, 4)},
                         building_prob=round(float(loc_sum[i] / area[i]), 4),
                         touches_image_edge=bool(x1 == 0 or y1 == 0 or x2 == width or y2 == height)))
    return rows


def filtered(rows, nodata_frac, use_nodata, p, a):
    """The rows kept by the filters: no-data (>= 50 % black in the post image), building probability >= p, damaged
    buildings of at least a px."""
    return [r for r in rows
            if not (use_nodata and nodata_frac[r["id"]] >= 0.5)
            and r["building_prob"] >= p
            and not (r["damage"] != "no-damage" and r["area_px"] < a)]


def table(run, pair):
    """The building table of `pair` from the maps in the work folder `run`."""
    run = Path(run)
    loc1, probs, mask1, dmg1 = load_maps(run, pair)
    sam = cv2.imread(str(run / "sam3_buildings" / f"{pair}.png"), cv2.IMREAD_UNCHANGED).astype(np.int32)
    scores = [m["score"] for m in json.loads((run / "sam3_buildings" / f"{pair}.json").read_text())["instances"]]
    post = cv2.imread(str(run / "test/images" / f"{pair}_post_disaster.png"))
    ctx = dict(pair=pair, loc=loc1, probs=probs, mask=mask1, dmg=dmg1, sam=sam, sam_scores=scores, nodata=(post.max(axis=2) <= 2).ravel())
    L2 = cv2.imread(str(run / "second_place_loc" / f"{pair}.png"), cv2.IMREAD_UNCHANGED).astype(float) / 255
    Lz = cv2.imread(str(run / "second_place_loc_zoom2x" / f"{pair}.png"), cv2.IMREAD_UNCHANGED).astype(float) / 255
    loc = 0.25 * ctx["loc"] + 0.75 * (0.5 * L2 + 0.5 * Lz)
    mask = loc > 0.4
    dmg = published_masks(loc, ctx["probs"], (0.4,) * 3)[1] * mask
    hb = cv2.imread(str(run / "dinov3hot_maps" / f"{pair}.png"), cv2.IMREAD_UNCHANGED)[..., 1] / 255.0
    C = 1.5 * hb  # this arithmetic order (the 0.3 seed cut is sensitive to rounding)
    labels = separate(ctx, loc, C, mask, 1)
    rows = building_table(labels, dmg, ctx["probs"], loc, "hard")
    n = int(labels.max())
    frac = np.bincount(labels.ravel(), weights=ctx["nodata"], minlength=n + 1) / np.maximum(np.bincount(labels.ravel(), minlength=n + 1), 1)
    keep = filtered(rows, frac, STEP2["use_nodata"], STEP2["p"], STEP2["a"])
    med = float(np.median([r["area_px"] for r in keep])) if keep else 0.0
    out = []
    for new_id, r in enumerate(keep, start=1):
        p = np.array([r["damage_probs"][c] for c in CLASSES]); p = p / max(p.sum(), 1e-9); top = np.sort(p)
        out.append(dict(
            id=new_id, box=r["box"], centroid=r["centroid"], area_px=r["area_px"], damage=r["damage"],
            confidence=round(float(p[CLASSES.index(r["damage"])]), 3), margin=round(float(top[-1] - top[-2]), 3),
            building_prob=r["building_prob"], touches_image_edge=r["touches_image_edge"], maybe_several=bool(med and r["area_px"] > 2.5 * med)))
    counts = {c: sum(b["damage"] == c for b in out) for c in CLASSES}
    quad = {f"{'top' if qy else 'bottom'}-{'left' if qx else 'right'}": {c: sum(b["damage"] == c and (b["centroid"][1] < 512) == qy and (b["centroid"][0] < 512) == qx for b in out)
                                                                           for c in CLASSES} for qy in (True, False) for qx in (True, False)}
    summary = dict(total=len(out), by_damage=counts, by_quadrant=quad, median_area_px=med)
    # "setup": the tag of the shipped tables (same pipeline)
    return dict(pair=pair, image_size=[1024, 1024], setup="geotenet cd_tables", summary=summary, buildings=out)
