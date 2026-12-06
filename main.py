#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line ({"timestamps": [...], "values": [...]}) from each
``.in`` file in MAKEFUN_INPUT_DIR (default /input) and writes one JSON
line ({"label": ..., "onset_time": ...}) to the matching ``.out`` file
in MAKEFUN_OUTPUT_DIR (default /output).

Method (standard library only, deterministic):
  * work in log10 amplitude, where multiplicative changes are additive;
  * split off a tight, well separated low cluster as inactive floor
    readings (they do not count as active);
  * flag isolated glitches and brief restart transients (kept in the
    active count, excluded from fitting);
  * apply insufficient-data rules A (fewer than 15 active readings)
    and B (active span under 14 days) before anything else;
  * bin the remaining series in time (robust bin level) and fit four
    shapes by robust weighted least squares over a grid of onsets:
    constant, step (abrupt or finite ramp), sustained rise (several
    curvatures) and spike-with-recovery (trapezoid bump);
  * pick a change only when its size and fit improvement clear
    noise-scaled thresholds; check rule C (a clear departure confined
    to the last 2-5 active readings) when no earlier change confirms.
"""

import json
import math
import os
import sys

LABELS_CHANGE = ("sustained_rise", "step_stable", "spike_recovery")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def quantile(sorted_xs, q):
    if not sorted_xs:
        return 0.0
    if len(sorted_xs) == 1:
        return sorted_xs[0]
    pos = q * (len(sorted_xs) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_xs) - 1)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (pos - lo)


def iqr(xs):
    s = sorted(xs)
    return quantile(s, 0.75) - quantile(s, 0.25)


# ---------------------------------------------------------------- floor

def floor_mask(y):
    """Return a boolean list marking inactive floor readings.

    A floor cluster sits far below the active level in log10 space, is
    comparatively tight, and is not simply the pre-change baseline of a
    step/spike (a single leading block, or the two blocks bracketing
    one elevated block, at a modest separation).
    """
    n = len(y)
    order = sorted(range(n), key=lambda i: y[i])
    sy = [y[i] for i in order]
    best = None  # (score, threshold)
    for k in range(1, n):
        gap = sy[k] - sy[k - 1]
        if gap < 0.55:
            continue
        frac_low = k / n
        if k < 2 or frac_low > 0.65 or n - k < 5:
            continue
        low = sy[:k]
        high = sy[k:]
        low_iqr = iqr(low)
        high_iqr = iqr(high)
        # Temporal layout of the low group.
        thr = 0.5 * (sy[k - 1] + sy[k])
        blocks = 0
        in_low = False
        first_low = last_low = None
        for i, v in enumerate(y):
            if v <= thr:
                if not in_low:
                    blocks += 1
                    in_low = True
                if first_low is None:
                    first_low = i
                last_low = i
            else:
                in_low = False
        prefix_only = last_low is not None and all(
            v <= thr for v in y[: last_low + 1])
        suffix_only = first_low is not None and all(
            v <= thr for v in y[first_low:])
        # Decide whether this split looks like a floor.
        tight = low_iqr <= 0.20 or low_iqr <= 0.55 * max(high_iqr, 1e-9)
        surrounded = first_low is not None and first_low > 0 \
            and last_low < n - 1
        if gap >= 0.85 and surrounded \
                and not (blocks == 2 and frac_low > 0.35):
            ok = True
        elif gap >= 1.25 and frac_low <= 0.40:
            ok = True
        elif gap >= 1.05 and tight:
            ok = True
        elif gap >= 0.80 and low_iqr <= 0.12:
            ok = True
        elif gap >= 0.80 and tight and not prefix_only:
            ok = True
        elif gap >= 0.62 and low_iqr <= 0.13 and blocks >= 2 \
                and not (blocks == 2 and frac_low > 0.35):
            ok = True
        elif suffix_only and gap >= 0.62 and tight:
            ok = True
        else:
            ok = False
        if not ok:
            continue
        score = gap - 1.2 * low_iqr
        if best is None or score > best[0]:
            best = (score, thr)
    if best is not None:
        thr = best[1]
        return [v <= thr for v in y]
    # Fallback: no clean sorted gap (bridging restart/cycle readings),
    # but the readings may still form two clusters -- an interspersed
    # inactive floor under the active level, or a floor prefix before
    # the active readings start.  Take the Otsu (between-class
    # variance) split and accept it only when the low cluster is
    # tight, well separated, and either interspersed in several
    # blocks (not the single pre-change block of a step, nor the two
    # blocks bracketing a spike) or a prefix split by a large gap.
    cand = None
    for k in range(2, n - 4):
        thr = 0.5 * (sy[k - 1] + sy[k])
        low = [v for v in y if v <= thr]
        if len(low) != k:
            continue
        high = [v for v in y if v > thr]
        ml = sum(low) / len(low)
        mh = sum(high) / len(high)
        between = (k / n) * ((n - k) / n) * (mh - ml) ** 2
        if cand is None or between > cand[0]:
            cand = (between, thr, k, sy[k] - sy[k - 1])
    if cand is None:
        return [False] * n
    _, thr, k, gap = cand
    low = [v for v in y if v <= thr]
    high = [v for v in y if v > thr]
    sep = median(high) - median(low)
    low_iqr = iqr(low)
    frac_low = k / n
    blocks = sum(1 for j, v in enumerate(y)
                 if v <= thr and (j == 0 or y[j - 1] > thr))
    last_low = max(j for j, v in enumerate(y) if v <= thr)
    prefix_only = all(v <= thr for v in y[: last_low + 1])
    if 0.08 <= frac_low <= 0.65 and sep >= 0.45 and (
            (low_iqr <= 0.18 and blocks >= 3)
            or (prefix_only and gap >= 0.70 and sep >= 0.90
                and low_iqr <= 0.35)):
        return [v <= thr for v in y]
    return [False] * n


# ------------------------------------------------------- glitches etc.

def flag_glitches(t, y):
    """Isolated one-reading excursions (active, but excluded from fits)."""
    n = len(y)
    glitch = [False] * n
    if n < 3:
        return glitch
    diffs = [abs(y[i + 1] - y[i]) for i in range(n - 1)
             if t[i + 1] - t[i] <= 4.0]
    sigma = 1.4826 * median(diffs) / math.sqrt(2.0) if diffs else 0.08
    sigma = min(max(sigma, 0.02), 0.30)
    hi = max(0.38, 5.0 * sigma)
    for i in range(n):
        if 0 < i < n - 1:
            if y[i] - max(y[i - 1], y[i + 1]) > hi:
                glitch[i] = True
            elif min(y[i - 1], y[i + 1]) - y[i] > max(0.50, 6.0 * sigma):
                glitch[i] = True
        elif i == 0 and n >= 3:
            if y[0] - median(y[1:3]) > max(0.50, 6.0 * sigma):
                glitch[i] = True
        elif i == n - 1 and n >= 3:
            if y[i] - median(y[n - 3:n - 1]) > max(0.50, 6.0 * sigma):
                glitch[i] = True
    return glitch


def flag_transients(t, y, glitch, gap_before):
    """Brief decaying elevation right after an inactive period / gap.

    ``gap_before[i]`` is True when reading i follows floor readings or
    a long sampling gap.  A transient decays back toward the level of
    the following readings within a few days; a genuine step stays up,
    so it is not flagged.
    """
    n = len(y)
    trans = [False] * n
    for i in range(n):
        if glitch[i] or not gap_before[i]:
            continue
        # Level a little later (skip the first few readings).
        later = [y[j] for j in range(i + 2, min(n, i + 8))
                 if not glitch[j] and t[j] - t[i] <= 10.0]
        if len(later) < 2:
            continue
        level = median(later)
        if y[i] - level < 0.32:
            continue
        # Must decay: some reading within 3.5 days back near level.
        decays = any(
            (not glitch[j]) and t[j] - t[i] <= 3.5 and y[j] - level < 0.16
            for j in range(i + 1, min(n, i + 6)))
        if not decays:
            continue
        j = i
        while j < n and t[j] - t[i] <= 2.5 and y[j] - level > 0.20 \
                and j - i < 3:
            trans[j] = True
            j += 1
    return trans


# ---------------------------------------------------------------- bins

def make_bins(t, y):
    """Robust time bins: (bin_time, level, weight)."""
    if not t:
        return []
    span = t[-1] - t[0]
    width = max(0.75, span / 36.0) if span > 0 else 1.0
    groups = {}
    for ti, yi in zip(t, y):
        idx = int((ti - t[0]) / width)
        groups.setdefault(idx, []).append((ti, yi))
    bins = [([p[0] for p in groups[k]], [p[1] for p in groups[k]])
            for k in sorted(groups)]
    out = []
    for bt, by in bins:
        if len(by) <= 3:
            level = median(by)
        else:
            s = sorted(by)
            k = int(0.2 * len(s))
            core = s[k: len(s) - k] if len(s) - 2 * k >= 1 else s
            level = sum(core) / len(core)
        out.append((median(bt), level, math.sqrt(min(len(by), 9))))
    return out


# ------------------------------------------------------------- fitting

def fit_basis(bins, basis, scale):
    """Robust weighted fit z = c + d*basis.  Returns (cost, c, d).

    Cost is a capped quadratic (cap at 3*scale) so a few transient or
    recurring-level bins cannot dominate the comparison.
    """
    sw = sx = sz = sxx = sxz = 0.0
    for (_, z, w), x in zip(bins, basis):
        ww = w * w
        sw += ww
        sx += ww * x
        sz += ww * z
        sxx += ww * x * x
        sxz += ww * x * z
    det = sw * sxx - sx * sx
    if abs(det) < 1e-12 or sw <= 0:
        c = sz / sw if sw > 0 else 0.0
        d = 0.0
    else:
        d = (sw * sxz - sx * sz) / det
        c = (sz - d * sx) / sw
    # Two IRLS rounds with Huber weights for stability.
    for _ in range(2):
        sw = sx = sz = sxx = sxz = 0.0
        for (_, z, w), x in zip(bins, basis):
            r = z - (c + d * x)
            hw = 1.0 if abs(r) <= 1.5 * scale else 1.5 * scale / abs(r)
            ww = w * w * hw
            sw += ww
            sx += ww * x
            sz += ww * z
            sxx += ww * x * x
            sxz += ww * x * z
        det = sw * sxx - sx * sx
        if abs(det) < 1e-12 or sw <= 0:
            break
        d = (sw * sxz - sx * sz) / det
        c = (sz - d * sx) / sw
    kk = 6.0 * scale
    cost = 0.0
    for (_, z, w), x in zip(bins, basis):
        r = abs(z - (c + d * x))
        cost += w * w * (r * r if r <= kk else 2.0 * kk * r - kk * kk)
    return cost, c, d


def shape_bases(bins, onset, t_end):
    """Yield (label, basis, n_params) for each candidate shape."""
    ts = [b[0] for b in bins]
    for ramp in (0.1, 2.0, 5.0, 10.0, 16.0):
        yield ("step_stable",
               [min(1.0, max(0.0, (t - onset) / ramp)) for t in ts], 3)
    denom = max(t_end - onset, 1e-9)
    for p in (0.55, 0.8, 1.0, 1.35, 1.7):
        yield ("sustained_rise",
               [0.0 if t <= onset else ((t - onset) / denom) ** p
                for t in ts], 3)
    for up in (1.0, 3.0, 6.0, 10.0):
        for down in (3.0, 7.0, 12.0, 20.0):
          for plat in (0.0, 3.0):
            basis = []
            for t in ts:
                if t <= onset:
                    basis.append(0.0)
                elif t < onset + up:
                    basis.append((t - onset) / up)
                elif t < onset + up + plat:
                    basis.append(1.0)
                elif t < onset + up + plat + down:
                    basis.append(1.0 - (t - onset - up - plat) / down)
                else:
                    basis.append(0.0)
            # Recovery must be visible: last bins back near baseline.
            if basis[-1] <= 0.30:
                yield ("spike_recovery", basis, 4)


def _smooth(vals):
    out = []
    for i in range(len(vals)):
        num = den = 0.0
        for j, w in ((i - 1, 1.0), (i, 2.0), (i + 1, 1.0)):
            if 0 <= j < len(vals):
                num += w * vals[j]
                den += w
        out.append(num / den)
    return out


def classify_bins(bins, t_first, t_last):
    """Best change model vs constant.  Returns dict or None.

    Bin levels and every candidate basis get the same light
    [1,2,1]/4 smoothing, which suppresses daily/weekly cycles and
    recurring operating levels without biasing the shape comparison.
    """
    if len(bins) < 6:
        return None
    raw = [b[1] for b in bins]
    sm = _smooth(raw)
    bins = [(b[0], sm[i], b[2]) for i, b in enumerate(bins)]
    def _scale(zs):
        diffs = [abs(zs[i + 1] - zs[i]) for i in range(len(zs) - 1)]
        return 1.4826 * median(diffs) / math.sqrt(2.0) if diffs else 0.08
    # Smoothing shrinks point noise but not cycle/recurring-level
    # wander, so floor the scale by the unsmoothed estimate.
    scale = max(_scale(sm), 0.55 * _scale(raw))
    scale = min(max(scale, 0.012), 0.22)
    cost0, c0, _ = fit_basis(bins, [0.0] * len(bins), scale)
    span = t_last - t_first
    width = max(0.75, span / 36.0) if span > 0 else 1.0
    # Confirmed changes have >=6 readings over >=10 days before onset
    # and >=7 readings over >=14 days at/after it; keep the grid a
    # little inside those bounds.
    lo = t_first + 9.0
    hi = t_last - 12.0
    if hi <= lo:
        lo, hi = t_first, t_last
    onsets = []
    o = lo
    while o <= hi + 1e-9:
        onsets.append(o)
        o += max(width / 2.0, span / 72.0)
    pen = scale * scale * math.log(max(len(bins), 3))
    best = None
    by_label = {}
    profile = []
    for onset in onsets:
        for label, basis, k in shape_bases(bins, onset, t_last):
            if max(basis) < 0.55:
                continue
            basis = _smooth(basis)
            cost, c, d = fit_basis(bins, basis, scale)
            if d <= 0:
                continue
            score = cost + pen * k
            cand = {"label": label, "onset": onset, "c": c, "d": d,
                    "cost": cost, "score": score, "basis": basis}
            profile.append(cand)
            if label not in by_label or score < by_label[label]["score"]:
                by_label[label] = cand
            if best is None or score < best["score"]:
                best = cand
    if best is None:
        return None
    # Step vs rise tie-break on the end segment: a step plateau is
    # flat at the end, a sustained rise is still climbing there.
    if best["label"] in ("step_stable", "sustained_rise"):
        other = by_label.get(
            "sustained_rise" if best["label"] == "step_stable"
            else "step_stable")
        if other is not None and other["score"] <= best["score"] + 6 * pen:
            end_level = median([b[1] for b in bins[-4:]])
            mid = [b[1] for b in bins
                   if t_last - 18.0 <= b[0] <= t_last - 9.0]
            if mid:
                climb = end_level - median(mid)
                if best["label"] == "step_stable" and \
                        climb > 0.30 * max(best["d"], 1e-9):
                    best = other
                elif best["label"] == "sustained_rise" and \
                        climb < 0.05 * max(best["d"], 1e-9):
                    best = other
    # Onset profile: for gradual shapes the best-fitting onset sits
    # late; take the earliest onset of the same label whose score is
    # within a small margin of the best (a profile-likelihood bound).
    early = [c for c in profile
             if c["label"] == best["label"]
             and c["score"] <= best["score"] + 0.8 * pen
             and c["d"] >= 0.65 * best["d"]
             and best["onset"] - 10.0 <= c["onset"] < best["onset"]]
    if early:
        chosen = min(early, key=lambda c: c["onset"])
        best = dict(best)
        best["onset"] = chosen["onset"]
        best["c"] = chosen["c"]
        best["d"] = chosen["d"]
    best["cost0"] = cost0
    best["scale"] = scale
    best["improve"] = cost0 - best["cost"]
    # Acceptance: sizeable against the measured noise (a quiet
    # series can carry a genuine step of well under 0.1 dex) and a
    # decisive fit improvement.
    d_min = max(0.06, 4.0 * scale)
    need = max(8.0 * pen, 0.14 * cost0)
    best["accepted"] = best["d"] >= d_min and best["improve"] >= need
    return best


def refine_onset(t, y, fit):
    """Blend model onset with the first sustained threshold crossing.

    The crossing of baseline + 25% of the fitted change (10% for a
    rise, which crosses a quarter long after departure), shifted
    back slightly, is an independent onset estimate; weighting it
    above the model onset reduces grid/shape bias.
    """
    onset, c, d, label = fit["onset"], fit["c"], fit["d"], fit["label"]
    if d <= 0:
        return onset
    bins = make_bins(t, y)
    if len(bins) < 6:
        return onset
    sm = _smooth([b[1] for b in bins])
    # A rise crosses a quarter of its total change long after it
    # departs, so use a tenth for it; step/spike use a quarter.
    thr = c + (0.10 if label == "sustained_rise" else 0.25) * d
    tc = None
    for i in range(len(bins)):
        if bins[i][0] < onset - 12.0:
            continue
        if sm[i] >= thr and sum(
                1 for j in range(i, min(len(bins), i + 3))
                if sm[j] >= thr) >= 2:
            tc = bins[i][0]
            break
    if tc is None:
        return onset
    # Ramp/concave shape fits place the model onset early; the
    # sustained crossing is the more direct evidence, so weight it
    # three to one (shifted back a day for bin smoothing).
    blended = 0.25 * onset + 0.75 * (tc - 1.0)
    return min(max(blended, onset - 8.0), onset + 8.0)


# ------------------------------------------------------------- rule C

def tail_departure(t, y, sigma):
    """Rule C candidate: (k, first_elevated_index) or None.

    ``t``/``y`` are active, glitch/transient-free readings.
    """
    n = len(y)
    if n < 12:
        return None
    for k in range(2, 6):
        suffix = y[n - k:]
        pre = y[:n - k]
        recent = pre[-max(10, len(pre) // 2):]
        base = median(recent)
        # A return to an earlier sustained high regime is not C.
        earlier_high = quantile(sorted(pre), 0.90)
        med_suf = median(suffix)
        clear = max(0.26, 3.5 * sigma)
        low = max(0.14, 2.0 * sigma)
        if med_suf - base < clear:
            continue
        if min(suffix) - base < low:
            continue
        if pre[-1] - base >= low:
            continue  # departure run is longer than k
        if med_suf <= earlier_high + 0.08 and \
                sum(1 for v in pre if v >= med_suf - 0.12) >= 3:
            continue  # recurring / earlier high regime
        # A decaying restart transient at the end is not C.
        if suffix[0] - suffix[-1] > 0.28 and suffix[-1] - base < clear:
            continue
        return k, n - k
    return None


# -------------------------------------------------------------- driver

def classify(timestamps, values):
    pts = []
    for t, v in zip(timestamps, values):
        try:
            t = float(t)
            v = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(t) and math.isfinite(v) and v > 0:
            pts.append((t, math.log10(v)))
    pts.sort()
    if len(pts) < 4:
        return "insufficient_data", None
    t_all = [p[0] for p in pts]
    y_all = [p[1] for p in pts]
    floor = floor_mask(y_all)
    active_idx = [i for i in range(len(pts)) if not floor[i]]
    if len(active_idx) < 15:
        return "insufficient_data", None
    t_act = [t_all[i] for i in active_idx]
    y_act = [y_all[i] for i in active_idx]
    if t_act[-1] - t_act[0] < 14.0:
        return "insufficient_data", None
    glitch = flag_glitches(t_act, y_act)
    gap_before = [False] * len(t_act)
    for pos, i in enumerate(active_idx):
        if pos == 0:
            continue
        prev = active_idx[pos - 1]
        if i - prev > 1 or t_act[pos] - t_act[pos - 1] >= 6.0:
            gap_before[pos] = True
    trans = flag_transients(t_act, y_act, glitch, gap_before)
    keep = [i for i in range(len(t_act)) if not glitch[i] and not trans[i]]
    t = [t_act[i] for i in keep]
    y = [y_act[i] for i in keep]
    if len(t) < 8:
        return "insufficient_data", None
    diffs = [abs(y[i + 1] - y[i]) for i in range(len(y) - 1)
             if t[i + 1] - t[i] <= 4.0]
    sigma = 1.4826 * median(diffs) / math.sqrt(2.0) if diffs else 0.08
    sigma = min(max(sigma, 0.02), 0.30)

    bins = make_bins(t, y)
    fit = classify_bins(bins, t_act[0], t_act[-1])

    # Rule C: only when no earlier change is confirmed.  If the best
    # change is confined to the tail, or there is no accepted change,
    # a clear 2-5 reading tail departure inside 7 days is
    # insufficient_data; an earlier confirmed change wins instead.
    tail = tail_departure(t, y, sigma)
    if tail is not None:
        k, first = tail
        # Time rule uses full active timestamps (glitches included).
        first_act_pos = keep[first]
        last_pre_time = t_act[first_act_pos - 1] \
            if first_act_pos > 0 else t[first]
        midpoint = 0.5 * (last_pre_time + t[first])
        if t_act[-1] - midpoint < 7.0:
            # An earlier confirmed change is judged on the pre-tail
            # series alone; the full-series fit may merely be bending
            # to reach the elevated tail.
            pre_bins = make_bins(t[:first], y[:first])
            pre_fit = classify_bins(pre_bins, t_act[0], t[first - 1]) \
                if first >= 10 else None
            if pre_fit is None or not pre_fit["accepted"]:
                return "insufficient_data", None
            fit = pre_fit

    if fit is None or not fit["accepted"]:
        return "no_change", None
    onset = refine_onset(t, y, fit)
    onset = min(max(onset, t_all[0]), t_all[-1])
    return fit["label"], round(float(onset), 3)


def main(argv=None):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    except OSError:
        names = []
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        label, onset = "insufficient_data", None
        try:
            with open(os.path.join(in_dir, name), "r",
                      encoding="utf-8") as fh:
                data = json.loads(fh.read().strip().splitlines()[0])
            label, onset = classify(data.get("timestamps", []),
                                    data.get("values", []))
        except Exception:
            label, onset = "insufficient_data", None
        if label not in LABELS_CHANGE:
            onset = None
        out = {"label": label, "onset_time": onset}
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
