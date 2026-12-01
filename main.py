#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads every ``*.in`` JSON line (``{"timestamps": [...], "values": [...]}``)
from ``MAKEFUN_INPUT_DIR`` (default ``/input``) and writes one
``{"label": ..., "onset_time": ...}`` JSON line per matching stem into
``MAKEFUN_OUTPUT_DIR`` (default ``/output``).

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Python 3.13 standard library only.

Method (all in log space, values are positive amplitudes):
  1. Split off low "floor" readings (inactive periods log a low floor
     level; isolated low readings amid activity are sensor glitches).
  2. Rules A/B: fewer than 15 active readings, or an active span under
     14 days, mean insufficient_data, whatever the shape.
  3. A spike is a bounded, multi-day elevated run that returns to the
     earlier baseline; a step is one lasting level shift; a rise is a
     level that keeps climbing to the end.  A single changepoint scan
     (flat/flat and flat/line, O(n) via prefix sums) locates the onset.
  4. Rule C: a clear departure confined to the last 2-5 readings,
     less than 7 days old, is insufficient_data, not a change.
  5. Otherwise no_change.
"""

import json
import math
import os
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

MIN_ACTIVE = 15          # rule A: fewer active readings -> insufficient
MIN_SPAN_DAYS = 14.0     # rule B: active span under this -> insufficient
MIN_PRE_COUNT = 6        # confirmed change: readings strictly before onset
MIN_PRE_SPAN = 10.0      # ... spanning at least this many days
MIN_POST_COUNT = 7       # confirmed change: readings at/after onset
MIN_POST_SPAN = 14.0     # ... spanning at least this many days
MIN_SHIFT = 0.18         # smallest level shift (log units) that counts
MAX_SSE_RATIO = 0.92     # changepoint must cut the flat-fit error this far


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def mad_sigma(xs, med=None):
    if not xs:
        return 0.0
    if med is None:
        med = median(xs)
    return 1.4826 * median([abs(x - med) for x in xs])


def rolling_median(xs, w=5):
    """Centred rolling median with an odd window; edges shrink."""
    n = len(xs)
    half = w // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(median(xs[lo:hi]))
    return out


# ---------------------------------------------------------------- floor split

def floor_split(t, logv):
    """Return a boolean active mask, or None when no floor is visible.

    The low cluster is found at the largest gap between consecutive
    sorted log-values.  A gap is trusted as a floor when the low
    readings recur through the series (a floor stretch or glitches
    come and go) and either form a run of 3+ consecutive lows, sit far
    below the active level, or leave only a short active burst (a
    rule-B case); a single low block at the start needs a very wide
    gap, so a plain step is not mistaken for a floor.
    """
    n = len(logv)
    if n < 8:
        return None
    s = sorted(logv)
    best_gap = 0.0
    best_i = -1
    for i in range(n - 1):
        lo_n = i + 1
        hi_n = n - lo_n
        if lo_n < 2 or hi_n < 8:
            continue
        if lo_n > int(0.8 * n):
            continue
        gap = s[i + 1] - s[i]
        if gap > best_gap:
            best_gap = gap
            best_i = i
    if best_i < 0 or best_gap < 0.35:
        return None
    log_thr = 0.5 * (s[best_i] + s[best_i + 1])
    # The low cluster must sit well below the high cluster's level:
    # recurring operating levels (e.g. 1.0 / 2.0) are both active, and
    # their low cluster is over half the high level.
    low_max = math.exp(s[best_i])
    high_med = math.exp(median(s[best_i + 1 :]))
    if low_max >= 0.5 * high_med:
        return None
    mask = [v > log_thr for v in logv]
    switches = 0
    prev = None
    for cur in mask:
        if prev is not None and cur != prev:
            switches += 1
        prev = cur
    max_low_run = 0
    run = 0
    for cur in mask:
        if not cur:
            run += 1
            max_low_run = max(max_low_run, run)
        else:
            run = 0
    hi_times = [t[i] for i in range(n) if mask[i]]
    hi_span = hi_times[-1] - hi_times[0] if hi_times else 0.0
    if switches >= 2:
        if max_low_run >= 3 or best_gap >= 1.0 or hi_span < MIN_SPAN_DAYS:
            return mask
        return None
    if best_gap >= 2.0 or hi_span < MIN_SPAN_DAYS:
        return mask
    return None


def split_active(t, v):
    """Return (active_times, active_log_values, active_times_all).

    active_times_all includes glitch timestamps: low readings whose
    immediate neighbours are both active (they count as active readings
    for rules A/B, though their values are floor noise).
    """
    n = len(t)
    logv = [math.log(x) if x > 0 else math.log(1e-12) for x in v]
    mask = floor_split(t, logv)
    if mask is None:
        mask = [True] * n
    ta, ya = [], []
    for i in range(n):
        if mask[i]:
            ta.append(t[i])
            ya.append(logv[i])
    glitch_times = []
    for i in range(n):
        if mask[i]:
            continue
        if 0 < i < n - 1 and mask[i - 1] and mask[i + 1]:
            glitch_times.append(t[i])
    all_times = sorted(ta + glitch_times)
    return ta, ya, all_times, len(ta) + len(glitch_times)


# ------------------------------------------------------------ spike detector

def detect_spike(ta, ya):
    """Find a bounded elevated run that returns to its baseline.

    Returns (onset_time, run_start_index) or None.
    """
    n = len(ya)
    if n < MIN_PRE_COUNT + MIN_POST_COUNT:
        return None
    base = median(ya)
    sm = rolling_median(ya, 5)
    # Peak from the smoothed series: a short spike is only a few
    # percent of the readings, so a percentile misses it.
    peak = max(sm)
    if peak - base < 0.35:
        return None
    thr = base + 0.5 * (peak - base)
    # Contiguous runs where the smoothed series stays elevated.
    runs = []
    i = 0
    while i < n:
        if sm[i] > thr:
            j = i
            while j + 1 < n and sm[j + 1] > thr:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    best = None
    for (i, j) in runs:
        if j - i + 1 < 3:
            continue
        if ta[j] - ta[i] < 2.0:
            continue
        run_med = median(ya[i : j + 1])
        if run_med - base < 0.4:
            continue
        pre = ya[:i]
        post = ya[j + 1 :]
        if len(pre) < MIN_PRE_COUNT or len(post) < MIN_POST_COUNT:
            continue
        if ta[i - 1] - ta[0] < MIN_PRE_SPAN:
            continue
        # Confirmation counts the post-ONSET group (spike + recovery):
        # at least 7 readings at or after onset spanning 14 days.
        if n - i < MIN_POST_COUNT or ta[-1] - ta[i] < MIN_POST_SPAN:
            continue
        pre_med = median(pre)
        post_med = median(post)
        if abs(post_med - pre_med) > 0.25:
            continue  # no return to the earlier baseline
        if abs(pre_med - base) > 0.25:
            continue
        # The run must end: recovery is observed after it.
        score = (run_med - base) * min(ta[j] - ta[i], 30.0)
        if best is None or score > best[0]:
            best = (score, i, j, run_med)
    if best is None:
        return None
    # Recurring operating levels make several similar runs; a spike is one.
    _, bi, _, bmed = best
    similar = 0
    for (i, j) in runs:
        if j - i + 1 < 3 or ta[j] - ta[i] < 2.0:
            continue
        if abs(median(ya[i : j + 1]) - bmed) <= 0.25:
            similar += 1
    if similar >= 2:
        return None
    return ta[bi]


# ------------------------------------------------------- changepoint scan

def is_unimodal(ts, ys, gap=0.20, min_side=5):
    """False when the values split into two clusters that alternate
    in time: recurring levels, not one level or one trend.  A clean
    split in value that is also clean in time (all lows before all
    highs) is a step or a rise, not two levels: sparse sampling alone
    leaves gaps in a rising series, so the time pattern decides."""
    if len(ys) < 2 * min_side:
        return True
    order = sorted(range(len(ys)), key=lambda k: ys[k])
    s = [ys[k] for k in order]
    best_gap = 0.0
    best_i = -1
    for i in range(len(s) - 1):
        if i + 1 < min_side or len(s) - (i + 1) < min_side:
            continue
        g = s[i + 1] - s[i]
        if g > best_gap:
            best_gap = g
            best_i = i
    if best_gap < gap:
        return True
    low_times = [ts[k] for k in order[: best_i + 1]]
    high_times = [ts[k] for k in order[best_i + 1 :]]
    first_high = min(high_times)
    late_lows = [x for x in low_times if x > first_high]
    return len(late_lows) < 3


def scan_change(ta, ya):
    """Best single changepoint under flat/flat and flat/line models.

    Returns (kind, split_index, shift) with kind in {"step", "rise"} or
    None.  O(n) via prefix sums; the post line is fit on time centred
    at the first reading.
    """
    n = len(ya)
    if n < MIN_PRE_COUNT + MIN_POST_COUNT:
        return None
    t0 = ta[0]
    u = [x - t0 for x in ta]
    # Prefix sums over log values and centred times.
    p1 = [0.0]  # sum y
    p2 = [0.0]  # sum y^2
    q1 = [0.0]  # sum u
    q2 = [0.0]  # sum u^2
    qy = [0.0]  # sum u*y
    for k in range(n):
        p1.append(p1[-1] + ya[k])
        p2.append(p2[-1] + ya[k] * ya[k])
        q1.append(q1[-1] + u[k])
        q2.append(q2[-1] + u[k] * u[k])
        qy.append(qy[-1] + u[k] * ya[k])

    def sse_flat(a, b):
        cnt = b - a
        if cnt <= 0:
            return 0.0
        s1 = p1[b] - p1[a]
        s2 = p2[b] - p2[a]
        val = s2 - s1 * s1 / cnt
        return val if val > 0.0 else 0.0

    def sse_line(a, b):
        cnt = b - a
        if cnt <= 1:
            return 0.0
        st = q1[b] - q1[a]
        stt = q2[b] - q2[a]
        sy = p1[b] - p1[a]
        sty = qy[b] - qy[a]
        syy = p2[b] - p2[a]
        den = cnt * stt - st * st
        if den <= 0.0:
            return sse_flat(a, b)
        slope = (cnt * sty - st * sy) / den
        if slope < 0.0:
            return sse_flat(a, b)
        inter = (sy - slope * st) / cnt
        val = syy - inter * sy - slope * sty
        return val if val > 0.0 else 0.0

    sse0 = sse_flat(0, n)
    step_cands = []  # (sse, i)
    rise_cands = []
    for i in range(n):
        pre_n = i
        post_n = n - i
        if pre_n < MIN_PRE_COUNT or post_n < MIN_POST_COUNT:
            continue
        if ta[i - 1] - ta[0] < MIN_PRE_SPAN:
            continue
        if ta[-1] - ta[i] < MIN_POST_SPAN:
            continue
        step_cands.append((sse_flat(0, i) + sse_flat(i, n), i))
        rise_cands.append((sse_flat(0, i) + sse_line(i, n), i))
    if not step_cands:
        return None
    step_cands.sort()
    rise_cands.sort()

    def shift_of(i):
        return median(ya[i:]) - median(ya[:i])

    best_step = None
    for (sse, i) in step_cands[:25]:
        if shift_of(i) < MIN_SHIFT:
            continue
        if sse > MAX_SSE_RATIO * sse0 and shift_of(i) < 0.30:
            continue
        if not is_unimodal(ta[:i], ya[:i]) or not is_unimodal(ta[i:], ya[i:]):
            continue  # recurring levels, not one lasting shift
        best_step = (sse, i)
        break
    best_rise = None
    for (sse, i) in rise_cands[:25]:
        if shift_of(i) < MIN_SHIFT:
            continue
        if sse > MAX_SSE_RATIO * sse0 and shift_of(i) < 0.30:
            continue
        if not is_unimodal(ta[:i], ya[:i]) or not is_unimodal(ta[i:], ya[i:]):
            continue  # the baseline, or the climb, is two levels
        best_rise = (sse, i)
        break
    # Decide step vs rise.  A rise keeps climbing: the late post
    # segment sits clearly above the early post segment.
    if best_rise is not None:
        ri = best_rise[1]
        rpost = ya[ri:]
        rthird = max(1, len(rpost) // 3)
        rm_early = median(rpost[:rthird])
        rm_late = median(rpost[-rthird:])
        rm_pre = median(ya[:ri])
        rise_gain = rm_late - rm_early
        if (
            rise_gain >= 0.15
            and rise_gain >= 0.15 * (rm_late - rm_pre)
            and (best_step is None or best_rise[0] < 0.95 * best_step[0])
        ):
            return ("rise", ri, median(rpost) - rm_pre)
    if best_step is not None:
        i = best_step[1]
        return ("step", i, shift_of(i))
    return None


def _solve3(a, b):
    """Solve a 3x3 linear system by Gaussian elimination; None if singular."""
    m = [row[:] + [b[k]] for k, row in enumerate(a)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            return None
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, 3):
            f = m[r][col] / m[col][col]
            for c in range(col, 4):
                m[r][c] -= f * m[col][c]
    x = [0.0, 0.0, 0.0]
    for r in (2, 1, 0):
        s = m[r][3] - sum(m[r][c] * x[c] for c in range(r + 1, 3))
        x[r] = s / m[r][r]
    return x


def kink_onset(ta, va):
    """Onset of a rise: the kink of a flat-then-linear fit in value space.

    The rise is linear in value, so the pre segment is a flat level
    and the post segment a line anchored at that level; the kink is
    where the rise starts.  O(n) via prefix sums.  A free pre-slope
    would eat the early rise, so the pre level is held flat.
    """
    n = len(va)
    if n < MIN_PRE_COUNT + MIN_POST_COUNT:
        return None
    t0 = ta[0]
    u = [x - t0 for x in ta]
    pv = [0.0]  # sum v
    pv2 = [0.0]  # sum v^2
    q1 = [0.0]  # sum u
    q2 = [0.0]  # sum u^2
    qv = [0.0]  # sum u*v
    for k in range(n):
        pv.append(pv[-1] + va[k])
        pv2.append(pv2[-1] + va[k] * va[k])
        q1.append(q1[-1] + u[k])
        q2.append(q2[-1] + u[k] * u[k])
        qv.append(qv[-1] + u[k] * va[k])
    best = None
    for i in range(n):
        if i < MIN_PRE_COUNT or n - i < MIN_POST_COUNT:
            continue
        if ta[i - 1] - ta[0] < MIN_PRE_SPAN:
            continue
        if ta[-1] - ta[i] < MIN_POST_SPAN:
            continue
        c0 = pv[i] / i
        sse_pre = pv2[i] - pv[i] * pv[i] / i
        cnt = n - i
        ut = u[i]
        sv = pv[n] - pv[i]
        svv = pv2[n] - pv2[i]
        su = q1[n] - q1[i]
        suu = q2[n] - q2[i]
        suv = qv[n] - qv[i]
        a = svv - 2.0 * c0 * sv + cnt * c0 * c0
        b = suv - ut * sv - c0 * (su - cnt * ut)
        c = suu - 2.0 * ut * su + cnt * ut * ut
        if c <= 0.0 or b <= 0.0:
            continue
        sse_post = a - b * b / c
        sse = (sse_pre if sse_pre > 0.0 else 0.0) + (
            sse_post if sse_post > 0.0 else 0.0
        )
        if best is None or sse < best[0]:
            best = (sse, i)
    if best is None:
        return None
    return ta[best[1]]


def rise_onset(ta, va, ya=None):
    """Onset of a rise: first sustained departure from the baseline.

    The baseline is the pre-rise median level; the departure is where
    the smoothed series leaves its envelope (median + 2.5 robust
    sigmas, at least 15%) and stays out.  The lag between the true
    onset and that crossing is undone with the local slope just after
    the crossing: onset = crossing - (envelope - level) / slope.
    A kinked-line fit supplies the slope window and a fallback.
    """
    tau_k = kink_onset(ta, va)
    if tau_k is None:
        return None
    i_k = ta.index(tau_k)
    level = median(va[:i_k])
    if ya is None:
        ya = [math.log(x) if x > 0 else math.log(1e-12) for x in va]
    sig = mad_sigma(ya[:i_k], median(ya[:i_k]))
    bar = level * math.exp(max(0.15, 2.5 * sig))
    sm = rolling_median(va, 5)
    j = None
    for k in range(len(ta) - 4):
        if all(sm[k + d] > bar for d in range(5)):
            j = k
            break
    if j is None:
        return tau_k
    # Local slope over the 15 days after the crossing.
    end = j
    while end < len(ta) and (ta[end] - ta[j] <= 15.0 or end - j < 5):
        end += 1
    xs = ta[j:end]
    ys = va[j:end]
    slope = 0.0
    if len(xs) >= 3:
        n2 = len(xs)
        sx = sum(xs)
        sy = sum(ys)
        sxx = sum(x * x for x in xs)
        sxy = sum(x * y for x, y in zip(xs, ys))
        den = n2 * sxx - sx * sx
        if den > 0.0:
            slope = (n2 * sxy - sx * sy) / den
    if slope > 0.0:
        lag = min((bar - level) / slope, 12.0)
        onset = ta[j] - lag
    else:
        onset = ta[j]
    return max(ta[0], min(ta[-1], onset))


def hockey_onset(ta, ya):
    """Onset of a rise: the knot of a continuous piecewise-linear fit.

    The pre segment may drift or cycle, so a flat pre-segment would
    place the onset too early; the knot is where the slope changes.
    O(n) via prefix sums; the hinge is max(0, u - u_tau).
    """
    n = len(ya)
    if n < MIN_PRE_COUNT + MIN_POST_COUNT:
        return None
    t0 = ta[0]
    u = [x - t0 for x in ta]
    p1 = [0.0]
    p2 = [0.0]
    q1 = [0.0]
    q2 = [0.0]
    qy = [0.0]
    for k in range(n):
        p1.append(p1[-1] + ya[k])
        p2.append(p2[-1] + ya[k] * ya[k])
        q1.append(q1[-1] + u[k])
        q2.append(q2[-1] + u[k] * u[k])
        qy.append(qy[-1] + u[k] * ya[k])
    n_tot = n
    su = q1[n_tot]
    suu = q2[n_tot]
    sy = p1[n_tot]
    suy = qy[n_tot]
    syy = p2[n_tot]
    best = None
    for i in range(n):
        if i < MIN_PRE_COUNT or n - i < MIN_POST_COUNT:
            continue
        if ta[i - 1] - ta[0] < MIN_PRE_SPAN:
            continue
        if ta[-1] - ta[i] < MIN_POST_SPAN:
            continue
        ut = u[i]
        cnt_post = n - i
        sh = (q1[n] - q1[i]) - cnt_post * ut
        shh = (q2[n] - q2[i]) - 2.0 * ut * (q1[n] - q1[i]) + cnt_post * ut * ut
        suh = (q2[n] - q2[i]) - ut * (q1[n] - q1[i])
        shy = (qy[n] - qy[i]) - ut * (p1[n] - p1[i])
        a = [[float(n_tot), su, sh], [su, suu, suh], [sh, suh, shh]]
        b = [sy, suy, shy]
        x = _solve3(a, b)
        if x is None:
            continue
        sse = syy - x[0] * sy - x[1] * suy - x[2] * shy
        if sse < 0.0:
            sse = 0.0
        if best is None or sse < best[0]:
            best = (sse, i)
    if best is None:
        return None
    return ta[best[1]]


def refine_rise_onset(ta, ya, split_i, m_pre, shift):
    """Walk back from the scan split to where the rise first departs."""
    lo = max(0, split_i - 40)
    sm = rolling_median(ya, 3)
    bar = m_pre + 0.25 * shift
    j = split_i
    while j > lo and sm[j - 1] > bar:
        j -= 1
    if j < split_i:
        return ta[j]
    return ta[split_i]


# ------------------------------------------------------------------ rule C

def rule_c_tail(ta, ya, all_times=None):
    """True when only the last 2-5 active readings depart, recently."""
    n = len(ya)
    if n < MIN_ACTIVE + 2:
        return False
    base_vals = ya[:-5]
    base = median(base_vals)
    sig = mad_sigma(base_vals, base)
    delta = max(0.25, 2.5 * sig)
    for k in (2, 3, 4, 5):
        tail = ya[-k:]
        if len(tail) < 2:
            continue
        if any(y <= base + delta for y in tail):
            continue
        # The departure must START at the tail: the reading just
        # before it sits at the baseline, else the change is older
        # than the tail (a rise or step the scan somehow missed).
        if ya[-k - 1] > base + delta:
            continue
        # The tail must be a fresh departure, not a return to an old high.
        tail_med = median(tail)
        earlier = ya[:-k]
        if earlier:
            early_med = median(earlier[: max(1, len(earlier) // 4)])
            if abs(tail_med - early_med) < 0.20 and abs(
                tail_med - base
            ) > 0.20:
                # It matches an earlier high regime: not a new departure.
                if abs(early_med - base) > 0.30:
                    continue
        # Time math uses the full active timestamps (glitches included).
        times = all_times if all_times else ta
        t_last = times[-1]
        t_first_tail = ta[-k]
        before = [x for x in times if x < t_first_tail]
        if not before:
            continue
        t_last_pre = before[-1]
        mid = 0.5 * (t_last_pre + t_first_tail)
        if t_last - mid < 7.0:
            return True
    return False


# ---------------------------------------------------------------- classify

def classify(t, v):
    if len(t) < 4 or len(t) != len(v):
        return ("insufficient_data", None)
    ta, ya, all_times, n_active = split_active(t, v)
    if n_active < MIN_ACTIVE:
        return ("insufficient_data", None)
    if not all_times or all_times[-1] - all_times[0] < MIN_SPAN_DAYS:
        return ("insufficient_data", None)

    spike_onset = detect_spike(ta, ya)
    if spike_onset is not None:
        return ("spike_recovery", spike_onset)

    change = scan_change(ta, ya)
    if change is not None:
        kind, i, shift = change
        m_pre = median(ya[:i])
        if kind == "rise":
            va = [math.exp(y) for y in ya]
            onset = rise_onset(ta, va, ya)
            if onset is None:
                onset = hockey_onset(ta, ya)
            if onset is None:
                onset = refine_rise_onset(ta, ya, i, m_pre, shift)
            return ("sustained_rise", onset)
        onset = 0.5 * (ta[i - 1] + ta[i])
        return ("step_stable", onset)

    if rule_c_tail(ta, ya, all_times):
        return ("insufficient_data", None)
    return ("no_change", None)


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.loads(fh.read())
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    label, onset = classify(t, v)
    if onset is not None:
        onset = min(max(onset, t[0]), t[-1])
    result = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(result) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(
        fn for fn in os.listdir(in_dir) if fn.endswith(".in")
    )
    for fn in names:
        stem = fn[: -len(".in")]
        process_file(
            os.path.join(in_dir, fn),
            os.path.join(out_dir, stem + ".out"),
        )


if __name__ == "__main__":
    main()
