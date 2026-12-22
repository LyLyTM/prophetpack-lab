"""Exact small-scale online bin packing under prophet, random-order,
adversarial-order-with-sample (AOS) and IID models.

Reconstruction of the setting of arXiv:2612.34286 (abstract only):
Learn-and-Execute with linear grouping from a small sample achieves
OPT + o(OPT) bins; one prior sample per distribution suffices in the
prophet model while no fixed number of moments does; random-order and
IID models have optimal competitive ratio 1.

Everything here is explicit and exact where claimed: item sizes are
integers over a capacity ``C`` (so size ``s`` means ``s/C`` of a bin),
expectations are ``Fraction`` objects obtained by enumerating every
realisation / sample / permutation class, and OPT is a subset DP.
Seeded simulations (benchmark only) are labelled as such there.

Policies
--------
- ``pack(seq, C, mode)``: Next/First/Best/Worst Fit online.
- ``harmonic(seq, C)``: Harmonic classes (1/(k+1), 1/k].
- ``slot_pack(actual, plan_sizes, C)``: Learn-and-Execute
  reconstruction.  The plan multiset (a sample, possibly linearly
  grouped / rescaled) is packed offline by First-Fit Decreasing into
  pattern bins; each planned item becomes an anonymous *slot* of its
  size in its pattern bin.  An arriving item takes the smallest free
  slot that fits it (and whose bin still has room); if none fits it
  falls back to Best-Fit into pattern bins, then to fresh bins.
  Pattern bins count even if they end up empty: reserving them is
  the price of the plan.
- ``home_pack(actual, plan_sizes, C)``: naive per-item reservation --
  item ``i`` may only use the pattern bin of its own sample ``i``.
  Included because it is the obvious first idea and it is bad.
- ``linear_group(sample, G)``: sort descending, split into ``G``
  equal-count groups, round every size up to its group maximum.
"""

from bisect import bisect_left
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import ceil


# ---------------------------------------------------------------- online rules

def pack(seq, C, mode="bf"):
    """Bins used by an online rule on ``seq`` (sizes over capacity C)."""
    loads = []
    for s in seq:
        if not (0 < s <= C):
            raise ValueError(f"item size {s} outside (0, {C}]")
        if mode == "nf":
            if loads and loads[-1] + s <= C:
                loads[-1] += s
            else:
                loads.append(s)
            continue
        cand = [i for i, l in enumerate(loads) if l + s <= C]
        if not cand:
            loads.append(s)
        elif mode == "ff":
            loads[cand[0]] += s
        elif mode == "bf":
            loads[max(cand, key=lambda i: loads[i])] += s
        elif mode == "wf":
            loads[min(cand, key=lambda i: loads[i])] += s
        else:
            raise ValueError(f"unknown mode {mode!r}")
    return len(loads)


def harmonic(seq, C):
    """Harmonic: class k = floor(C/s) holds sizes in (C/(k+1), C/k];
    each class gets dedicated bins holding at most k items."""
    bins = {}
    total = 0
    for s in seq:
        if not (0 < s <= C):
            raise ValueError(f"item size {s} outside (0, {C}]")
        k = max(1, C // s)
        lst = bins.setdefault(k, [])
        for i in range(len(lst)):
            if lst[i][0] < k and lst[i][1] + s <= C:
                lst[i][0] += 1
                lst[i][1] += s
                break
        else:
            lst.append([1, s])
            total += 1
    return total


def ffd_bins(sizes, C):
    """First-Fit Decreasing packing; returns list of bins (index lists).
    ``sizes`` may be Fractions (e.g. distribution means)."""
    order = sorted(range(len(sizes)), key=lambda i: -sizes[i])
    bins, loads = [], []
    for i in order:
        cand = [j for j, l in enumerate(loads) if l + sizes[i] <= C]
        if cand:
            j = max(cand, key=lambda j: loads[j])
            bins[j].append(i)
            loads[j] += sizes[i]
        else:
            bins.append([i])
            loads.append(sizes[i])
    return bins


def lower_bound(items, C):
    return ceil(sum(items) / C)


def opt_bins(items, C):
    """Exact OPT by subset DP (n <= 16 or so)."""
    n = len(items)
    if n == 0:
        return 0
    size = [0] * (1 << n)
    for mask in range(1, 1 << n):
        low = mask & (-mask)
        i = low.bit_length() - 1
        size[mask] = size[mask ^ low] + items[i]
    INF = n + 1
    dp = [INF] * (1 << n)
    dp[0] = 0
    for mask in range(1, 1 << n):
        sub = mask
        best = INF
        while sub:
            if size[sub] <= C and dp[mask ^ sub] + 1 < best:
                best = dp[mask ^ sub] + 1
            sub = (sub - 1) & mask
        dp[mask] = best
    return dp[(1 << n) - 1]


# ---------------------------------------------------------------- plan policies

def linear_group(sample, G):
    """Round sample sizes up within G equal-count groups (descending)."""
    s = sorted(sample, reverse=True)
    n = len(s)
    if G <= 0 or n == 0:
        return list(s)
    out = []
    for gi in range(G):
        grp = s[gi * n // G:(gi + 1) * n // G]
        if grp:
            out += [grp[0]] * len(grp)
    return out


def slot_pack(actual, plan_sizes, C):
    """Anonymous-slot Learn-and-Execute reconstruction (see module doc)."""
    bins = ffd_bins(plan_sizes, C)
    # free slots sorted by size: list of [slot_size, bin_index]
    slots = sorted([plan_sizes[i], j] for j, b in enumerate(bins) for i in b)
    slot_sizes = [sl[0] for sl in slots]
    loads = [0] * len(bins)
    extra = []
    for s in actual:
        placed = False
        start = bisect_left(slot_sizes, s)
        for t in range(start, len(slots)):
            j = slots[t][1]
            if loads[j] + s <= C:
                loads[j] += s
                del slots[t]
                del slot_sizes[t]
                placed = True
                break
        if placed:
            continue
        cand = [j for j, l in enumerate(loads) if l + s <= C]
        if cand:
            loads[max(cand, key=lambda j: loads[j])] += s
            continue
        cand = [k for k, l in enumerate(extra) if l + s <= C]
        if cand:
            extra[max(cand, key=lambda k: extra[k])] += s
        else:
            extra.append(s)
    return len(bins) + len(extra)


def home_pack(actual, plan_sizes, C):
    """Per-item reservation: item i only fits its own sample's bin."""
    if len(actual) != len(plan_sizes):
        raise ValueError("home_pack needs one plan size per item")
    bins = ffd_bins(plan_sizes, C)
    home = {}
    for j, b in enumerate(bins):
        for i in b:
            home[i] = j
    loads = [0] * len(bins)
    extra = []
    for i, s in enumerate(actual):
        j = home[i]
        if loads[j] + s <= C:
            loads[j] += s
            continue
        cand = [k for k, l in enumerate(extra) if l + s <= C]
        if cand:
            extra[max(cand, key=lambda k: extra[k])] += s
        else:
            extra.append(s)
    return len(bins) + len(extra)


# ---------------------------------------------------------------- order DP

def _order_dp(items, C, mode, kind):
    """Exact expected (kind='expected') or worst/best (kind='max'/'min')
    bins over all permutations of the multiset ``items``, for a rule
    whose state is the multiset of bin loads (bf/wf).  DP over
    (remaining counts, sorted loads); expectation is a Fraction."""
    if mode not in ("bf", "wf"):
        raise ValueError("order DP needs a load-multiset rule (bf/wf)")
    sizes = sorted(set(items))
    cnt0 = tuple(items.count(s) for s in sizes)

    @lru_cache(maxsize=None)
    def go(cnt, loads):
        if sum(cnt) == 0:
            return Fraction(len(loads))
        total = sum(cnt)
        vals = []
        for i, s in enumerate(sizes):
            if cnt[i] == 0:
                continue
            cand = [j for j, l in enumerate(loads) if l + s <= C]
            if cand:
                pick = (max if mode == "bf" else min)(cand, key=lambda j: loads[j])
                nl = list(loads)
                nl[pick] += s
            else:
                nl = list(loads) + [s]
            nc = list(cnt)
            nc[i] -= 1
            vals.append((cnt[i], go(tuple(nc), tuple(sorted(nl)))))
        if kind == "expected":
            return sum(Fraction(c, total) * v for c, v in vals)
        if kind == "max":
            return max(v for _, v in vals)
        return min(v for _, v in vals)

    return go(cnt0, ())


def expected_random_order(items, C, mode="bf"):
    return _order_dp(items, C, mode, "expected")


def adversarial_order(items, C, mode="bf"):
    return _order_dp(items, C, mode, "max")


def best_order(items, C, mode="bf"):
    return _order_dp(items, C, mode, "min")


# ---------------------------------------------------------------- prophet / IID

def prophet_expectations(dists, C):
    """Exact expectations in the prophet model.

    ``dists[i]`` is a list of ``(size, Fraction prob)`` for item i;
    items arrive in index order.  Enumerates every realisation and
    every one-sample-per-distribution draw.  Returns a dict of
    Fractions: opt, nf, ff, bf, harmonic, sample_slot, sample_home,
    mean_slot (plan built from the means -- all moment information of
    order 1, no sample), oracle_slot (plan = the realisation itself).
    """
    keys = ["opt", "nf", "ff", "bf", "harmonic",
            "sample_slot", "sample_home", "mean_slot", "oracle_slot"]
    tot = {k: Fraction(0) for k in keys}
    means = [sum(s * p for s, p in d) for d in dists]
    for actual_idx in product(*[range(len(d)) for d in dists]):
        pa = Fraction(1)
        actual = []
        for i, t in enumerate(actual_idx):
            actual.append(dists[i][t][0])
            pa *= dists[i][t][1]
        tot["opt"] += pa * opt_bins(actual, C)
        tot["nf"] += pa * pack(actual, C, "nf")
        tot["ff"] += pa * pack(actual, C, "ff")
        tot["bf"] += pa * pack(actual, C, "bf")
        tot["harmonic"] += pa * harmonic(actual, C)
        tot["mean_slot"] += pa * slot_pack(actual, means, C)
        tot["oracle_slot"] += pa * slot_pack(actual, actual, C)
        for samp_idx in product(*[range(len(d)) for d in dists]):
            ps = Fraction(1)
            samp = []
            for i, t in enumerate(samp_idx):
                samp.append(dists[i][t][0])
                ps *= dists[i][t][1]
            tot["sample_slot"] += pa * ps * slot_pack(actual, samp, C)
            tot["sample_home"] += pa * ps * home_pack(actual, samp, C)
    return tot


def iid_expectations(dist, n, C):
    """Exact expectations for n IID items from ``dist`` (no sample):
    opt, nf, ff, bf, harmonic by enumerating all sequences."""
    keys = ["opt", "nf", "ff", "bf", "harmonic"]
    tot = {k: Fraction(0) for k in keys}
    for idx in product(range(len(dist)), repeat=n):
        p = Fraction(1)
        seq = []
        for t in idx:
            seq.append(dist[t][0])
            p *= dist[t][1]
        tot["opt"] += p * opt_bins(seq, C)
        tot["nf"] += p * pack(seq, C, "nf")
        tot["ff"] += p * pack(seq, C, "ff")
        tot["bf"] += p * pack(seq, C, "bf")
        tot["harmonic"] += p * harmonic(seq, C)
    return tot
