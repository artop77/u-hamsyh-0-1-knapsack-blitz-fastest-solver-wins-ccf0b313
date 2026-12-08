"""Exact 0/1 knapsack solver (Python 3.13, standard library only).

Reads one batch of cases from /input/<id>.in and writes one answer per
case to /output/<id>.out.  Answers are exact on every case: each case is
dispatched to the cheapest exact method for its shape.

Methods (all exact, all deterministic):
  * SWAR packed DP over capacities: one big integer holds a lane per
    capacity; a lane stores the best value of a subset whose weight is at
    most that capacity.  One item costs a shift, an add and a per-lane
    max, all in C.
  * SWAR packed DP over values: a lane per total value stores the
    minimum weight of a subset of that exact value (INF when none
    exists); the answer is the highest lane whose weight fits, read off
    with one guard-bit comparison.
  * Meet-in-the-middle on packed (weight, value) integers, Pareto
    pruned, combined with a two-pointer scan.
  * Branch-and-bound on ratio order with a fractional (Dantzig) bound,
    Martello-Toth style root reduction and a node budget; a
    meet-in-the-middle run is the exact backstop when the budget runs
    out, so the result stays exact.

Cheap exact reductions applied first: drop value-0 and overweight items,
an all-fit fast path, per-weight multiplicity pruning when the capacity
is small, and gcd scaling of the weights.
"""

import bisect
import os
import sys
from math import ceil, gcd

_INF = float("inf")


# --------------------------------------------------------------------- I/O

def solve_bytes(data):
    """Solve a whole batch given as raw input bytes; return [answers]."""
    nums = list(map(int, data.split()))
    if not nums:
        return []
    t = nums[0]
    p = 1
    out = []
    for _ in range(t):
        n = nums[p]
        wcap = nums[p + 1]
        p += 2
        if n == 0:
            out.append(0)
            continue
        flat = nums[p:p + 2 * n]
        p += 2 * n
        out.append(_solve_case(flat, wcap))
    return out


def _solve_case(flat, W):
    ws = flat[0::2]
    vs = flat[1::2]
    if W <= 0:
        return 0
    # All-fit fast path, C-level sums only.  Weights are >= 1, so a total
    # weight <= W means every item fits on its own.
    if sum(ws) <= W:
        return sum(vs)
    uw = []
    uv = []
    for w, v in zip(ws, vs):
        if w <= W and v > 0:
            uw.append(w)
            uv.append(v)
    n = len(uw)
    if n == 0:
        return 0
    tw = sum(uw)
    tv = sum(uv)
    if tw <= W:
        return tv
    # Weight-multiplicity pruning: with capacity W, at most W // w items
    # of weight w can ever be taken, so per weight keep only the most
    # valuable ones.  Exact: any solution using a dropped item can swap
    # in a kept one of the same weight without losing value.
    if W <= 4096 and n > W:
        uw, uv = _prune_multiplicity(uw, uv, W)
        n = len(uw)
        tw = sum(uw)
        tv = sum(uv)
        if tw <= W:
            return tv
    # Gcd scaling of weights (and capacity): feasible subsets unchanged.
    g = W
    for w in uw:
        g = gcd(g, w)
        if g == 1:
            break
    if g > 1:
        W //= g
        uw = [w // g for w in uw]
        tw //= g
    return _dispatch(uw, uv, W, tw, tv)


def _prune_multiplicity(ws, vs, W):
    groups = {}
    for w, v in zip(ws, vs):
        lst = groups.get(w)
        if lst is None:
            groups[w] = [v]
        else:
            lst.append(v)
    out_w = []
    out_v = []
    for w, vals in groups.items():
        k = W // w
        if len(vals) > k:
            vals.sort(reverse=True)
            vals = vals[:k]
        out_w.extend([w] * len(vals))
        out_v.extend(vals)
    return out_w, out_v


# ---------------------------------------------------------------- dispatch

def _dispatch(ws, vs, W, tw, tv):
    n = len(ws)
    cap_c = _INF
    val_c = _INF
    if W <= 4_000_000:
        cap_c = n * (W + 1) * (tv.bit_length() + 2)
    if tv <= 4_000_000:
        val_c = n * (tv + 1) * ((W + 2).bit_length() + 2)
    mitm_c = (1 << (n // 2 + 1)) * 100 if n <= 40 else _INF
    if cap_c <= val_c and cap_c <= mitm_c:
        return _dp_cap(ws, vs, W, tv)
    if val_c <= mitm_c:
        return _dp_val(ws, vs, W)
    if n <= 30:
        return _solve_small(ws, vs, W)
    return _dp_cap(ws, vs, W, tv) if cap_c <= val_c else _dp_val(ws, vs, W)


def _solve_small(ws, vs, W):
    """n <= 30: branch-and-bound first, meet-in-the-middle as backstop."""
    ans, done = _bnb(ws, vs, W, 350 if len(ws) <= 12 else 500)
    if done:
        return ans
    return _mitm(ws, vs, W, ans)


def _frac_ub(ws, vs, W):
    """Integer upper bound on the optimum: ceil of the fractional bound."""
    order = sorted(range(len(ws)), key=lambda i: -vs[i] / ws[i])
    rem = W
    tot = 0.0
    for i in order:
        wi = ws[i]
        if wi <= rem:
            tot += vs[i]
            rem -= wi
        else:
            tot += rem * vs[i] / wi
            break
    return int(ceil(tot)) + 1


# ------------------------------------------------- SWAR DP over capacity

def _dp_cap(ws, vs, W, tv):
    # Lane width from an upper bound on the optimum, not the total value.
    ub = tv if len(ws) <= 20 else _frac_ub(ws, vs, W)
    L = ub.bit_length() + 2
    lanes = W + 1
    mask = (1 << (L * lanes)) - 1
    rep = mask // ((1 << L) - 1)          # 1 in the low bit of each lane
    g1 = (1 << (L - 1)) * rep             # guard bit of each lane
    sh = L - 1
    dp = 0
    for w, v in zip(ws, vs):
        # cand[i] = dp[i-w] + v for i >= w, else 0: adding v to every lane
        # of dp and then shifting by w lanes does exactly that, because
        # lane i of dp holds the best value of a subset of weight <= i.
        cand = ((dp + v * rep) << (w * L)) & mask
        # per-lane max(dp, cand) via the guard-bit trick; sel marks the
        # lanes where dp >= cand, and the xor form selects in 3 ops.
        t = (dp | g1) - cand
        m = t & g1
        sel = m | (m - (m >> sh))
        dp = cand ^ ((dp ^ cand) & sel)
    return (dp >> (W * L)) & ((1 << L) - 1)


# ---------------------------------------------------- SWAR DP over values

def _dp_val(ws, vs, W):
    # Gcd scaling of values: lanes shrink, answer scaled back at the end.
    g = 0
    for v in vs:
        g = gcd(g, v)
    scale = 1
    if g > 1:
        scale = g
        vs = [v // g for v in vs]
    tv = sum(vs)
    B = (W + 2).bit_length()
    L = B + 2
    lanes = tv + 1
    mask = (1 << (L * lanes)) - 1
    rep = mask // ((1 << L) - 1)
    INF = (1 << B) - 1              # strictly above any feasible weight
    inf_rep = INF * rep
    g1 = (1 << (L - 1)) * rep      # min-lane guard bit of each lane
    sh = L - 1
    # Lane j holds the minimum weight of a subset of value exactly j, or
    # INF when no such subset exists.  Lane 0 starts at 0, the rest INF.
    # The min with dp re-saturates every lane to <= INF on its own, so no
    # separate clamping step is needed.
    dp = inf_rep - INF
    for w, v in zip(ws, vs):
        # Shift dp up by v lanes; the lanes shifted in below v would be
        # 0 (a phantom "weight 0"), so fill them with INF first.
        lowrep = rep & ((1 << (v * L)) - 1)
        cand = ((dp << (v * L)) | (INF * lowrep)) + w * rep
        cand &= mask
        # dp = per-lane min(dp, cand) via the guard-bit trick
        t = (dp | g1) - cand
        m = t & g1
        sel = m | (m - (m >> sh))
        dp = dp ^ ((dp ^ cand) & sel)
    # Largest j whose lane is <= W: compare dp against W + 1 per lane
    # with the same guard trick, then read the highest qualifying lane.
    thr = (W + 1) * rep
    t = (thr | g1) - dp
    m = t & g1
    sel = m | (m - (m >> sh))
    if not sel:
        return 0
    return ((sel.bit_length() - 1) // L) * scale


# ------------------------------------------------------- meet-in-the-middle

def _pareto(ws, vs, W, vb, vmask):
    """Packed (weight, value) Pareto frontier of one half.

    Packs one subset per integer (weight << vb) | value, so sorting the
    list sorts by weight, then value.  Pruning runs only when the list
    grows large or at the end; the intermediate lists are built by a
    single sorted merge of two already-sorted runs (Timsort, O(N)).
    """
    packs = [0]
    for w, v in zip(ws, vs):
        wp = w << vb
        packs = [p + wp + v for p in packs if (p >> vb) + w <= W]
        if len(packs) > 8192:
            packs = _prune_pareto(sorted(packs), vmask)
    return _prune_pareto(sorted(packs), vmask)


def _prune_pareto(packs, vmask):
    out = []
    bestv = -1
    for p in packs:
        v = p & vmask
        if v > bestv:
            out.append(p)
            bestv = v
    return out


def _mitm(ws, vs, W, incumbent=0):
    n = len(ws)
    if n == 0:
        return 0
    best = incumbent
    tv = sum(vs)
    vb = tv.bit_length() + 1
    vmask = (1 << vb) - 1
    half = n // 2
    A = _pareto(ws[:half], vs[:half], W, vb, vmask)
    B = _pareto(ws[half:], vs[half:], W, vb, vmask)
    vmax_b = B[-1] & vmask
    j = len(B) - 1
    # A is ascending in weight with strictly increasing value, so the
    # remaining capacity only shrinks: one two-pointer scan suffices.
    for a in A:
        va = a & vmask
        if va + vmax_b <= best:
            continue
        rem = W - (a >> vb)
        while j >= 0 and (B[j] >> vb) > rem:
            j -= 1
        if j < 0:
            break
        tot = va + (B[j] & vmask)
        if tot > best:
            best = tot
    return best


# --------------------------------------------------------- branch and bound

def _frac_scan(w, v, skip, cap):
    """Fractional (Dantzig) bound over ratio-ordered items, skipping one."""
    tot = 0.0
    rem = cap
    for idx in range(len(w)):
        if idx == skip:
            continue
        wi = w[idx]
        if wi <= rem:
            tot += v[idx]
            rem -= wi
        else:
            tot += rem * v[idx] / wi
            break
    return tot


def _bnb(ws, vs, W, budget):
    """Ratio-ordered DFS with a fractional bound and root core reduction.

    Returns (best_value, completed).  When the node budget runs out the
    returned value is still a valid feasible value, but not proven
    optimal; the caller then falls back to meet-in-the-middle.
    """
    n = len(ws)
    order = sorted(range(n), key=lambda i: -vs[i] / ws[i])
    w = [ws[i] for i in order]
    v = [vs[i] for i in order]
    # Greedy incumbent.
    best = 0
    rem = W
    for wi, vi in zip(w, v):
        if wi <= rem:
            best += vi
            rem -= wi
    # Core reduction at the root: an item is forced in when every
    # solution without it is worth less than the incumbent, forced out
    # when every solution with it is.  (Strict inequalities with a +1
    # float-safety margin, so the tests stay valid upper bounds.)
    forced_val = 0
    cap = W
    core_w = []
    core_v = []
    for j in range(n):
        if _frac_scan(w, v, j, W) + 1 <= best:
            forced_val += v[j]
            cap -= w[j]
            continue
        if v[j] + _frac_scan(w, v, j, W - w[j]) + 1 <= best:
            continue
        core_w.append(w[j])
        core_v.append(v[j])
    m = len(core_w)
    if m == 0:
        return forced_val, True
    pw = [0] * (m + 1)
    pv = [0] * (m + 1)
    for i in range(m):
        pw[i + 1] = pw[i] + core_w[i]
        pv[i + 1] = pv[i] + core_v[i]

    def frac_bound(i, rem):
        k = bisect.bisect_right(pw, pw[i] + rem, i, m + 1) - 1
        base = pv[k] - pv[i]
        if k < m:
            base += (pw[i] + rem - pw[k]) * core_v[k] / core_w[k]
        return base

    core_best = best - forced_val
    stack = [(0, cap, 0)]
    nodes = 0
    while stack:
        i, rem, val = stack.pop()
        nodes += 1
        if nodes > budget:
            return forced_val + core_best, False
        if i == m:
            if val > core_best:
                core_best = val
            continue
        # Martello-Toth style bound: fractional fill from i, plus the
        # trivial suffix-value bound is already inside it; prune only
        # when even the (float-safe) bound cannot beat the incumbent.
        if val + frac_bound(i, rem) + 1 <= core_best:
            continue
        wi = core_w[i]
        vi = core_v[i]
        stack.append((i + 1, rem, val))
        if wi <= rem:
            stack.append((i + 1, rem - wi, val + vi))
    return forced_val + core_best, True


# --------------------------------------------------------------------- main

def main(argv):
    if len(argv) >= 2:
        inpath = argv[1]
        outpath = argv[2] if len(argv) >= 3 else None
    else:
        # The process driver does not mount /input and /output; it hands
        # their host paths over as environment variables instead.  In a
        # container the mounts are real and the variables (when set) name
        # those same paths, so env-first with a /input fallback is right
        # in both worlds.
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        names = sorted(os.listdir(in_dir))
        inname = next(nm for nm in names if nm.endswith(".in"))
        inpath = os.path.join(in_dir, inname)
        outpath = os.path.join(out_dir, inname[:-3] + ".out")
    with open(inpath, "rb") as f:
        data = f.read()
    ans = solve_bytes(data)
    if outpath is None:
        sys.stdout.write("\n".join(map(str, ans)) + "\n")
        return
    outdir = os.path.dirname(outpath)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
    with open(outpath, "w") as f:
        f.write("\n".join(map(str, ans)))
        f.write("\n")


if __name__ == "__main__":
    main(sys.argv)
