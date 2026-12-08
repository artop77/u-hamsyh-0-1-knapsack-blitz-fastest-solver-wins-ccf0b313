import os
from bisect import bisect_right

INF = 10 ** 30


def _repunit(lanes, B):
    # integer with a 1 in bit 0 of every B-bit lane
    return ((1 << (lanes * B)) - 1) // ((1 << B) - 1)


def _max_lane(a, b, H, B):
    # per-lane max of packed unsigned lanes (lane values < 2**(B-1))
    g = ((a | H) - b) & H
    m = g | (g - (g >> (B - 1)))
    return (a & m) | (b & ~m)


def _min_lane(a, b, H, B):
    # per-lane min of packed unsigned lanes (lane values < 2**(B-1))
    g = ((b | H) - a) & H
    m = g | (g - (g >> (B - 1)))
    return (a & m) | (b & ~m)


def _max_lane_value(dp, lanes, B, H):
    # max over all lanes, by halving folds
    n = lanes
    while n > 1:
        k = (n + 1) // 2
        low = dp & ((1 << (k * B)) - 1)
        high = dp >> (k * B)
        dp = _max_lane(low, high, H, B)
        n = k
    return dp


def _min_lane_value(x, lanes, B, H, inf):
    # min over all lanes, by halving folds; lanes missing from the short
    # half are padded with INF (0 would be wrong: min with 0 is 0)
    n = lanes
    while n > 1:
        k = (n + 1) // 2
        low = x & ((1 << (k * B)) - 1)
        high = x >> (k * B)
        m = n - k
        if m < k:
            pad = inf * _repunit(k - m, B) << (m * B)
            high = high | pad
        x = _min_lane(low, high, H, B)
        n = k
    return x


def solve_cap_swar(items, W):
    # dp[w] = max value with exact weight w, packed one lane per weight.
    # Lane values stay < 2**(B-1); unreachable lanes hold 0, which is safe:
    # every stored lane value is the value of some feasible subset, and every
    # feasible subset's value appears in some lane, so the max over lanes is
    # the optimum.
    vmax = 0
    mval = 0
    for _, v in items:
        vmax += v
        if v > mval:
            mval = v
    B = (vmax + mval).bit_length() + 1
    lanes = W + 1
    R = _repunit(lanes, B)
    H = R << (B - 1)
    FULL = (1 << (lanes * B)) - 1
    dp = 0
    ge_cache = {}
    for wt, val in items:
        sh = wt * B
        ones_ge = ge_cache.get(wt)
        if ones_ge is None:
            ones_ge = R & ~((1 << sh) - 1)
            ge_cache[wt] = ones_ge
        added = ((dp << sh) & FULL) + val * ones_ge
        dp = _max_lane(dp, added, H, B)
    return _max_lane_value(dp, lanes, B, H)


def solve_val_swar(items, W):
    # dp[v] = min weight to reach value v, packed one lane per value.
    # INF = total weight + 1 beats every real lane; B is sized so even
    # INF + max weight stays below 2**(B-1), keeping the lane compare exact.
    tot_v = 0
    tot_w = 0
    maxw = 0
    for w, v in items:
        tot_v += v
        tot_w += w
        if w > maxw:
            maxw = w
    B = (tot_w + 2 * maxw + 1).bit_length() + 1
    lanes = tot_v + 1
    R = _repunit(lanes, B)
    H = R << (B - 1)
    FULL = (1 << (lanes * B)) - 1
    inf = tot_w + 1
    dp = inf * (R - 1)  # lane 0 = 0, all other lanes = INF
    ge_cache = {}
    for wt, val in items:
        ent = ge_cache.get(val)
        if ent is None:
            sh = val * B
            ones_ge = R & ~((1 << sh) - 1)
            # lanes below val stay INF (neutral for min); 0 would clobber dp
            ent = (sh, ones_ge, inf * (R & ((1 << sh) - 1)))
            ge_cache[val] = ent
        sh, ones_ge, inf_lt = ent
        added = ((dp << sh) & FULL) + wt * ones_ge + inf_lt
        dp = _min_lane(dp, added, H, B)
    # largest v with lane <= W, by halving search with fold-min
    base = 0
    n = lanes
    while n > 1:
        k = (n + 1) // 2
        high = dp >> (k * B)
        if _min_lane_value(high, n - k, B, H, inf) <= W:
            dp = high
            base += k
            n = n - k
        else:
            dp = dp & ((1 << (k * B)) - 1)
            n = k
    return base


def enum_half(part, W):
    subs = [(0, 0)]
    for wt, val in part:
        subs += [(w + wt, v + val) for (w, v) in subs if w + wt <= W]
    subs.sort()
    pr_w = []
    pr_v = []
    mv = -1
    for w, v in subs:
        if v > mv:
            pr_w.append(w)
            pr_v.append(v)
            mv = v
    return pr_w, pr_v


def solve_mitm(items, W):
    n = len(items)
    h = n // 2
    lw, lv = enum_half(items[:h], W)
    rw, rv = enum_half(items[h:], W)
    # bisect from the smaller pruned list into the larger one
    if len(lw) > len(rw):
        lw, lv, rw, rv = rw, rv, lw, lv
    best = 0
    for w, v in zip(lw, lv):
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            t = v + rv[i]
            if t > best:
                best = t
    return best


def solve_frontier(items, W):
    front = [(0, 0)]
    for wt, val in items:
        new = [(w + wt, v + val) for (w, v) in front if w + wt <= W]
        merged = sorted(front + new)
        pr = []
        mv = -1
        for w, v in merged:
            if v > mv:
                pr.append((w, v))
                mv = v
        front = pr
    return front[-1][1] if front else 0


def solve_case(items, W):
    # Safe reductions only: weight > W never usable; value 0 never helps.
    # NOTE: pairwise item dominance is NOT valid for 0/1 knapsack
    # (e.g. (4,40) vs (6,30), W=10: optimum 70 uses both), so no prune.
    usable = []
    tw = 0
    tv = 0
    maxv = 0
    maxw = 0
    for (w, v) in items:
        if w <= W and v > 0:
            usable.append((w, v))
            tw += w
            tv += v
            if v > maxv:
                maxv = v
            if w > maxw:
                maxw = w
    if not usable or W <= 0:
        return 0
    n = len(usable)
    if tw <= W:
        return tv
    if n == 1:
        return usable[0][1]
    # Exact cost model (work units): SWAR ~10 big-int ops of lanes*B/64
    # machine words per item; MITM ~2**(n/2) Python-level subset steps
    # (1 Python step ~ 100 C word ops).
    cap_cost = None
    if n * W <= 2000000:
        bcap = (tv + maxv).bit_length() + 1
        cap_cost = 10 * n * (W + 1) * bcap // 64
    val_cost = None
    if n * tv <= 2000000:
        bval = (tw + 2 * maxw + 1).bit_length() + 1
        val_cost = (10 * n + 12) * (tv + 1) * bval // 64
    mitm_cost = (1 << (n // 2)) * 3000 if n <= 30 else None
    best = None
    method = None
    for cost, m in ((mitm_cost, 0), (cap_cost, 1), (val_cost, 2)):
        if cost is not None and (best is None or cost < best):
            best = cost
            method = m
    if method == 0:
        return solve_mitm(usable, W)
    if method == 1:
        return solve_cap_swar(usable, W)
    if method == 2:
        return solve_val_swar(usable, W)
    return solve_frontier(usable, W)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    name = names[0]
    with open(in_dir + "/" + name, "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    p = 0
    t = nums[p]
    p += 1
    out = []
    for _ in range(t):
        n = nums[p]
        W = nums[p + 1]
        p += 2
        items = []
        for _ in range(n):
            items.append((nums[p], nums[p + 1]))
            p += 2
        out.append(str(solve_case(items, W)))
    os.makedirs(out_dir, exist_ok=True)
    with open(out_dir + "/" + name[:-3] + ".out", "w") as f:
        f.write("\n".join(out))
        f.write("\n")


if __name__ == "__main__":
    main()
