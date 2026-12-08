import os
from bisect import bisect_right

INF = 10 ** 30


def solve_cap_list(items, W):
    dp = [0] * (W + 1)
    for wt, val in items:
        for c in range(W, wt - 1, -1):
            nv = dp[c - wt] + val
            if nv > dp[c]:
                dp[c] = nv
    return max(dp)


def solve_val_list(items, W):
    tot = 0
    for _, v in items:
        tot += v
    dp = [INF] * (tot + 1)
    dp[0] = 0
    for wt, val in items:
        for v in range(tot, val - 1, -1):
            nw = dp[v - val] + wt
            if nw < dp[v]:
                dp[v] = nw
    best = 0
    for v in range(tot + 1):
        if dp[v] <= W:
            best = v
    return best


def enum_half(part, W):
    subs = [(0, 0)]
    for wt, val in part:
        subs += [(w + wt, v + val) for (w, v) in subs if w + wt <= W]
    subs.sort()
    pr = []
    mv = -1
    for w, v in subs:
        if v > mv:
            pr.append((w, v))
            mv = v
    return pr


def solve_mitm(items, W):
    n = len(items)
    h = n // 2
    left = enum_half(items[:h], W)
    right = enum_half(items[h:], W)
    rw = [w for w, _ in right]
    best = 0
    for w, v in left:
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            t = v + right[i][1]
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


def prune(items):
    # drop dominated: sorted by weight asc, value desc; keep if value beats
    # every lighter-or-equal item seen so far
    items.sort(key=lambda p: (p[0], -p[1]))
    out = []
    mv = -1
    for w, v in items:
        if v > mv:
            out.append((w, v))
            mv = v
    return out


def solve_case(items, W):
    # items: raw (weight, value) pairs
    usable = [(w, v) for (w, v) in items if w <= W and v > 0]
    if not usable or W <= 0:
        return 0
    usable = prune(usable)
    n = len(usable)
    tw = 0
    tv = 0
    for w, v in usable:
        tw += w
        tv += v
    if tw <= W:
        return tv
    if n == 1:
        return usable[0][1]
    cap_cost = n * W if n * W <= 2000000 else None
    val_cost = n * tv if n * tv <= 2000000 else None
    mitm_cost = (1 << (n // 2 + 3)) if n <= 30 else None
    best = None
    method = None
    for cost, m in ((mitm_cost, 0), (cap_cost, 1), (val_cost, 2)):
        if cost is not None and (best is None or cost < best):
            best = cost
            method = m
    if method == 0:
        return solve_mitm(usable, W)
    if method == 1:
        return solve_cap_list(usable, W)
    if method == 2:
        return solve_val_list(usable, W)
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
