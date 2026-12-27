import math
import os
import sys
sys.setrecursionlimit(10000)

def solve_one(U, masks):
    full = (1 << U) - 1
    masks = list({m for m in masks if m})
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    # remove dominated sets (subset of another), largest first
    masks.sort(key=lambda m: -m.bit_count())
    kept = []
    for m in masks:
        for k in kept:
            if m & ~k == 0:
                break
        else:
            kept.append(m)
    masks = kept
    M = len(masks)
    sizes = sorted((m.bit_count() for m in masks), reverse=True)
    max_size = sizes[0]

    elem_sets = [[] for _ in range(U)]
    for i, m in enumerate(masks):
        mm = m
        while mm:
            b = mm & -mm
            elem_sets[b.bit_length() - 1].append(i)
            mm ^= b
    co = [0] * U
    for e in range(U):
        u = 0
        for i in elem_sets[e]:
            u |= masks[i]
        co[e] = u
    elem_order = sorted(range(U), key=lambda e: len(elem_sets[e]))
    elem_bit = [1 << e for e in elem_order]
    co_ordered = [co[e] for e in elem_order]
    cand_ordered = [elem_sets[e] for e in elem_order]

    # plain greedy upper bound
    uncovered = full
    ub = 0
    while uncovered:
        best_gain = -1
        best_mask = 0
        for m in masks:
            g = (m & uncovered).bit_count()
            if g > best_gain:
                best_gain = g
                best_mask = m
        uncovered &= ~best_mask
        ub += 1

    def packing_lb(uncovered):
        blocked = 0
        cnt = 0
        for bit, c in zip(elem_bit, co_ordered):
            if uncovered & bit and not (blocked & bit):
                cnt += 1
                blocked |= c
        return cnt

    # lower bounds: packing, ceil(U/max), largest-sizes sum, dual ascent
    lb = packing_lb(full)
    lb = max(lb, -(-U // max_size))
    s = 0
    for i, sz in enumerate(sizes):
        s += sz
        if s >= U:
            lb = max(lb, i + 1)
            break
    if lb >= ub:
        return ub
    slack = [1.0] * M
    total = 0.0
    for e in elem_order:
        cand = elem_sets[e]
        w = min(slack[i] for i in cand)
        if w > 1e-12:
            total += w
            for i in cand:
                slack[i] -= w
    lb = max(lb, math.ceil(total - 1e-9))
    if lb >= ub:
        return ub

    fail_memo = {}

    def can(uncovered, k):
        if uncovered == 0:
            return True
        if k == 1:
            for m in masks:
                if uncovered & ~m == 0:
                    return True
            return False
        max_gain = 0
        for m in masks:
            g = (m & uncovered).bit_count()
            if g > max_gain:
                max_gain = g
        if -(-uncovered.bit_count() // max_gain) > k:
            return False
        if packing_lb(uncovered) > k:
            return False
        prev = fail_memo.get(uncovered)
        if prev is not None and prev >= k:
            return False
        # rarest uncovered element first in elem_order = fewest candidates
        chosen = None
        for bit, cand in zip(elem_bit, cand_ordered):
            if uncovered & bit:
                chosen = cand
                break
        branches = sorted((masks[i] & uncovered for i in chosen),
                            key=lambda cm: -cm.bit_count())
        tried = []
        for cm in branches:
            dominated = False
            for tm in tried:
                if cm & ~tm == 0:
                    dominated = True
                    break
            if dominated:
                continue
            tried.append(cm)
            if can(uncovered & ~cm, k - 1):
                return True
        if prev is None or k > prev:
            fail_memo[uncovered] = k
        return False

    for k in range(lb, ub):
        if can(full, k):
            return k
    return ub

def solve_batch(data):
    if not data:
        return ""
    pos = 0
    T = data[pos]; pos += 1
    out = []
    for _ in range(T):
        if pos >= len(data):
            break
        U = data[pos]; M = data[pos + 1]; pos += 2
        masks = []
        for _ in range(M):
            k = data[pos]; pos += 1
            mask = 0
            for _ in range(k):
                mask |= 1 << data[pos]; pos += 1
            masks.append(mask)
        out.append(str(solve_one(U, masks)))
    return "\n".join(out) + "\n"

def main():
    # Graders: read the single /input/<id>.in, write /output/<id>.out.
    # Locally (no /input), fall back to stdin/stdout.
    try:
        names = [n for n in os.listdir("/input") if n.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = names[0]
        with open(os.path.join("/input", name), "rb") as f:
            data = list(map(int, f.read().split()))
        result = solve_batch(data)
        os.makedirs("/output", exist_ok=True)
        with open(os.path.join("/output", name[:-3] + ".out"), "w") as f:
            f.write(result)
    else:
        data = list(map(int, sys.stdin.buffer.read().split()))
        sys.stdout.write(solve_batch(data))

if __name__ == "__main__":
    main()
