def merge_intervals(intervals):
    for s, e in intervals:
        if s > e:
            raise ValueError('start > end')
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def total_covered(intervals):
    return sum(e - s for s, e in merge_intervals(intervals))


def gaps(intervals, lo, hi):
    if lo >= hi:
        return []
    out = []
    cur = lo
    for s, e in merge_intervals(intervals):
        if e <= cur:
            continue
        if s >= hi:
            break
        if s > cur:
            out.append((cur, s))
        cur = max(cur, e)
        if cur >= hi:
            break
    if cur < hi:
        out.append((cur, hi))
    return out
