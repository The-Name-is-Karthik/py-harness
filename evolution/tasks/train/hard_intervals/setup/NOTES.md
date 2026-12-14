# intervals.py
Intervals are `(start, end)` tuples of numbers.
- `merge_intervals(intervals)`: returns a sorted list of merged tuples. Intervals that overlap or touch (end == next start) merge. Input may be unsorted and must not be mutated. Empty -> `[]`. Any interval with start > end raises ValueError.
- `total_covered(intervals)`: total length of the union.
- `gaps(intervals, lo, hi)`: the uncovered sub-ranges inside `[lo, hi]` as a sorted list of tuples (empty list if `lo >= hi`).
