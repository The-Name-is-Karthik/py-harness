import pytest
from intervals import gaps, merge_intervals, total_covered


def test_merge_basic_and_touching():
    assert merge_intervals([(5, 8), (1, 3), (3, 4)]) == [(1, 4), (5, 8)]
    assert merge_intervals([]) == []
    assert merge_intervals([(1, 10), (2, 3)]) == [(1, 10)]


def test_merge_does_not_mutate():
    src = [(5, 8), (1, 3)]
    merge_intervals(src)
    assert src == [(5, 8), (1, 3)]


def test_invalid_interval():
    with pytest.raises(ValueError):
        merge_intervals([(3, 1)])


def test_total_covered():
    assert total_covered([(1, 3), (2, 6), (10, 12)]) == 7
    assert total_covered([]) == 0


def test_gaps():
    assert gaps([(1, 3), (5, 8)], 0, 10) == [(0, 1), (3, 5), (8, 10)]
    assert gaps([(1, 3)], 2, 10) == [(3, 10)]
    assert gaps([(0, 20)], 5, 10) == []
    assert gaps([], 0, 5) == [(0, 5)]
    assert gaps([(1, 2)], 5, 5) == []
    assert gaps([(8, 9)], 0, 5) == [(0, 5)]
