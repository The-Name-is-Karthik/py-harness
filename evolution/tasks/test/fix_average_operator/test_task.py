from stats import average


def test_avg():
    assert average([2, 4, 6]) == 4
    assert average([]) == 0.0
