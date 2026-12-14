from listutils import dedupe, first


def test_dedupe():
    src = [3, 1, 3, 2, 1]
    assert dedupe(src) == [3, 1, 2]
    assert src == [3, 1, 3, 2, 1]
    assert first([9]) == 9
