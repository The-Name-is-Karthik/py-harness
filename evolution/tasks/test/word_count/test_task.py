from wc import word_count


def test_wc():
    assert word_count('The cat. the dog!') == {'the': 2, 'cat': 1, 'dog': 1}
    assert word_count('') == {}
