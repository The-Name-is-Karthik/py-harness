import pytest
from wrap import wrap


def test_greedy():
    assert wrap('the quick brown fox', 10) == 'the quick\nbrown fox'


def test_collapse_whitespace():
    assert wrap('a  b\nc', 10) == 'a b c'


def test_paragraphs():
    assert wrap('aa bb\n\ncc', 10) == 'aa bb\n\ncc'
    assert wrap('aa\n  \n\n  bb', 10) == 'aa\n\nbb'


def test_long_word_split():
    assert wrap('abcdefgh ij', 3) == 'abc\ndef\ngh\nij'
    assert wrap('abcdefg h', 3) == 'abc\ndef\ng h'


def test_never_exceeds_width():
    text = 'lorem ipsum dolor sit amet consectetur ' * 5 + 'supercalifragilistic'
    for width in (1, 2, 5, 12):
        assert all(len(line) <= width for line in wrap(text, width).splitlines())


def test_empty_and_bad_width():
    assert wrap('   \n ', 5) == ''
    with pytest.raises(ValueError):
        wrap('x', 0)
