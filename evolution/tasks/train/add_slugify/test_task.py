from strutils import shout, slugify


def test_slugify():
    assert slugify('  Hello, World!  ') == 'hello-world'
    assert slugify('A  B--C') == 'a-b-c'


def test_shout_kept():
    assert shout('a') == 'A'
