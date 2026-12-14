import random

import pytest
from semver import compare, parse, satisfies, sort_versions

ORDERED = [
    '1.0.0-alpha', '1.0.0-alpha.1', '1.0.0-alpha.beta', '1.0.0-beta',
    '1.0.0-beta.2', '1.0.0-beta.11', '1.0.0-rc.1', '1.0.0', '1.0.1', '1.1.0', '2.0.0',
]


def test_parse():
    assert parse('1.2.3') == (1, 2, 3, ())
    assert parse('1.2.3-rc.1+build.5') == (1, 2, 3, ('rc', '1'))


@pytest.mark.parametrize('bad', ['', '1.2', 'v1.2.3', '1.2.3-', '01.2.3', '1.2.3.4', 'a.b.c'])
def test_parse_invalid(bad):
    with pytest.raises(ValueError):
        parse(bad)


def test_sort_matches_spec_order():
    shuffled = ORDERED[:]
    random.Random(7).shuffle(shuffled)
    assert sort_versions(shuffled) == ORDERED


def test_compare_basics():
    assert compare('1.0.0', '1.0.0-rc.1') == 1
    assert compare('1.0.0-rc.1', '1.0.0') == -1
    assert compare('1.0.0+a', '1.0.0+b') == 0
    assert compare('1.10.0', '1.9.0') == 1
    assert compare('1.0.0-beta.11', '1.0.0-beta.2') == 1


def test_caret():
    assert satisfies('1.2.3', '^1.2.3') and satisfies('1.9.9', '^1.2.3')
    assert not satisfies('2.0.0', '^1.2.3') and not satisfies('1.2.2', '^1.2.3')
    assert satisfies('0.2.9', '^0.2.3') and not satisfies('0.3.0', '^0.2.3')
    assert satisfies('0.0.3', '^0.0.3') and not satisfies('0.0.4', '^0.0.3')


def test_tilde_and_comparators():
    assert satisfies('1.2.9', '~1.2.3') and not satisfies('1.3.0', '~1.2.3')
    assert satisfies('1.0.0', '>=1.0.0') and not satisfies('0.9.9', '>=1.0.0')
    assert satisfies('1.9.9', '<2.0.0') and not satisfies('2.0.0', '<2.0.0')
    assert satisfies('1.0.1', '>1.0.0') and not satisfies('1.0.0', '>1.0.0')
    assert satisfies('1.0.0', '<=1.0.0')
    assert satisfies('1.2.3', '1.2.3') and not satisfies('1.2.4', '1.2.3')


def test_prerelease_only_satisfies_exact():
    assert not satisfies('1.3.0-beta', '^1.2.3')
    assert not satisfies('1.0.0-rc.1', '>=0.1.0')
    assert satisfies('1.0.0-rc.1', '1.0.0-rc.1')
