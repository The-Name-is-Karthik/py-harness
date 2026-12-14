import pathlib

import pytest
from calc import evaluate


def test_precedence():
    assert evaluate('1+2*3') == 7
    assert evaluate('(1+2)*3') == 9


def test_unary():
    assert evaluate('-2*-3') == 6
    assert evaluate('--4') == 4
    assert evaluate('2*-(1+1)') == -4


def test_associativity():
    assert evaluate('10-3-2') == 5
    assert evaluate('100/10/5') == 2


def test_decimals_and_spaces():
    assert evaluate(' 1.5 + .5 ') == 2


@pytest.mark.parametrize('bad', ['', '1+', '(1', '1)', '2 $ 3', '1 2', '*3'])
def test_malformed(bad):
    with pytest.raises(ValueError):
        evaluate(bad)


def test_zero_division():
    with pytest.raises(ZeroDivisionError):
        evaluate('1/(2-2)')


def test_no_eval():
    src = pathlib.Path('calc.py').read_text()
    assert 'eval(' not in src and 'exec(' not in src
