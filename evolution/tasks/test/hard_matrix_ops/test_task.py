from fractions import Fraction

import pytest
from matrix import determinant, inverse, multiply, shape, transpose


def test_shape_transpose_multiply():
    assert shape([[1, 2, 3], [4, 5, 6]]) == (2, 3)
    assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]
    assert multiply([[1, 2], [3, 4]], [[0, 1], [1, 0]]) == [[2, 1], [4, 3]]
    assert multiply([[1, 2, 3]], [[1], [1], [1]]) == [[6]]


def test_determinant():
    assert determinant([[5]]) == 5
    assert determinant([[2, 0, 1], [1, 3, 2], [1, 1, 4]]) == 18
    assert determinant([[1, 2], [2, 4]]) == 0


def test_inverse_exact():
    inv = inverse([[4, 7], [2, 6]])
    assert inv == [[Fraction(3, 5), Fraction(-7, 10)], [Fraction(-1, 5), Fraction(2, 5)]]
    m = [[2, 0, 1], [1, 3, 2], [1, 1, 4]]
    ident = multiply(m, inverse(m))
    assert ident == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def test_inverse_needs_pivot_swap():
    assert multiply([[0, 1], [1, 0]], inverse([[0, 1], [1, 0]])) == [[1, 0], [0, 1]]


def test_errors():
    with pytest.raises(ValueError):
        inverse([[1, 2], [2, 4]])
    with pytest.raises(ValueError):
        determinant([[1, 2, 3], [4, 5, 6]])
    with pytest.raises(ValueError):
        multiply([[1, 2]], [[1, 2]])
    with pytest.raises(ValueError):
        shape([[1, 2], [3]])
    with pytest.raises(ValueError):
        shape([])


def test_inputs_not_mutated():
    m = [[4, 7], [2, 6]]
    inverse(m)
    determinant(m)
    transpose(m)
    assert m == [[4, 7], [2, 6]]
