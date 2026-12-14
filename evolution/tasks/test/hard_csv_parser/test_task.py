import pathlib

import pytest
from csv_lite import parse, parse_dicts


def test_basic_and_trailing_newline():
    assert parse('a,b,c\n1,2,3\n') == [['a', 'b', 'c'], ['1', '2', '3']]
    assert parse('') == []


def test_quotes_commas_and_escapes():
    assert parse('"a,b","he said ""hi"""') == [['a,b', 'he said "hi"']]


def test_embedded_newlines():
    assert parse('"l1\nl2",x\ny,z') == [['l1\nl2', 'x'], ['y', 'z']]


def test_line_endings():
    assert parse('a\r\nb\rc\nd') == [['a'], ['b'], ['c'], ['d']]


def test_empty_fields_and_blank_lines():
    assert parse('a,,b\n\n,\nx,') == [['a', '', 'b'], ['', ''], ['x', '']]
    assert parse('""') == [['']]


def test_literal_quote_mid_field():
    assert parse('ab"c,d') == [['ab"c', 'd']]


def test_unterminated_quote():
    with pytest.raises(ValueError):
        parse('"abc')


def test_parse_dicts():
    assert parse_dicts('n,v\nx,1\ny,2\n') == [{'n': 'x', 'v': '1'}, {'n': 'y', 'v': '2'}]
    assert parse_dicts('') == []
    with pytest.raises(ValueError):
        parse_dicts('a,b\n1\n')


def test_no_csv_module():
    src = pathlib.Path('csv_lite.py').read_text()
    assert 'import csv' not in src and 'from csv' not in src
