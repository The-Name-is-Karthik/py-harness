import pytest
from cache import LRUCache


def test_basic_eviction():
    c = LRUCache(2)
    c.put('a', 1)
    c.put('b', 2)
    assert c.get('a') == 1
    c.put('c', 3)
    assert 'b' not in c and 'a' in c and len(c) == 2


def test_peek_and_contains_keep_order():
    c = LRUCache(3)
    for k in 'abc':
        c.put(k, k)
    c.peek('a')
    assert 'a' in c
    assert c.keys() == ['a', 'b', 'c']
    c.get('a')
    assert c.keys() == ['b', 'c', 'a']


def test_update_marks_recent():
    c = LRUCache(2)
    c.put('a', 1)
    c.put('b', 2)
    c.put('a', 9)
    c.put('c', 3)
    assert c.get('a') == 9
    assert c.get('b') is None


def test_defaults():
    c = LRUCache(1)
    assert c.get('x', 'd') == 'd'
    assert c.peek('x', 'p') == 'p'


def test_bad_capacity():
    with pytest.raises(ValueError):
        LRUCache(0)
