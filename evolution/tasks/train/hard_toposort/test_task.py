import pytest
from deps import CycleError, resolve


def test_order_with_ties():
    g = {'app': ['lib', 'util'], 'lib': ['core'], 'util': ['core']}
    assert resolve(g) == ['core', 'lib', 'util', 'app']


def test_dependency_only_nodes_included():
    assert resolve({'a': ['z']}) == ['z', 'a']
    assert resolve({}) == []


def test_alphabetical_among_ready():
    assert resolve({'c': [], 'a': [], 'b': ['c']}) == ['a', 'c', 'b']


def test_duplicate_deps():
    assert resolve({'a': ['b', 'b']}) == ['b', 'a']


def test_cycle_reports_rotated_cycle():
    with pytest.raises(CycleError) as ei:
        resolve({'a': ['b'], 'b': ['c'], 'c': ['a'], 'd': ['a']})
    assert ei.value.cycle == ['a', 'b', 'c', 'a']
    assert isinstance(ei.value, ValueError)


def test_cycle_not_including_start_node():
    with pytest.raises(CycleError) as ei:
        resolve({'b': ['c'], 'c': ['b'], 'a': ['b']})
    assert ei.value.cycle == ['b', 'c', 'b']


def test_self_cycle_and_ready_nodes_first():
    with pytest.raises(CycleError) as ei:
        resolve({'a': ['a'], 'x': []})
    assert ei.value.cycle == ['a', 'a']
