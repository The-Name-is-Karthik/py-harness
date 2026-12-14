import pytest
from inventory.store import Store


def test_weighted_average_price():
    s = Store()
    s.add('A', 10, 100)
    s.add('A', 10, 200)
    assert s.get('A').unit_price_cents == 150
    assert s.get('A').qty == 20


def test_cannot_oversell():
    s = Store()
    s.add('A', 5, 100)
    with pytest.raises(ValueError):
        s.remove('A', 6)
    assert s.get('A').qty == 5


def test_remove_all_deletes():
    s = Store()
    s.add('A', 5, 100)
    s.remove('A', 5)
    assert s.get('A') is None
