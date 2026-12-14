import pytest
from inventory.report import summary, total_value_cents
from inventory.store import Store


def test_weighted_average_price():
    s = Store()
    s.add('A', 10, 100)
    s.add('A', 10, 200)
    assert s.get('A').unit_price_cents == 150
    assert s.get('A').qty == 20


def test_cannot_oversell_and_state_unchanged():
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


def test_report_format():
    s = Store()
    s.add('B', 2, 250)
    s.add('A', 1, 1999)
    assert summary(s) == "A: 1 @ $19.99\nB: 2 @ $2.50\nTOTAL: $24.99"


def test_total_after_weighted_average():
    s = Store()
    s.add('A', 3, 100)
    s.add('A', 1, 200)
    assert s.get('A').unit_price_cents == 125
    assert total_value_cents(s) == 500


def test_unknown_sku_keyerror():
    with pytest.raises(KeyError):
        Store().remove('nope', 1)
