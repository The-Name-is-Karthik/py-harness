from decimal import Decimal

import pytest
from bank import Account, InsufficientFunds, transfer


def test_deposit_and_history():
    a = Account('a')
    a.deposit(100)
    a.deposit('2.50')
    assert a.balance == Decimal('102.50')
    assert a.history == (
        ('deposit', Decimal('100'), Decimal('100')),
        ('deposit', Decimal('2.50'), Decimal('102.50')),
    )


def test_withdraw_no_fee():
    a = Account('a', 100)
    a.withdraw(40)
    assert a.balance == 60
    assert [h[0] for h in a.history] == ['withdraw']


def test_overdraft_fee():
    a = Account('a', 10, overdraft_limit=50)
    a.withdraw(30)
    assert a.balance == Decimal('-25')
    assert a.history == (
        ('withdraw', Decimal('30'), Decimal('-20')),
        ('fee', Decimal('5.00'), Decimal('-25')),
    )


def test_overdraft_limit_includes_fee_and_is_atomic():
    a = Account('a', 10, overdraft_limit=50)
    a.withdraw(50)
    assert a.balance == Decimal('-45')
    b = Account('b', 10, overdraft_limit=50)
    with pytest.raises(InsufficientFunds):
        b.withdraw(56)
    assert b.balance == 10 and b.history == ()


def test_no_overdraft_by_default():
    a = Account('a', 5)
    with pytest.raises(InsufficientFunds):
        a.withdraw(5.01 if False else '5.01')
    a.withdraw(5)
    assert a.balance == 0


def test_amount_validation():
    a = Account('a', 100)
    with pytest.raises(TypeError):
        a.deposit(1.5)
    with pytest.raises(TypeError):
        a.deposit(True)
    for bad in (0, -3, 'abc'):
        with pytest.raises(ValueError):
            a.deposit(bad)
    assert a.history == ()
    assert issubclass(InsufficientFunds, ValueError)


def test_transfer_success_and_history_kinds():
    a, b = Account('a', 100), Account('b')
    transfer(a, b, 30)
    assert (a.balance, b.balance) == (70, 30)
    assert a.history[-1][0] == 'transfer_out'
    assert b.history == (('transfer_in', Decimal('30'), Decimal('30')),)


def test_transfer_atomic_on_failure():
    a, b = Account('a', 10), Account('b', 1)
    with pytest.raises(InsufficientFunds):
        transfer(a, b, 11)
    assert (a.balance, b.balance) == (10, 1)
    assert a.history == () and b.history == ()
    with pytest.raises(ValueError):
        transfer(a, a, 1)
    with pytest.raises(TypeError):
        transfer(a, b, 1.0)


def test_history_is_a_copy():
    a = Account('a')
    a.deposit(1)
    h = a.history
    a.deposit(1)
    assert len(h) == 1 and isinstance(h, tuple)
