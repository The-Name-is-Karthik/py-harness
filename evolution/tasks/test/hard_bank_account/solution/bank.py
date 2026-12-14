from decimal import Decimal, InvalidOperation

FEE = Decimal('5.00')


class InsufficientFunds(ValueError):
    pass


def _amt(x):
    if isinstance(x, (float, bool)):
        raise TypeError('floats and bools are not allowed')
    try:
        d = x if isinstance(x, Decimal) else Decimal(str(x))
    except InvalidOperation as exc:
        raise ValueError('invalid amount') from exc
    if d <= 0:
        raise ValueError('amount must be positive')
    return d


class Account:
    def __init__(self, owner, balance=0, overdraft_limit=0):
        self.owner = owner
        self.balance = Decimal(str(balance))
        self.overdraft_limit = Decimal(str(overdraft_limit))
        self._history = []

    @property
    def history(self):
        return tuple(self._history)

    def _record(self, kind, amount):
        self._history.append((kind, amount, self.balance))

    def _credit(self, amt, kind):
        self.balance += amt
        self._record(kind, amt)

    def _debit(self, amt, kind):
        after = self.balance - amt
        fee = FEE if after < 0 else Decimal('0')
        if after - fee < -self.overdraft_limit:
            raise InsufficientFunds('insufficient funds')
        self.balance = after
        self._record(kind, amt)
        if fee:
            self.balance -= fee
            self._record('fee', fee)

    def deposit(self, amount):
        self._credit(_amt(amount), 'deposit')

    def withdraw(self, amount):
        self._debit(_amt(amount), 'withdraw')


def transfer(src, dst, amount):
    if src is dst:
        raise ValueError('cannot transfer to the same account')
    a = _amt(amount)
    src._debit(a, 'transfer_out')
    dst._credit(a, 'transfer_in')
