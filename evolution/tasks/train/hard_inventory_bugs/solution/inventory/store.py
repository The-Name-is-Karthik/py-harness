from .models import Item


class Store:
    def __init__(self):
        self._items = {}

    def add(self, sku, qty, unit_price_cents):
        item = self._items.get(sku)
        if item is None:
            self._items[sku] = Item(sku, qty, unit_price_cents)
            return
        n = item.qty + qty
        total = item.qty * item.unit_price_cents + qty * unit_price_cents
        item.unit_price_cents = (2 * total + n) // (2 * n)
        item.qty = n

    def remove(self, sku, qty):
        item = self._items[sku]
        if qty > item.qty:
            raise ValueError('not enough stock')
        item.qty -= qty
        if item.qty == 0:
            del self._items[sku]

    def get(self, sku):
        return self._items.get(sku)

    def items(self):
        return list(self._items.values())
