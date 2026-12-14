from .models import Item


class Store:
    def __init__(self):
        self._items = {}

    def add(self, sku, qty, unit_price_cents):
        if sku in self._items:
            self._items[sku].qty += qty
            self._items[sku].unit_price_cents = unit_price_cents
        else:
            self._items[sku] = Item(sku, qty, unit_price_cents)

    def remove(self, sku, qty):
        item = self._items[sku]
        item.qty -= qty
        if item.qty == 0:
            del self._items[sku]

    def get(self, sku):
        return self._items.get(sku)

    def items(self):
        return list(self._items.values())
