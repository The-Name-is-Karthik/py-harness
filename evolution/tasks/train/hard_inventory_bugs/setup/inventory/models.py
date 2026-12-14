from dataclasses import dataclass


@dataclass
class Item:
    sku: str
    qty: int
    unit_price_cents: int

    @property
    def value_cents(self):
        return self.qty * self.unit_price_cents
