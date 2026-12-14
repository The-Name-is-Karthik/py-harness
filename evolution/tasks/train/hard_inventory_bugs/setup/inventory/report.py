def total_value_cents(store):
    return sum(i.value_cents for i in store.items())


def format_cents(c):
    return f"${c / 100:.2f}"


def summary(store):
    lines = [
        f"{i.sku}: {i.qty} @ {format_cents(i.unit_price_cents)}"
        for i in sorted(store.items(), key=lambda i: i.sku)
    ]
    lines.append(f"TOTAL: {format_cents(total_value_cents(store))}")
    return "\n".join(lines)
