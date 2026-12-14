import csv


def total(path):
    with open(path, newline='') as f:
        return sum(float(r['amount']) for r in csv.DictReader(f))
