import functools
import re

_RE = re.compile(
    r'^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)'
    r'(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?'
    r'(?:\+[0-9A-Za-z.-]+)?$'
)


def parse(v):
    m = _RE.match(v)
    if not m:
        raise ValueError(f'invalid version: {v!r}')
    pre = tuple(m.group(4).split('.')) if m.group(4) else ()
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)), pre)


def _cmp_pre(a, b):
    if not a and not b:
        return 0
    if not a:
        return 1
    if not b:
        return -1
    for x, y in zip(a, b):
        if x == y:
            continue
        xn, yn = x.isdigit(), y.isdigit()
        if xn and yn:
            return -1 if int(x) < int(y) else 1
        if xn:
            return -1
        if yn:
            return 1
        return -1 if x < y else 1
    return (len(a) > len(b)) - (len(a) < len(b))


def compare(a, b):
    pa, pb = parse(a), parse(b)
    for x, y in zip(pa[:3], pb[:3]):
        if x != y:
            return -1 if x < y else 1
    return _cmp_pre(pa[3], pb[3])


def sort_versions(versions):
    return sorted(versions, key=functools.cmp_to_key(compare))


def satisfies(version, constraint):
    v = parse(version)
    c = constraint.strip()
    if c.startswith('^'):
        lo = c[1:]
        major, minor, patch, _ = parse(lo)
        if major > 0:
            hi = f'{major + 1}.0.0'
        elif minor > 0:
            hi = f'0.{minor + 1}.0'
        else:
            hi = f'0.0.{patch + 1}'
        return not v[3] and compare(version, lo) >= 0 and compare(version, hi) < 0
    if c.startswith('~'):
        lo = c[1:]
        major, minor, _, _ = parse(lo)
        hi = f'{major}.{minor + 1}.0'
        return not v[3] and compare(version, lo) >= 0 and compare(version, hi) < 0
    for op, ok in (('>=', lambda r: r >= 0), ('<=', lambda r: r <= 0),
                   ('>', lambda r: r > 0), ('<', lambda r: r < 0)):
        if c.startswith(op):
            return not v[3] and ok(compare(version, c[len(op):].strip()))
    return compare(version, c) == 0
