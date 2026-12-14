from fractions import Fraction


def _check(m):
    if not m or not m[0] or any(len(r) != len(m[0]) for r in m):
        raise ValueError('bad matrix')


def shape(m):
    _check(m)
    return (len(m), len(m[0]))


def transpose(m):
    _check(m)
    return [list(r) for r in zip(*m)]


def multiply(a, b):
    ra, ca = shape(a)
    rb, cb = shape(b)
    if ca != rb:
        raise ValueError('dimension mismatch')
    return [[sum(a[i][k] * b[k][j] for k in range(ca)) for j in range(cb)] for i in range(ra)]


def determinant(m):
    r, c = shape(m)
    if r != c:
        raise ValueError('not square')
    if r == 1:
        return m[0][0]
    return sum(
        (-1) ** j * m[0][j] * determinant([row[:j] + row[j + 1:] for row in m[1:]])
        for j in range(c)
    )


def inverse(m):
    n, c = shape(m)
    if n != c:
        raise ValueError('not square')
    a = [[Fraction(x) for x in row] + [Fraction(int(i == j)) for j in range(n)]
         for i, row in enumerate(m)]
    for col in range(n):
        piv = next((r for r in range(col, n) if a[r][col] != 0), None)
        if piv is None:
            raise ValueError('singular')
        a[col], a[piv] = a[piv], a[col]
        p = a[col][col]
        a[col] = [x / p for x in a[col]]
        for r in range(n):
            if r != col and a[r][col] != 0:
                f = a[r][col]
                a[r] = [x - f * y for x, y in zip(a[r], a[col])]
    return [row[n:] for row in a]
