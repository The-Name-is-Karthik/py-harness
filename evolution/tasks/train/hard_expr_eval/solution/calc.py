import re

_TOKEN = re.compile(r'\s*(?:(\d+\.?\d*|\.\d+)|(.))')


def _tokenize(s):
    out = []
    pos = 0
    s = s.rstrip()
    while pos < len(s):
        m = _TOKEN.match(s, pos)
        if not m:
            raise ValueError('bad input')
        num, op = m.groups()
        if num is not None:
            out.append(float(num))
        elif op in '+-*/()':
            out.append(op)
        else:
            raise ValueError(f'bad char {op!r}')
        pos = m.end()
    return out


def evaluate(expr):
    toks = _tokenize(expr)
    pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take():
        t = peek()
        pos[0] += 1
        return t

    def expr_():
        v = term()
        while peek() in ('+', '-'):
            op = take()
            r = term()
            v = v + r if op == '+' else v - r
        return v

    def term():
        v = unary()
        while peek() in ('*', '/'):
            op = take()
            r = unary()
            v = v * r if op == '*' else v / r
        return v

    def unary():
        if peek() == '-':
            take()
            return -unary()
        return atom()

    def atom():
        t = take()
        if isinstance(t, float):
            return t
        if t == '(':
            v = expr_()
            if take() != ')':
                raise ValueError('expected )')
            return v
        raise ValueError('unexpected token')

    v = expr_()
    if pos[0] != len(toks):
        raise ValueError('trailing input')
    return v
