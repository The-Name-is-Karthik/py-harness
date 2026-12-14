import re


def _wrap_para(words, width):
    lines = []
    cur = ''
    for w in words:
        while len(w) > width:
            if cur:
                lines.append(cur)
                cur = ''
            lines.append(w[:width])
            w = w[width:]
        if not w:
            continue
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= width:
            cur += ' ' + w
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def wrap(text, width):
    if width < 1:
        raise ValueError('width must be >= 1')
    text = text.strip()
    if not text:
        return ''
    paras = re.split(r'\n\s*\n', text)
    out = []
    for p in paras:
        words = p.split()
        if words:
            out.append('\n'.join(_wrap_para(words, width)))
    return '\n\n'.join(out)
