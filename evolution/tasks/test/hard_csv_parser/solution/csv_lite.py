def parse(text):
    rows = []
    row = []
    field = []
    in_q = False
    have = False
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if in_q:
            if c == '"':
                if i + 1 < n and text[i + 1] == '"':
                    field.append('"')
                    i += 1
                else:
                    in_q = False
            else:
                field.append(c)
        elif c == '"' and not field:
            in_q = True
            have = True
        elif c == ',':
            row.append(''.join(field))
            field = []
            have = True
        elif c in '\r\n':
            if c == '\r' and i + 1 < n and text[i + 1] == '\n':
                i += 1
            if have:
                row.append(''.join(field))
                rows.append(row)
            row = []
            field = []
            have = False
        else:
            field.append(c)
            have = True
        i += 1
    if in_q:
        raise ValueError('unterminated quote')
    if have:
        row.append(''.join(field))
        rows.append(row)
    return rows


def parse_dicts(text):
    rows = parse(text)
    if not rows:
        return []
    header, body = rows[0], rows[1:]
    out = []
    for r in body:
        if len(r) != len(header):
            raise ValueError('row length mismatch')
        out.append(dict(zip(header, r)))
    return out
