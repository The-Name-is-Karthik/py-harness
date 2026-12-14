# csv_lite.py
- `parse(text)` -> list of rows (lists of str).
- Fields are separated by `,`. Records end at `\n`, `\r\n` or a lone `\r`.
- A field that starts with `"` is quoted: it may contain commas, newlines, and `""` for a literal quote. A `"` in the middle of an unquoted field is literal.
- Empty fields are kept (`a,,b` -> `['a', '', 'b']`; a trailing comma yields a trailing empty field). `""` alone is a single empty field.
- Blank lines are skipped. A trailing newline does not create an extra row. Empty text -> `[]`.
- An unterminated quote raises ValueError.
- `parse_dicts(text)`: the first row is the header; return a list of dicts. A row whose length differs from the header raises ValueError.
