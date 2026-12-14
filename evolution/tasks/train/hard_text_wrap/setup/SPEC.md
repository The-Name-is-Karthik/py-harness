# wrap(text, width) -> str
- Paragraphs are separated by a blank line; the output keeps paragraphs separated by exactly one blank line (`"\n\n"`). Leading/trailing whitespace of the whole text is dropped; empty text -> `""`.
- Inside a paragraph all whitespace runs (including single newlines) collapse to one space.
- Greedy word wrap: put as many words on a line as fit within `width` characters. Lines are joined with `"\n"`. No line may exceed `width`.
- A word longer than `width` is hard-split into `width`-sized chunks; the full chunks each get their own line, and the final shorter remainder starts a line that later words may join.
- `width < 1` raises ValueError.
