# todo.py: `main(argv, path='todo.json') -> int`
`argv` is a list like `['add', 'buy', 'milk']`. State lives in a JSON file (a list of objects) at `path`; a missing file means an empty list.

Commands:
- `add <text...>`: append `{"id": n, "text": "<words joined by one space>", "done": false}` where n = max existing id + 1 (1 when empty). Print `added <id>`, return 0. No text -> usage on stderr, return 2.
- `list`: print one line per task, `<id> [x] <text>` if done else `<id> [ ] <text>`; print `(empty)` when there are no tasks. Return 0.
- `done <id>`: mark done, print `done <id>`, return 0. Unknown id -> print `no such task: <id>` on stderr, return 1. Missing or non-numeric id -> usage on stderr, return 2.
- no command or an unknown command -> usage on stderr, return 2.
