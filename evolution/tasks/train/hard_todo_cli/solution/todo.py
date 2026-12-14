import json
import sys
from pathlib import Path

USAGE = 'usage: todo.py add <text...> | list | done <id>'


def _load(path):
    f = Path(path)
    return json.loads(f.read_text()) if f.exists() else []


def _save(path, tasks):
    Path(path).write_text(json.dumps(tasks, indent=2))


def _usage():
    print(USAGE, file=sys.stderr)
    return 2


def main(argv, path='todo.json'):
    if not argv:
        return _usage()
    cmd, args = argv[0], argv[1:]
    tasks = _load(path)
    if cmd == 'add':
        if not args:
            return _usage()
        nid = max((t['id'] for t in tasks), default=0) + 1
        tasks.append({'id': nid, 'text': ' '.join(args), 'done': False})
        _save(path, tasks)
        print(f'added {nid}')
        return 0
    if cmd == 'list':
        if not tasks:
            print('(empty)')
        for t in tasks:
            print(f"{t['id']} [{'x' if t['done'] else ' '}] {t['text']}")
        return 0
    if cmd == 'done':
        if len(args) != 1 or not args[0].isdigit():
            return _usage()
        tid = int(args[0])
        for t in tasks:
            if t['id'] == tid:
                t['done'] = True
                _save(path, tasks)
                print(f'done {tid}')
                return 0
        print(f'no such task: {tid}', file=sys.stderr)
        return 1
    return _usage()
