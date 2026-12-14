import json

from todo import main


def test_add_list_done_flow(tmp_path, capsys):
    p = str(tmp_path / 't.json')
    assert main(['add', 'buy', 'milk'], p) == 0
    assert capsys.readouterr().out.strip() == 'added 1'
    assert main(['add', 'walk', 'dog'], p) == 0
    assert capsys.readouterr().out.strip() == 'added 2'
    assert main(['done', '1'], p) == 0
    assert capsys.readouterr().out.strip() == 'done 1'
    assert main(['list'], p) == 0
    assert capsys.readouterr().out.splitlines() == ['1 [x] buy milk', '2 [ ] walk dog']
    data = json.load(open(p))
    assert data[0] == {'id': 1, 'text': 'buy milk', 'done': True}


def test_ids_use_max_plus_one(tmp_path, capsys):
    p = tmp_path / 't.json'
    p.write_text(json.dumps([{'id': 7, 'text': 'x', 'done': False}]))
    assert main(['add', 'y'], str(p)) == 0
    assert capsys.readouterr().out.strip() == 'added 8'


def test_empty_list(tmp_path, capsys):
    assert main(['list'], str(tmp_path / 'none.json')) == 0
    assert capsys.readouterr().out.strip() == '(empty)'


def test_errors(tmp_path, capsys):
    p = str(tmp_path / 't.json')
    assert main([], p) == 2
    assert main(['bogus'], p) == 2
    assert main(['add'], p) == 2
    assert main(['done'], p) == 2
    assert main(['done', 'x'], p) == 2
    capsys.readouterr()
    assert main(['done', '5'], p) == 1
    cap = capsys.readouterr()
    assert cap.err.strip() == 'no such task: 5'
    assert cap.out == ''
