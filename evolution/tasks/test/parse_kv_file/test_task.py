from kv import load


def test_load(tmp_path):
    assert load('settings.env') == {'HOST': 'localhost', 'PORT': '8080'}
    p = tmp_path / 'a.env'
    p.write_text('#x\nA = 1\n\nB=two=2\n')
    assert load(str(p)) == {'A': '1', 'B': 'two=2'}
