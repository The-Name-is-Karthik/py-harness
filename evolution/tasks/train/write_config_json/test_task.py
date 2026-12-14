import json


def test_config():
    d = json.load(open('config.json'))
    assert d == {'name': 'demo', 'debug': True, 'ports': [8000, 8001]}
