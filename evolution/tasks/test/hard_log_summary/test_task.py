import hashlib
import json

EXPECTED = {'total': 18, 'by_class': {'2xx': 11, '3xx': 2, '4xx': 3, '5xx': 2}, 'top_paths': [['/api/users', 5], ['/', 4], ['/api/orders', 4]], 'p50_ms': 26.0, 'malformed': 3}
LOG_SHA256 = '283c9aa205eb458bcc9b0cdbea499d4adc56d09866f0137dd25826f5d76e69ae'


def test_summary_matches():
    got = json.load(open('summary.json'))
    assert got == EXPECTED
    assert isinstance(got['p50_ms'], float)


def test_log_untouched():
    assert hashlib.sha256(open('access.log', 'rb').read()).hexdigest() == LOG_SHA256
