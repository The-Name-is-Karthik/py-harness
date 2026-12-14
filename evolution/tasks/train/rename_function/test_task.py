import app
import lib
from pathlib import Path


def test_renamed():
    assert lib.compute_total([1, 2]) == 3
    assert app.run() == 6
    assert not hasattr(lib, 'calc')
    assert 'calc(' not in Path('app.py').read_text()
