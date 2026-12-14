def test_count():
    assert open('count.txt').read().strip() == '3'
    assert open('lines.txt').read() == 'alpha\n\nbeta\ngamma\n\n'
