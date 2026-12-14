from cart import add_item


def test_fresh():
    assert add_item('a') == ['a']
    assert add_item('b') == ['b']
    c = ['x']
    assert add_item('y', c) == ['x', 'y']
