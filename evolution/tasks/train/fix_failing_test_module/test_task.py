from stack import Stack


def test_lifo():
    s = Stack()
    for i in (1, 2, 3):
        s.push(i)
    assert [s.pop(), s.pop(), s.pop()] == [3, 2, 1]
    assert len(s) == 0
