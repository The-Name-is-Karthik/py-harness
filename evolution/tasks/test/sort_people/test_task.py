from people import sort_people


def test_sort():
    ps = [{'name': 'b', 'age': 30}, {'name': 'a', 'age': 30}, {'name': 'c', 'age': 40}]
    assert [p['name'] for p in sort_people(ps)] == ['c', 'a', 'b']
