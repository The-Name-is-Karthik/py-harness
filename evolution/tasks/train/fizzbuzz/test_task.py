from fizzbuzz import fizzbuzz


def test_fb():
    r = fizzbuzz(15)
    assert r[:5] == ['1', '2', 'Fizz', '4', 'Buzz']
    assert r[-1] == 'FizzBuzz'
    assert fizzbuzz(0) == []
