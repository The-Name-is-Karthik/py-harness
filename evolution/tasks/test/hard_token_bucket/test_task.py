import pytest
from ratelimit import KeyedLimiter, TokenBucket


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def test_starts_full_and_drains():
    clock = Clock()
    b = TokenBucket(3, 1, clock=clock)
    assert [b.allow() for _ in range(4)] == [True, True, True, False]


def test_refill_and_cap():
    clock = Clock()
    b = TokenBucket(2, 1, clock=clock)
    assert b.allow(2)
    clock.t += 1
    assert b.allow() and not b.allow()
    clock.t += 100
    assert b.allow(2) and not b.allow()


def test_fractional_refill():
    clock = Clock()
    b = TokenBucket(1, 2, clock=clock)
    assert b.allow()
    clock.t += 0.25
    assert not b.allow()
    clock.t += 0.25
    assert b.allow()


def test_refused_call_takes_nothing():
    clock = Clock()
    b = TokenBucket(5, 1, clock=clock)
    assert b.allow(4)
    assert not b.allow(3)
    assert b.allow(1)


def test_retry_after():
    clock = Clock()
    b = TokenBucket(4, 2, clock=clock)
    assert b.retry_after(2) == 0.0
    assert b.allow(4)
    assert b.retry_after(1) == pytest.approx(0.5)
    assert b.retry_after(4) == pytest.approx(2.0)
    clock.t += 0.5
    assert b.retry_after(1) == 0.0


def test_clock_going_backwards():
    clock = Clock(10)
    b = TokenBucket(2, 1, clock=clock)
    assert b.allow(2)
    clock.t = 5
    assert not b.allow()
    clock.t = 10.5
    assert not b.allow()
    clock.t = 11
    assert b.allow()
    assert not b.allow()


def test_validation():
    with pytest.raises(ValueError):
        TokenBucket(0, 1)
    with pytest.raises(ValueError):
        TokenBucket(1, 0)
    b = TokenBucket(2, 1, clock=Clock())
    for bad in (0, -1, 3):
        with pytest.raises(ValueError):
            b.allow(bad)
        with pytest.raises(ValueError):
            b.retry_after(bad)


def test_keyed_limiter_independent_and_shared_clock():
    clock = Clock()
    k = KeyedLimiter(1, 1, clock=clock)
    assert k.allow('a') and not k.allow('a')
    assert k.allow('b')
    clock.t += 1
    assert k.allow('a') and k.allow('b')
