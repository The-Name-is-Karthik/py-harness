import pytest
from ttlcache import TTLCache


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def make(ttl=10):
    clock = FakeClock()
    return TTLCache(ttl, clock=clock), clock


def test_expires_at_exact_time():
    c, clock = make()
    c.set('a', 1)
    clock.t += 9.9
    assert c.get('a') == 1
    clock.t += 0.1
    assert c.get('a') is None


def test_per_call_ttl_zero_expires_immediately():
    c, clock = make()
    c.set('a', 1, ttl=0)
    assert c.get('a') is None
    assert len(c) == 0


def test_per_call_ttl_overrides_default():
    c, clock = make(5)
    c.set('a', 1, ttl=50)
    clock.t += 10
    assert c.get('a') == 1


def test_len_counts_only_live():
    c, clock = make(5)
    c.set('a', 1)
    c.set('b', 2, ttl=20)
    clock.t += 6
    assert len(c) == 1


def test_purge_returns_removed_count_and_boundary():
    c, clock = make(5)
    c.set('a', 1)
    c.set('b', 2)
    c.set('c', 3, ttl=100)
    clock.t += 5
    assert c.purge() == 2
    assert c.get('c') == 3
    assert c.purge() == 0


def test_get_removes_expired_entry():
    c, clock = make(1)
    c.set('a', 1)
    clock.t += 2
    assert c.get('a', 'dflt') == 'dflt'
    assert c.purge() == 0


def test_validation():
    with pytest.raises(ValueError):
        TTLCache(0)
    c, _ = make()
    with pytest.raises(ValueError):
        c.set('a', 1, ttl=-1)


def test_uses_injected_clock_not_wall_time():
    c, clock = make(10)
    c.set('a', 1)
    assert c._clock is clock
