from ttlcache import TTLCache


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def test_expires_at_exact_time():
    clock = FakeClock()
    c = TTLCache(10, clock=clock)
    c.set('a', 1)
    clock.t += 9.9
    assert c.get('a') == 1
    clock.t += 0.1
    assert c.get('a') is None


def test_len_counts_only_live():
    clock = FakeClock()
    c = TTLCache(5, clock=clock)
    c.set('a', 1)
    c.set('b', 2, ttl=20)
    clock.t += 6
    assert len(c) == 1
