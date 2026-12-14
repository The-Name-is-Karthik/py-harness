import time


class TokenBucket:
    def __init__(self, capacity, refill_per_sec, clock=time.monotonic):
        if capacity <= 0 or refill_per_sec <= 0:
            raise ValueError('capacity and refill rate must be > 0')
        self.capacity = capacity
        self.rate = refill_per_sec
        self._clock = clock
        self._tokens = float(capacity)
        self._last = clock()

    def _check(self, cost):
        if cost <= 0 or cost > self.capacity:
            raise ValueError('invalid cost')

    def _refill(self):
        now = self._clock()
        if now > self._last:
            self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate)
            self._last = now

    def allow(self, cost=1):
        self._check(cost)
        self._refill()
        if self._tokens >= cost:
            self._tokens -= cost
            return True
        return False

    def retry_after(self, cost=1):
        self._check(cost)
        self._refill()
        missing = cost - self._tokens
        return 0.0 if missing <= 0 else missing / self.rate


class KeyedLimiter:
    def __init__(self, capacity, refill_per_sec, clock=time.monotonic):
        self._args = (capacity, refill_per_sec, clock)
        self._buckets = {}

    def allow(self, key, cost=1):
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = self._buckets[key] = TokenBucket(*self._args)
        return bucket.allow(cost)
