import time


class TTLCache:
    def __init__(self, ttl, clock=time.monotonic):
        if ttl <= 0:
            raise ValueError('ttl must be > 0')
        self.ttl = ttl
        self._clock = clock
        self._data = {}

    def set(self, key, value, ttl=None):
        t = self.ttl if ttl is None else ttl
        if t < 0:
            raise ValueError('ttl must be >= 0')
        self._data[key] = (value, self._clock() + t)

    def get(self, key, default=None):
        item = self._data.get(key)
        if item is None:
            return default
        value, expires = item
        if self._clock() >= expires:
            del self._data[key]
            return default
        return value

    def __len__(self):
        self.purge()
        return len(self._data)

    def purge(self):
        now = self._clock()
        dead = [k for k, (_, e) in self._data.items() if e <= now]
        for k in dead:
            del self._data[k]
        return len(dead)
