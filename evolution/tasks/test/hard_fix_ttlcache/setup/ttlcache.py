import time


class TTLCache:
    def __init__(self, ttl, clock=time.monotonic):
        self.ttl = ttl
        self._clock = time.time
        self._data = {}

    def set(self, key, value, ttl=None):
        self._data[key] = (value, self._clock() + (ttl or self.ttl))

    def get(self, key, default=None):
        item = self._data.get(key)
        if item is None:
            return default
        value, expires = item
        if self._clock() > expires:
            return default
        return value

    def __len__(self):
        return len(self._data)

    def purge(self):
        now = self._clock()
        for k, (_, e) in list(self._data.items()):
            if e < now:
                del self._data[k]
