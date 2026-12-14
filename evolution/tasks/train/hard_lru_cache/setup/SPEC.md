# LRUCache spec (in cache.py)
- `LRUCache(capacity)`: capacity < 1 raises ValueError.
- `get(key, default=None)`: returns the value and marks the key most recently used.
- `put(key, value)`: inserts or updates (both mark the key most recent). When the size exceeds capacity, evict the least recently used key.
- `peek(key, default=None)`: returns the value WITHOUT changing recency.
- `key in cache` does not change recency. `len(cache)` is the number of items.
- `keys()`: list of keys from least to most recently used.
