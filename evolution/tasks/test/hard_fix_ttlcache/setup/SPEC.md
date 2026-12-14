# TTLCache(ttl, clock=time.monotonic)
- `ttl` must be > 0 else ValueError. The injected `clock()` must be used for all time reads.
- `set(key, value, ttl=None)`: stores a value expiring at `clock() + ttl`. A per-call `ttl` overrides the default, including `0` (expires immediately); a negative per-call ttl raises ValueError.
- An entry is expired when `clock() >= expiry` (exactly at the expiry time it is already gone).
- `get(key, default=None)`: returns `default` for missing or expired entries; reading an expired entry removes it.
- `len(cache)` counts only live entries.
- `purge()` removes all expired entries and returns how many were removed.
