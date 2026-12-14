# ratelimit.py
`TokenBucket(capacity, refill_per_sec, clock=time.monotonic)`
- capacity <= 0 or refill_per_sec <= 0 raises ValueError. The bucket starts full. Tokens refill continuously (fractions allowed), capped at capacity.
- `allow(cost=1)` -> bool: takes `cost` tokens if available. `cost <= 0` or `cost > capacity` raises ValueError. A refused call takes nothing.
- `retry_after(cost=1)` -> seconds (float) until `cost` tokens are available; `0.0` if they already are. Same cost validation.
- If the clock goes backwards, no tokens are added and no time is "lost": later refill is measured from the latest time seen so far.

`KeyedLimiter(capacity, refill_per_sec, clock=time.monotonic)`
- `allow(key, cost=1)`: one independent TokenBucket per key, created lazily and sharing the clock.
