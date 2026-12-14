`add_item` in `cart.py` leaks state between calls because of a mutable default argument. Fix it so each call without `cart` starts a fresh list.
