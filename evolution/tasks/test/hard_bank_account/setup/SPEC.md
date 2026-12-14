# bank.py
Use `decimal.Decimal` for money.
- `InsufficientFunds` is a subclass of ValueError.
- `Account(owner, balance=0, overdraft_limit=0)`; `balance` and `overdraft_limit` become Decimals (via `Decimal(str(x))`).
- Amounts passed to operations may be int, str or Decimal. float or bool raises TypeError. Non-numeric strings or amounts <= 0 raise ValueError.
- `deposit(amount)`, `withdraw(amount)`.
- A withdrawal that leaves the balance below zero also charges an overdraft fee of `Decimal('5.00')` (separately, after the withdrawal). The withdrawal is allowed only if balance - amount - fee (fee only when the balance would go negative) is >= -overdraft_limit; otherwise raise InsufficientFunds and change nothing.
- `transfer(src, dst, amount)` (module-level function): withdraw-style debit from `src` (fee rules apply) and a credit to `dst`. It is atomic: on any failure neither account changes (and nothing is added to history). `src is dst` raises ValueError.
- `history` is a tuple of `(kind, amount, balance_after)` entries in order. Kinds: `deposit`, `withdraw`, `fee`, `transfer_out`, `transfer_in`. A fee is its own entry right after the debit entry. Failed operations record nothing. The returned tuple is a copy.
