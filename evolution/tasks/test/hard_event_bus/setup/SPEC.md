# events.py: EventBus
- `subscribe(event, handler, priority=0, once=False)` -> token (an int). Event name `'*'` subscribes to every event; such handlers are called with the event name as the first argument, followed by the emit arguments. Normal handlers get only the emit arguments.
- `unsubscribe(token)` -> True if something was removed, False otherwise (idempotent).
- `emit(event, *args, **kwargs)` -> list of the return values of handlers that ran without raising, in call order.
  - Handlers run by priority descending, ties by subscription order; wildcard and exact subscribers are ordered together.
  - A handler that raises does not stop the others; the exception is appended to `bus.errors` as a tuple `(event, handler, exception)`.
  - `once=True` handlers are removed before they are called, so re-entrant emits never call them twice.
  - Handlers subscribed during an emit are NOT called in that emit. A handler unsubscribed during an emit before its turn is NOT called.
