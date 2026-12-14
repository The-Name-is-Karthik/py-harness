import itertools


class EventBus:
    def __init__(self):
        self._subs = []
        self._seq = itertools.count()
        self.errors = []

    def subscribe(self, event, handler, priority=0, once=False):
        token = next(self._seq)
        self._subs.append({'token': token, 'event': event, 'handler': handler,
                           'priority': priority, 'once': once, 'active': True})
        return token

    def unsubscribe(self, token):
        for s in self._subs:
            if s['token'] == token:
                s['active'] = False
                self._subs.remove(s)
                return True
        return False

    def emit(self, event, *args, **kwargs):
        matching = [s for s in self._subs if s['event'] in (event, '*')]
        matching.sort(key=lambda s: (-s['priority'], s['token']))
        results = []
        for s in matching:
            if not s['active']:
                continue
            if s['once']:
                s['active'] = False
                self._subs.remove(s)
            try:
                if s['event'] == '*':
                    r = s['handler'](event, *args, **kwargs)
                else:
                    r = s['handler'](*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                self.errors.append((event, s['handler'], exc))
                continue
            results.append(r)
        return results
