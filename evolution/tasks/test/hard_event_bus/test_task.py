from events import EventBus


def test_priority_then_subscription_order():
    bus, seen = EventBus(), []
    bus.subscribe('e', lambda: seen.append('low'), priority=-1)
    bus.subscribe('e', lambda: seen.append('first0'))
    bus.subscribe('e', lambda: seen.append('high'), priority=5)
    bus.subscribe('e', lambda: seen.append('second0'))
    bus.emit('e')
    assert seen == ['high', 'first0', 'second0', 'low']


def test_results_and_args():
    bus = EventBus()
    bus.subscribe('add', lambda a, b=0: a + b)
    bus.subscribe('add', lambda a, b=0: a * b, priority=1)
    assert bus.emit('add', 3, b=4) == [12, 7]
    assert bus.emit('nothing') == []


def test_wildcard_gets_event_name_and_orders_with_exact():
    bus, seen = EventBus(), []
    bus.subscribe('x', lambda v: seen.append(('exact', v)))
    bus.subscribe('*', lambda ev, v: seen.append(('wild', ev, v)), priority=1)
    bus.emit('x', 1)
    bus.emit('y', 2)
    assert seen == [('wild', 'x', 1), ('exact', 1), ('wild', 'y', 2)]


def test_once():
    bus, calls = EventBus(), []
    bus.subscribe('e', lambda: calls.append(1), once=True)
    bus.emit('e')
    bus.emit('e')
    assert calls == [1]


def test_once_reentrant_emit_calls_once():
    bus, calls = EventBus(), []

    def h():
        calls.append(1)
        bus.emit('e')

    bus.subscribe('e', h, once=True)
    bus.emit('e')
    assert calls == [1]


def test_unsubscribe_idempotent():
    bus = EventBus()
    t = bus.subscribe('e', lambda: 1)
    assert bus.unsubscribe(t) is True
    assert bus.unsubscribe(t) is False
    assert bus.emit('e') == []


def test_errors_isolated_and_recorded():
    bus = EventBus()

    def boom():
        raise RuntimeError('x')

    bus.subscribe('e', boom, priority=2)
    bus.subscribe('e', lambda: 'ok')
    assert bus.emit('e') == ['ok']
    assert len(bus.errors) == 1
    ev, handler, exc = bus.errors[0]
    assert ev == 'e' and handler is boom and isinstance(exc, RuntimeError)


def test_subscribe_during_emit_not_called_until_next():
    bus, seen = EventBus(), []

    def first():
        seen.append('first')
        bus.subscribe('e', lambda: seen.append('late'))

    bus.subscribe('e', first, once=True)
    bus.emit('e')
    assert seen == ['first']
    bus.emit('e')
    assert seen == ['first', 'late']


def test_unsubscribe_during_emit_prevents_call():
    bus, seen = EventBus(), []
    tokens = {}

    def killer():
        bus.unsubscribe(tokens['victim'])
        seen.append('killer')

    bus.subscribe('e', killer, priority=1)
    tokens['victim'] = bus.subscribe('e', lambda: seen.append('victim'))
    bus.emit('e')
    assert seen == ['killer']
