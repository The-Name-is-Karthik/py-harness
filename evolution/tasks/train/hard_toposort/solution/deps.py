import heapq


class CycleError(ValueError):
    def __init__(self, cycle):
        super().__init__('dependency cycle: ' + ' -> '.join(cycle))
        self.cycle = cycle


def resolve(graph):
    nodes = set(graph)
    for ds in graph.values():
        nodes.update(ds)
    deps = {n: set(graph.get(n, ())) for n in nodes}
    dependents = {n: [] for n in nodes}
    for n, ds in deps.items():
        for d in ds:
            dependents[d].append(n)
    pending = {n: len(ds) for n, ds in deps.items()}
    heap = [n for n, c in pending.items() if c == 0]
    heapq.heapify(heap)
    order = []
    while heap:
        n = heapq.heappop(heap)
        order.append(n)
        for m in dependents[n]:
            pending[m] -= 1
            if pending[m] == 0:
                heapq.heappush(heap, m)
    if len(order) < len(nodes):
        done = set(order)
        remaining = {n for n in nodes if n not in done}
        n = min(remaining)
        stack = []
        index = {}
        while n not in index:
            index[n] = len(stack)
            stack.append(n)
            n = min(d for d in deps[n] if d in remaining)
        cyc = stack[index[n]:]
        i = cyc.index(min(cyc))
        cyc = cyc[i:] + cyc[:i]
        raise CycleError(cyc + [cyc[0]])
    return order
