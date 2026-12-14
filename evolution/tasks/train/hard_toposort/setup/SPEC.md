# deps.py
`resolve(graph)`: `graph` maps a node to the list of nodes it depends on. Return a list of all nodes (including nodes that only appear as dependencies) in an order where every node comes after its dependencies.
- Deterministic: among nodes that are ready, always emit the alphabetically smallest first.
- Duplicate dependencies are fine.
- If there is a cycle raise `CycleError` (a subclass of ValueError) with attribute `.cycle`: a list of the nodes in the cycle following dependency edges, rotated to start at the alphabetically smallest node of the cycle and ending with that node again, e.g. `['a', 'b', 'c', 'a']` when a depends on b, b on c and c on a. A node depending on itself gives `['a', 'a']`.
