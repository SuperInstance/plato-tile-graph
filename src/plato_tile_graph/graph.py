"""Tile dependency graph with BFS, DFS, and Kahn's algorithm."""

from collections import deque

class TileGraph:
    def __init__(self):
        self._adj: dict[str, list[str]] = {}
        self._rev: dict[str, list[str]] = {}
        self._meta: dict[str, dict] = {}

    def add_node(self, tile_id: str, metadata: dict = None):
        if tile_id not in self._adj:
            self._adj[tile_id] = []
            self._rev[tile_id] = []
            self._meta[tile_id] = metadata or {}

    def add_edge(self, from_id: str, to_id: str):
        self.add_node(from_id)
        self.add_node(to_id)
        if to_id not in self._adj[from_id]:
            self._adj[from_id].append(to_id)
        if from_id not in self._rev[to_id]:
            self._rev[to_id].append(from_id)

    def remove_node(self, tile_id: str):
        for dep in self._adj.pop(tile_id, []):
            if tile_id in self._rev.get(dep, []):
                self._rev[dep].remove(tile_id)
        for dep in self._rev.pop(tile_id, []):
            if tile_id in self._adj.get(dep, []):
                self._adj[dep].remove(tile_id)
        self._meta.pop(tile_id, None)

    def remove_edge(self, from_id: str, to_id: str):
        if to_id in self._adj.get(from_id, []):
            self._adj[from_id].remove(to_id)
        if from_id in self._rev.get(to_id, []):
            self._rev[to_id].remove(from_id)

    def downstream(self, tile_id: str) -> list[str]:
        visited, queue, result = set(), deque(), []
        for dep in self._adj.get(tile_id, []):
            queue.append(dep)
        while queue:
            n = queue.popleft()
            if n not in visited:
                visited.add(n)
                result.append(n)
                queue.extend(self._adj.get(n, []))
        return result

    def upstream(self, tile_id: str) -> list[str]:
        visited, queue, result = set(), deque(), []
        for dep in self._rev.get(tile_id, []):
            queue.append(dep)
        while queue:
            n = queue.popleft()
            if n not in visited:
                visited.add(n)
                result.append(n)
                queue.extend(self._rev.get(n, []))
        return result

    def impact_radius(self, tile_id: str) -> int:
        visited, queue = set(), deque()
        for dep in self._adj.get(tile_id, []):
            queue.append((dep, 1))
        max_depth = 0
        while queue:
            n, d = queue.popleft()
            if n in visited: continue
            visited.add(n)
            max_depth = max(max_depth, d)
            queue.extend((dep, d + 1) for dep in self._adj.get(n, []))
        return max_depth

    def has_cycle(self) -> bool:
        white, gray = set(self._adj.keys()), set()
        for node in list(white):
            if node in white and self._dfs_cycle(node, white, gray):
                return True
        return False

    def _dfs_cycle(self, node, white, gray):
        white.discard(node)
        gray.add(node)
        for dep in self._adj.get(node, []):
            if dep in gray: return True
            if dep in white and self._dfs_cycle(dep, white, gray): return True
        gray.discard(node)
        return False

    def topological_sort(self) -> list[str] | None:
        in_deg = {n: 0 for n in self._adj}
        for deps in self._adj.values():
            for d in deps:
                if d in in_deg: in_deg[d] = in_deg.get(d, 0) + 1
        queue = deque(n for n, d in in_deg.items() if d == 0)
        result = []
        while queue:
            n = queue.popleft()
            result.append(n)
            for dep in self._adj.get(n, []):
                if dep in in_deg:
                    in_deg[dep] -= 1
                    if in_deg[dep] == 0:
                        queue.append(dep)
        return result if len(result) == len(self._adj) else None

    def critical_path_length(self) -> int:
        memo: dict[str, int] = {}
        def _lp(n):
            if n in memo: return memo[n]
            deps = self._rev.get(n, [])
            if not deps:
                memo[n] = 0
            else:
                memo[n] = 1 + max(_lp(d) for d in deps)
            return memo[n]
        for n in self._adj:
            _lp(n)
        return max(memo.values(), default=0)

    @property
    def nodes(self) -> set[str]:
        return set(self._adj.keys())

    @property
    def edges(self) -> list[tuple[str, str]]:
        return [(f, t) for f, ts in self._adj.items() for t in ts]

    @property
    def stats(self) -> dict:
        return {"node_count": len(self._adj), "edge_count": len(self.edges),
                "has_cycle": self.has_cycle(), "critical_path": self.critical_path_length()}
