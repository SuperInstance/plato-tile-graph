"""Tile graph — directed graph for tile relationships with adjacency, clustering, and analytics."""
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum

class EdgeType(Enum):
    DEPENDS = "depends"
    DERIVES = "derives"
    CONTRADICTS = "contradicts"
    SUPPORTS = "supports"
    REFERENCES = "references"
    CONTAINS = "contains"
    SUPERSEDES = "supersedes"

@dataclass
class TileEdge:
    source: str
    target: str
    edge_type: EdgeType
    weight: float = 1.0
    created_at: float = field(default_factory=time.time)

@dataclass
class GraphMetrics:
    nodes: int = 0
    edges: int = 0
    density: float = 0.0
    avg_degree: float = 0.0
    connected_components: int = 0
    bridges: int = 0
    clusters: int = 0

class TileGraph:
    def __init__(self):
        self._adj: dict[str, list[TileEdge]] = defaultdict(list)
        self._reverse: dict[str, list[TileEdge]] = defaultdict(list)
        self._edges: list[TileEdge] = []

    def add_edge(self, source: str, target: str, edge_type: str = "references",
                 weight: float = 1.0) -> TileEdge:
        et = EdgeType(edge_type)
        edge = TileEdge(source=source, target=target, edge_type=et, weight=weight)
        self._adj[source].append(edge)
        self._reverse[target].append(edge)
        self._edges.append(edge)
        return edge

    def remove_edge(self, source: str, target: str) -> int:
        before = len(self._edges)
        self._adj[source] = [e for e in self._adj[source] if e.target != target]
        self._reverse[target] = [e for e in self._reverse[target] if e.source != source]
        self._edges = [e for e in self._edges if not (e.source == source and e.target == target)]
        return before - len(self._edges)

    def neighbors(self, tile_id: str, direction: str = "out") -> list[str]:
        store = self._adj if direction == "out" else self._reverse
        return list(set(e.target if direction == "out" else e.source for e in store.get(tile_id, [])))

    def edges_of(self, tile_id: str) -> list[TileEdge]:
        out = self._adj.get(tile_id, [])
        inn = self._reverse.get(tile_id, [])
        return out + inn

    def shortest_path(self, source: str, target: str, max_depth: int = 20) -> Optional[list[str]]:
        if source == target:
            return [source]
        visited = {source}
        queue = deque([(source, [source])])
        while queue:
            current, path = queue.popleft()
            if len(path) > max_depth:
                continue
            for edge in self._adj.get(current, []):
                if edge.target not in visited:
                    new_path = path + [edge.target]
                    if edge.target == target:
                        return new_path
                    visited.add(edge.target)
                    queue.append((edge.target, new_path))
        return None

    def bfs_reachable(self, tile_id: str, max_depth: int = 5) -> set[str]:
        visited = {tile_id}
        queue = deque([(tile_id, 0)])
        while queue:
            current, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for edge in self._adj.get(current, []):
                if edge.target not in visited:
                    visited.add(edge.target)
                    queue.append((edge.target, depth + 1))
        return visited

    def connected_components(self) -> list[list[str]]:
        visited = set()
        components = []
        for tile_id in self.nodes:
            if tile_id not in visited:
                component = []
                queue = deque([tile_id])
                visited.add(tile_id)
                while queue:
                    node = queue.popleft()
                    component.append(node)
                    for edge in self._adj.get(node, []):
                        if edge.target not in visited:
                            visited.add(edge.target)
                            queue.append(edge.target)
                    for edge in self._reverse.get(node, []):
                        if edge.source not in visited:
                            visited.add(edge.source)
                            queue.append(edge.source)
                components.append(component)
        return components

    def find_bridges(self) -> list[tuple[str, str]]:
        """Find bridge edges whose removal disconnects the graph (Tarjan's algorithm)."""
        disc = {}
        low = {}
        timer = [0]
        bridges = []
        visited = set()

        def dfs(node, parent):
            visited.add(node)
            disc[node] = low[node] = timer[0]
            timer[0] += 1
            for edge in self._adj.get(node, []):
                neighbor = edge.target
                if neighbor not in visited:
                    dfs(neighbor, node)
                    low[node] = min(low[node], low[neighbor])
                    if low[neighbor] > disc[node]:
                        bridges.append((node, neighbor))
                elif neighbor != parent:
                    low[node] = min(low[node], disc[neighbor])

        for node in self.nodes:
            if node not in visited:
                dfs(node, None)
        return bridges

    def topological_sort(self) -> list[str]:
        in_degree = defaultdict(int)
        for e in self._edges:
            in_degree[e.target] += 1
        queue = deque([n for n in self.nodes if in_degree.get(n, 0) == 0])
        order = []
        while queue:
            node = queue.popleft()
            order.append(node)
            for edge in self._adj.get(node, []):
                in_degree[edge.target] -= 1
                if in_degree[edge.target] == 0:
                    queue.append(edge.target)
        return order

    def clustering_coefficient(self, tile_id: str) -> float:
        neighbors = set(self.neighbors(tile_id))
        if len(neighbors) < 2:
            return 0.0
        possible = len(neighbors) * (len(neighbors) - 1) / 2
        actual = 0
        neighbor_list = list(neighbors)
        for i in range(len(neighbor_list)):
            for j in range(i + 1, len(neighbor_list)):
                if neighbor_list[j] in self._adj.get(neighbor_list[i], []):
                    actual += 1
        return actual / possible if possible > 0 else 0.0

    def by_type(self, edge_type: str) -> list[TileEdge]:
        return [e for e in self._edges if e.edge_type.value == edge_type]

    def subgraph(self, tile_ids: set[str]) -> 'TileGraph':
        sub = TileGraph()
        for edge in self._edges:
            if edge.source in tile_ids and edge.target in tile_ids:
                sub.add_edge(edge.source, edge.target, edge.edge_type.value, edge.weight)
        return sub

    @property
    def nodes(self) -> set[str]:
        node_set = set()
        for e in self._edges:
            node_set.add(e.source)
            node_set.add(e.target)
        return node_set

    def metrics(self) -> GraphMetrics:
        n = len(self.nodes)
        e = len(self._edges)
        max_edges = n * (n - 1) if n > 1 else 1
        return GraphMetrics(
            nodes=n, edges=e,
            density=e / max_edges if max_edges > 0 else 0,
            avg_degree=2 * e / n if n > 0 else 0,
            connected_components=len(self.connected_components()),
            bridges=len(self.find_bridges()),
            clusters=sum(1 for n in self.nodes if self.clustering_coefficient(n) > 0.5)
        )
