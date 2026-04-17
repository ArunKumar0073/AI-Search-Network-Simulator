import random
import heapq
import threading
from collections import deque

# ═══════════════════════════════════════════════════════
#  UNIT-I  UNINFORMED SEARCH
# ═══════════════════════════════════════════════════════

# ─────────────────────────────────────────
# EXP 1 ─ BFS  (Breadth-First Search)
#   Network use: Flood fill broadcast routing
#   Explores all neighbours level by level
# ─────────────────────────────────────────
def bfs(graph, start, end):
    """
    BFS finds shortest path in terms of hop count (edges),
    not cost. Used for broadcast routing in networks.
    Returns: path, visited_order, steps (level-by-level log)
    """
    visited = set([start])
    queue   = deque([[start]])          # each element is a PATH
    steps   = []                        # step log for UI
    visited_order = [start]

    while queue:
        path = queue.popleft()
        node = path[-1]
        steps.append({
            'current': node,
            'path_so_far': list(path),
            'visited': list(visited),
            'queue_size': len(queue)
        })

        if node == end:
            return path, visited_order, steps

        for neighbour in sorted(graph.get(node, {}).keys()):
            if neighbour not in visited:
                visited.add(neighbour)
                visited_order.append(neighbour)
                queue.append(path + [neighbour])

    return [], visited_order, steps   # no path


# ─────────────────────────────────────────
# EXP 2 ─ DFS  (Depth-First Search)
#   Network use: Path discovery / topology mapping
#   Goes deep before backtracking
# ─────────────────────────────────────────
def dfs(graph, start, end):
    """
    DFS finds A path (not necessarily shortest).
    Used for network topology mapping & cycle detection.
    Returns: path, visited_order, steps
    """
    visited = set()
    steps   = []
    path_found = []

    def _dfs_recursive(node, path):
        nonlocal path_found
        if path_found:          # already found — stop
            return
        visited.add(node)
        current_path = path + [node]
        steps.append({
            'current': node,
            'path_so_far': list(current_path),
            'visited': list(visited),
            'backtrack': False
        })

        if node == end:
            path_found = list(current_path)
            return

        for neighbour in sorted(graph.get(node, {}).keys()):
            if neighbour not in visited:
                _dfs_recursive(neighbour, current_path)
            if path_found:
                return

        # Backtrack log
        steps.append({
            'current': node,
            'path_so_far': list(current_path),
            'visited': list(visited),
            'backtrack': True
        })

    _dfs_recursive(start, [])
    visited_order = [s['current'] for s in steps if not s.get('backtrack')]
    return path_found, visited_order, steps


# ═══════════════════════════════════════════════════════
#  UNIT-II  INFORMED SEARCH
# ═══════════════════════════════════════════════════════

# ─────────────────────────────────────────
# EXP 3 ─ BEST-FIRST SEARCH
#   Heuristic: estimated remaining cost h(n)
#   Greedy — always expand the node with lowest h
# ─────────────────────────────────────────
def best_first_search(graph, start, end, heuristic):
    """
    Best-First Search uses a heuristic h(n) to always
    expand the most promising node first. Greedy — does
    NOT guarantee optimal path, but is fast.
    heuristic: dict {node: estimated_cost_to_goal}
    """
    visited = set()
    # (h_value, node, path)
    pq = [(heuristic.get(start, 0), start, [start])]
    steps = []

    while pq:
        h, node, path = heapq.heappop(pq)
        if node in visited:
            continue
        visited.add(node)
        steps.append({
            'current': node,
            'h_value': h,
            'path_so_far': list(path),
            'visited': list(visited)
        })

        if node == end:
            return path, steps

        for neighbour, weight in graph.get(node, {}).items():
            if neighbour not in visited:
                h_n = heuristic.get(neighbour, 0)
                heapq.heappush(pq, (h_n, neighbour, path + [neighbour]))

    return [], steps


# ─────────────────────────────────────────
# EXP 4 ─ A* SEARCH
#   f(n) = g(n) + h(n)
#   g = actual cost so far
#   h = heuristic (estimated remaining)
#   Optimal + Complete (with admissible h)
# ─────────────────────────────────────────
def astar(graph, start, end, heuristic):
    """
    A* combines actual cost g(n) and heuristic h(n).
    Guarantees optimal path if h is admissible (never overestimates).
    Best routing algorithm for AI path finding.
    """
    # (f, g, node, path)
    open_set = [(heuristic.get(start, 0), 0, start, [start])]
    g_cost   = {start: 0}
    steps    = []

    while open_set:
        f, g, node, path = heapq.heappop(open_set)

        steps.append({
            'current': node,
            'g': g,
            'h': heuristic.get(node, 0),
            'f': f,
            'path_so_far': list(path),
            'open_size': len(open_set)
        })

        if node == end:
            return path, g, steps

        for neighbour, weight in graph.get(node, {}).items():
            new_g = g + weight
            if new_g < g_cost.get(neighbour, float('inf')):
                g_cost[neighbour] = new_g
                h_n = heuristic.get(neighbour, 0)
                f_n = new_g + h_n
                heapq.heappush(open_set, (f_n, new_g, neighbour, path + [neighbour]))

    return [], float('inf'), steps


# ═══════════════════════════════════════════════════════
#  UNIT-III  LOCAL SEARCH & ADVERSARIAL SEARCH
# ═══════════════════════════════════════════════════════

# ─────────────────────────────────────────
# EXP 5 ─ HILL CLIMBING
#   Local search: always move to better neighbour
#   Network use: QoS optimization, load balancing
#   Can get stuck at local optima
# ─────────────────────────────────────────
def hill_climbing(graph, start, end, cost_fn=None):
    """
    Hill Climbing starts at 'start' and greedily moves to
    the neighbour with best (lowest) cost toward 'end'.
    Simulates network QoS path optimization.
    cost_fn: function(node) -> score (lower = better)
    If no cost_fn, uses edge weight as heuristic.
    """
    if cost_fn is None:
        # Default heuristic: sum of weights from node onward
        def cost_fn(node, g=graph):
            return sum(g.get(node, {}).values()) if g.get(node) else 0

    current = start
    path    = [start]
    steps   = []
    visited = set([start])
    max_iters = 50    # prevent infinite loop

    for _ in range(max_iters):
        neighbours = graph.get(current, {})
        steps.append({
            'current': current,
            'current_score': cost_fn(current),
            'neighbours': {n: w for n, w in neighbours.items()},
            'path_so_far': list(path)
        })

        if current == end:
            break

        # Pick neighbour with lowest heuristic cost
        candidates = [(cost_fn(n), n) for n in neighbours if n not in visited]
        if not candidates:
            steps[-1]['stuck'] = True
            break

        best_score, best_node = min(candidates)
        current_score = cost_fn(current)

        if best_score >= current_score and best_node != end:
            # Stuck at local optimum — try random restart
            unvisited = [n for n in graph if n not in visited]
            if unvisited:
                best_node = random.choice(unvisited)
                steps[-1]['restart'] = True

        visited.add(best_node)
        path.append(best_node)
        current = best_node

    return path, steps


# ─────────────────────────────────────────
# EXP 6 ─ MINIMAX ALGORITHM
#   Adversarial search for 2-player zero-sum games
#   Network use: Simulates attacker vs defender scenario
#   MAX = Defender (maximize network security score)
#   MIN = Attacker  (minimize security / disrupt packets)
# ─────────────────────────────────────────
def minimax(node, depth, is_maximizing, game_tree, alpha=float('-inf'), beta=float('inf')):
    """
    Minimax with Alpha-Beta pruning.
    Used to simulate network attack/defense game:
      MAX player = Network Defender (maximize safety score)
      MIN player = Attacker         (minimize safety score)
    game_tree: dict {node: {'children': [...], 'value': int}}
    Returns: (best_value, best_move, steps)
    """
    steps = []

    def _minimax(node, depth, is_max, alpha, beta, path):
        node_data = game_tree.get(node, {})
        children  = node_data.get('children', [])
        value     = node_data.get('value', 0)

        steps.append({
            'node': node,
            'depth': depth,
            'is_max': is_max,
            'alpha': alpha if alpha != float('-inf') else '-∞',
            'beta':  beta  if beta  != float('inf')  else '+∞',
            'path': list(path),
            'pruned': False
        })

        # Terminal: leaf node or max depth reached
        if depth == 0 or not children:
            steps[-1]['value'] = value
            steps[-1]['terminal'] = True
            return value, node

        if is_max:
            best_val  = float('-inf')
            best_move = children[0]
            for child in children:
                val, _ = _minimax(child, depth - 1, False, alpha, beta, path + [child])
                if val > best_val:
                    best_val  = val
                    best_move = child
                alpha = max(alpha, best_val)
                if beta <= alpha:
                    steps.append({'node': child, 'depth': depth-1, 'pruned': True,
                                  'reason': f'β={beta} ≤ α={alpha}'})
                    break
            steps[-1]['value'] = best_val
            return best_val, best_move
        else:
            best_val  = float('inf')
            best_move = children[0]
            for child in children:
                val, _ = _minimax(child, depth - 1, True, alpha, beta, path + [child])
                if val < best_val:
                    best_val  = val
                    best_move = child
                beta = min(beta, best_val)
                if beta <= alpha:
                    steps.append({'node': child, 'depth': depth-1, 'pruned': True,
                                  'reason': f'β={beta} ≤ α={alpha}'})
                    break
            steps[-1]['value'] = best_val
            return best_val, best_move

    best_val, best_move = _minimax(node, depth, is_maximizing, alpha, beta, [node])
    return best_val, best_move, steps


# ─────────────────────────────────────────
# HELPER: Build default game tree for Minimax demo
# Network Attack/Defense scenario
# ─────────────────────────────────────────
def get_default_game_tree():
    """
    Models a network security game:
    Root = current network state
    MAX nodes = Defender choosing defense strategies
    MIN nodes = Attacker choosing attack vectors
    Leaf values = Security score (higher = safer)
    """
    tree = {
        'ROOT':     {'children': ['D1', 'D2', 'D3'],         'value': 0,  'label': 'Network State',       'player': 'MAX'},
        'D1':       {'children': ['A1', 'A2'],                'value': 0,  'label': 'Deploy Firewall',     'player': 'MIN'},
        'D2':       {'children': ['A3', 'A4'],                'value': 0,  'label': 'Encrypt Traffic',     'player': 'MIN'},
        'D3':       {'children': ['A5', 'A6'],                'value': 0,  'label': 'Isolate Segment',     'player': 'MIN'},
        'A1':       {'children': ['L1', 'L2'],                'value': 0,  'label': 'DDoS Attack',         'player': 'MAX'},
        'A2':       {'children': ['L3', 'L4'],                'value': 0,  'label': 'Packet Injection',    'player': 'MAX'},
        'A3':       {'children': ['L5', 'L6'],                'value': 0,  'label': 'Brute Force',         'player': 'MAX'},
        'A4':       {'children': ['L7', 'L8'],                'value': 0,  'label': 'Man-in-Middle',       'player': 'MAX'},
        'A5':       {'children': ['L9', 'L10'],               'value': 0,  'label': 'Port Scan',           'player': 'MAX'},
        'A6':       {'children': ['L11', 'L12'],              'value': 0,  'label': 'DNS Spoofing',        'player': 'MAX'},
        # Leaf nodes — security scores
        'L1':  {'children': [], 'value': 3,   'label': 'Score: 3',  'player': 'LEAF'},
        'L2':  {'children': [], 'value': 5,   'label': 'Score: 5',  'player': 'LEAF'},
        'L3':  {'children': [], 'value': 2,   'label': 'Score: 2',  'player': 'LEAF'},
        'L4':  {'children': [], 'value': 9,   'label': 'Score: 9',  'player': 'LEAF'},
        'L5':  {'children': [], 'value': 6,   'label': 'Score: 6',  'player': 'LEAF'},
        'L6':  {'children': [], 'value': 1,   'label': 'Score: 1',  'player': 'LEAF'},
        'L7':  {'children': [], 'value': 4,   'label': 'Score: 4',  'player': 'LEAF'},
        'L8':  {'children': [], 'value': 7,   'label': 'Score: 7',  'player': 'LEAF'},
        'L9':  {'children': [], 'value': 8,   'label': 'Score: 8',  'player': 'LEAF'},
        'L10': {'children': [], 'value': 2,   'label': 'Score: 2',  'player': 'LEAF'},
        'L11': {'children': [], 'value': 5,   'label': 'Score: 5',  'player': 'LEAF'},
        'L12': {'children': [], 'value': 3,   'label': 'Score: 3',  'player': 'LEAF'},
    }
    return tree


# ═══════════════════════════════════════════════════════
#  ORIGINAL ALGORITHMS (kept from previous version)
# ═══════════════════════════════════════════════════════

# ─────────────────────────────────────────
# DIJKSTRA - Shortest Path (weighted)
# ─────────────────────────────────────────
def dijkstra(graph, start, end, trusted_nodes=None):
    dist = {node: float('inf') for node in graph}
    dist[start] = 0
    prev = {node: None for node in graph}
    pq   = [(0, start)]
    visited = set()
    steps   = []

    while pq:
        cost, u = heapq.heappop(pq)
        if u in visited:
            continue
        visited.add(u)
        steps.append({'node': u, 'cost': cost, 'visited': list(visited)})
        if u == end:
            break
        for v, weight in graph.get(u, {}).items():
            if trusted_nodes and v not in trusted_nodes and v != end:
                continue
            new_cost = cost + weight
            if new_cost < dist[v]:
                dist[v] = new_cost
                prev[v] = u
                heapq.heappush(pq, (new_cost, v))

    path = []
    node = end
    while node is not None:
        path.append(node)
        node = prev[node]
    path.reverse()
    if not path or path[0] != start:
        return [], float('inf'), steps
    return path, dist[end], steps


# ─────────────────────────────────────────
# KRUSKAL - MST
# ─────────────────────────────────────────
def find(parent, i):
    if parent[i] != i:
        parent[i] = find(parent, parent[i])
    return parent[i]

def union(parent, rank, x, y):
    rx, ry = find(parent, x), find(parent, y)
    if rank[rx] < rank[ry]:   parent[rx] = ry
    elif rank[rx] > rank[ry]: parent[ry] = rx
    else: parent[ry] = rx; rank[rx] += 1

def kruskal(nodes, edges):
    edges_sorted = sorted(edges, key=lambda x: x[2])
    parent = {n: n for n in nodes}
    rank   = {n: 0 for n in nodes}
    mst    = []
    total_cost = 0
    steps  = []
    for u, v, w in edges_sorted:
        pu, pv = find(parent, u), find(parent, v)
        if pu != pv:
            union(parent, rank, u, v)
            mst.append((u, v, w))
            total_cost += w
            steps.append({'edge': (u, v, w), 'mst_so_far': list(mst), 'cost': total_cost})
    return mst, total_cost, steps


# ─────────────────────────────────────────
# QUICK SORT
# ─────────────────────────────────────────
def quick_sort(packets, steps=None, key='id'):
    if steps is None: steps = []
    if len(packets) <= 1: return packets
    pivot  = packets[len(packets) // 2]
    left   = [p for p in packets if p[key] < pivot[key]]
    middle = [p for p in packets if p[key] == pivot[key]]
    right  = [p for p in packets if p[key] > pivot[key]]
    steps.append({'pivot': pivot[key], 'left': [p[key] for p in left],
                  'middle': [p[key] for p in middle], 'right': [p[key] for p in right]})
    return quick_sort(left, steps, key) + middle + quick_sort(right, steps, key)


# ─────────────────────────────────────────
# MERGE SORT
# ─────────────────────────────────────────
def merge_sort(packets, steps=None, key='id'):
    if steps is None: steps = []
    if len(packets) <= 1: return packets
    mid   = len(packets) // 2
    left  = merge_sort(packets[:mid], steps, key)
    right = merge_sort(packets[mid:], steps, key)
    merged = _merge(left, right, key)
    steps.append({'left': [p[key] for p in left], 'right': [p[key] for p in right],
                  'merged': [p[key] for p in merged]})
    return merged

def _merge(left, right, key='id'):
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i][key] <= right[j][key]: result.append(left[i]); i += 1
        else: result.append(right[j]); j += 1
    return result + left[i:] + right[j:]

def parallel_merge_sort(packets, key='id'):
    steps   = []
    results = [None, None]
    if len(packets) <= 1: return packets, steps
    mid = len(packets) // 2

    def sort_left():  results[0] = merge_sort(packets[:mid], steps, key)
    def sort_right(): results[1] = merge_sort(packets[mid:], steps, key)

    t1 = threading.Thread(target=sort_left)
    t2 = threading.Thread(target=sort_right)
    t1.start(); t2.start(); t1.join(); t2.join()
    merged = _merge(results[0], results[1], key)
    steps.append({'type': 'parallel_merge', 'left': [p[key] for p in results[0]],
                  'right': [p[key] for p in results[1]], 'merged': [p[key] for p in merged]})
    return merged, steps


# ─────────────────────────────────────────
# KNAPSACK
# ─────────────────────────────────────────
def knapsack(packets, bandwidth_limit):
    n  = len(packets)
    W  = bandwidth_limit
    dp = [[0] * (W + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        p      = packets[i-1]
        weight = p['size']
        value  = p.get('priority', 1)
        for w in range(W + 1):
            dp[i][w] = dp[i-1][w]
            if weight <= w:
                dp[i][w] = max(dp[i][w], dp[i-1][w - weight] + value)
    selected = []
    w = W
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i-1][w]:
            selected.append(packets[i-1])
            w -= packets[i-1]['size']
    return selected, dp[n][W]


# ─────────────────────────────────────────
# PACKET LOSS + REASSEMBLY
# ─────────────────────────────────────────
XOR_KEY = 42

def xor_encrypt(text):
    return ''.join(chr(ord(c) ^ XOR_KEY) for c in text)

def xor_decrypt(text):
    return xor_encrypt(text)

def packetize_message(message, packet_size=8, encrypt=True):
    packets = []
    chunks  = [message[i:i+packet_size] for i in range(0, len(message), packet_size)]
    for idx, chunk in enumerate(chunks):
        encrypted = xor_encrypt(chunk) if encrypt else chunk
        packets.append({'id': idx, 'data': encrypted, 'original': chunk,
                        'size': len(chunk), 'checksum': sum(ord(c) for c in chunk) % 256,
                        'encrypted': encrypt})
    return packets

def simulate_transmission(packets, loss_rate=0.2):
    transmitted, lost = [], []
    for p in packets:
        if random.random() < loss_rate: lost.append(p['id'])
        else: transmitted.append(p)
    return transmitted, lost

def retransmit(all_packets, lost_ids):
    return [p for p in all_packets if p['id'] in lost_ids]

def reassemble(packets):
    sorted_packets = sorted(packets, key=lambda p: p['id'])
    message = ''
    for p in sorted_packets:
        data = p['data']
        if p.get('encrypted'): data = xor_decrypt(data)
        message += data
    return message


# ─────────────────────────────────────────
# DEFAULT NETWORK + HEURISTICS
# ─────────────────────────────────────────
def get_default_network():
    nodes = ['PC-A', 'PC-B', 'PC-C', 'Router-1', 'Router-2', 'Switch-1', 'Switch-2', 'Server']
    graph = {
        'PC-A':     {'Switch-1': 2, 'Router-1': 5},
        'PC-B':     {'Switch-1': 1},
        'PC-C':     {'Switch-2': 3},
        'Switch-1': {'PC-A': 2, 'PC-B': 1, 'Router-1': 2},
        'Switch-2': {'PC-C': 3, 'Router-2': 2},
        'Router-1': {'Switch-1': 2, 'Router-2': 4, 'Server': 6, 'PC-A': 5},
        'Router-2': {'Switch-2': 2, 'Router-1': 4, 'Server': 3},
        'Server':   {'Router-1': 6, 'Router-2': 3},
    }
    edges = [
        ('PC-A','Switch-1',2), ('PC-B','Switch-1',1), ('PC-C','Switch-2',3),
        ('Switch-1','Router-1',2), ('Switch-2','Router-2',2),
        ('Router-1','Router-2',4), ('Router-1','Server',6), ('Router-2','Server',3),
    ]
    trusted = list(graph.keys())
    return nodes, graph, edges, trusted


def get_default_heuristic(goal='Server'):
    """
    Straight-line heuristic estimates (hop-weighted distance to goal).
    These are admissible for A* on this network.
    """
    heuristics = {
        'Server':   {'PC-A': 8,  'PC-B': 9,  'PC-C': 7,
                     'Switch-1': 6, 'Switch-2': 5,
                     'Router-1': 4, 'Router-2': 3, 'Server': 0},
        'PC-A':     {'Server': 8, 'PC-B': 3,  'PC-C': 7,
                     'Switch-1': 2, 'Switch-2': 6,
                     'Router-1': 4, 'Router-2': 7, 'PC-A': 0},
    }
    return heuristics.get(goal, {n: 0 for n in get_default_network()[0]})
