from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
import json, random

from .algorithms import (
    bfs, dfs, best_first_search, astar,
    hill_climbing, minimax, get_default_game_tree,
    dijkstra, kruskal, quick_sort, merge_sort,
    parallel_merge_sort, knapsack,
    packetize_message, simulate_transmission, retransmit,
    reassemble, get_default_network, get_default_heuristic,
)

# ─────────────────────────────────────────────────
def dashboard(request):
    nodes, graph, edges, trusted = get_default_network()
    return render(request, 'simulator/dashboard.html', {
        'nodes': json.dumps(nodes),
        'graph': json.dumps(graph),
        'edges': json.dumps(edges),
    })

# ─────────────────────────────────────────────────
def _get_network_from_request(data):
    custom_nodes = data.get('custom_nodes')
    custom_edges = data.get('custom_edges')
    nodes, graph, edges, trusted = get_default_network()
    if custom_nodes and custom_edges:
        nodes = custom_nodes
        graph = {}
        for e in custom_edges:
            u, v, w = e['from'], e['to'], int(e['weight'])
            graph.setdefault(u, {})[v] = w
            graph.setdefault(v, {})[u] = w
        edges   = [(e['from'], e['to'], int(e['weight'])) for e in custom_edges]
        trusted = nodes
    return nodes, graph, edges, trusted

# ─────────────────────────────────────────────────
@csrf_exempt
def api_bfs(request):
    """EXP 1 — BFS"""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST only'}, status=405)
    data   = json.loads(request.body)
    source = data.get('source', 'PC-A')
    dest   = data.get('destination', 'Server')
    nodes, graph, edges, trusted = _get_network_from_request(data)

    path, visited_order, steps = bfs(graph, source, dest)
    return JsonResponse({
        'algorithm': 'BFS',
        'path': path,
        'hops': len(path) - 1 if path else -1,
        'visited_order': visited_order,
        'steps': steps[:20],
        'nodes_explored': len(visited_order),
    })

# ─────────────────────────────────────────────────
@csrf_exempt
def api_dfs(request):
    """EXP 2 — DFS"""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST only'}, status=405)
    data   = json.loads(request.body)
    source = data.get('source', 'PC-A')
    dest   = data.get('destination', 'Server')
    nodes, graph, edges, trusted = _get_network_from_request(data)

    path, visited_order, steps = dfs(graph, source, dest)
    return JsonResponse({
        'algorithm': 'DFS',
        'path': path,
        'hops': len(path) - 1 if path else -1,
        'visited_order': visited_order,
        'steps': steps[:30],
        'nodes_explored': len(visited_order),
    })

# ─────────────────────────────────────────────────
@csrf_exempt
def api_best_first(request):
    """EXP 3 — Best-First Search"""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST only'}, status=405)
    data   = json.loads(request.body)
    source = data.get('source', 'PC-A')
    dest   = data.get('destination', 'Server')
    nodes, graph, edges, trusted = _get_network_from_request(data)
    heuristic = get_default_heuristic(dest)

    path, steps = best_first_search(graph, source, dest, heuristic)
    total_cost  = 0
    for i in range(len(path) - 1):
        total_cost += graph.get(path[i], {}).get(path[i+1], 0)

    return JsonResponse({
        'algorithm': 'Best-First Search',
        'heuristic': heuristic,
        'path': path,
        'total_cost': total_cost,
        'steps': steps[:20],
        'nodes_explored': len(steps),
    })

# ─────────────────────────────────────────────────
@csrf_exempt
def api_astar(request):
    """EXP 4 — A* Search"""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST only'}, status=405)
    data   = json.loads(request.body)
    source = data.get('source', 'PC-A')
    dest   = data.get('destination', 'Server')
    nodes, graph, edges, trusted = _get_network_from_request(data)
    heuristic = get_default_heuristic(dest)

    path, cost, steps = astar(graph, source, dest, heuristic)
    return JsonResponse({
        'algorithm': 'A* Search',
        'heuristic': heuristic,
        'path': path,
        'total_cost': cost if cost != float('inf') else -1,
        'steps': steps[:20],
        'nodes_explored': len(steps),
    })

# ─────────────────────────────────────────────────
@csrf_exempt
def api_hill_climbing(request):
    """EXP 5 — Hill Climbing"""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST only'}, status=405)
    data   = json.loads(request.body)
    source = data.get('source', 'PC-A')
    dest   = data.get('destination', 'Server')
    nodes, graph, edges, trusted = _get_network_from_request(data)

    path, steps = hill_climbing(graph, source, dest)
    total_cost  = 0
    for i in range(len(path) - 1):
        total_cost += graph.get(path[i], {}).get(path[i+1], 0)

    return JsonResponse({
        'algorithm': 'Hill Climbing',
        'path': path,
        'total_cost': total_cost,
        'steps': steps[:20],
        'reached_goal': path[-1] == dest if path else False,
        'restarts': sum(1 for s in steps if s.get('restart')),
        'stuck': any(s.get('stuck') for s in steps),
    })

# ─────────────────────────────────────────────────
@csrf_exempt
def api_minimax(request):
    """EXP 6 — Minimax"""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST only'}, status=405)
    data  = json.loads(request.body)
    depth = int(data.get('depth', 3))
    game_tree = get_default_game_tree()

    best_val, best_move, steps = minimax('ROOT', depth, True, game_tree)
    return JsonResponse({
        'algorithm': 'Minimax (α-β pruning)',
        'best_value': best_val,
        'best_move': best_move,
        'steps': steps[:40],
        'nodes_explored': len(steps),
        'pruned': sum(1 for s in steps if s.get('pruned')),
        'game_tree': {k: {'label': v['label'], 'player': v['player'],
                          'value': v['value'], 'children': v['children']}
                      for k, v in game_tree.items()},
    })

# ─────────────────────────────────────────────────
@csrf_exempt
def api_compare(request):
    """Compare all 4 path algorithms on same source→dest"""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST only'}, status=405)
    data   = json.loads(request.body)
    source = data.get('source', 'PC-A')
    dest   = data.get('destination', 'Server')
    nodes, graph, edges, trusted = _get_network_from_request(data)
    heuristic = get_default_heuristic(dest)

    def path_cost(p):
        c = 0
        for i in range(len(p)-1):
            c += graph.get(p[i], {}).get(p[i+1], 0)
        return c

    bfs_path, bfs_vis, _   = bfs(graph, source, dest)
    dfs_path, dfs_vis, _   = dfs(graph, source, dest)
    bf_path,  bf_steps     = best_first_search(graph, source, dest, heuristic)
    as_path,  as_cost, _   = astar(graph, source, dest, heuristic)
    hc_path,  _            = hill_climbing(graph, source, dest)
    dij_path, dij_cost, _  = dijkstra(graph, source, dest, trusted)

    return JsonResponse({
        'source': source, 'dest': dest,
        'results': {
            'BFS':          {'path': bfs_path, 'hops': len(bfs_path)-1, 'cost': path_cost(bfs_path), 'explored': len(bfs_vis)},
            'DFS':          {'path': dfs_path, 'hops': len(dfs_path)-1, 'cost': path_cost(dfs_path), 'explored': len(dfs_vis)},
            'Best-First':   {'path': bf_path,  'hops': len(bf_path)-1,  'cost': path_cost(bf_path),  'explored': len(bf_steps)},
            'A*':           {'path': as_path,  'hops': len(as_path)-1,  'cost': as_cost,             'explored': len(as_path)},
            'Hill Climbing':{'path': hc_path,  'hops': len(hc_path)-1,  'cost': path_cost(hc_path),  'explored': len(hc_path)},
            'Dijkstra':     {'path': dij_path, 'hops': len(dij_path)-1, 'cost': dij_cost,            'explored': len(nodes)},
        }
    })

# ─────────────────────────────────────────────────
@csrf_exempt
def simulate_full(request):
    """Full packet simulation (original)"""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST only'}, status=405)
    data       = json.loads(request.body)
    message    = data.get('message', 'Hello Network!')
    source     = data.get('source', 'PC-A')
    dest       = data.get('destination', 'Server')
    packet_size= int(data.get('packet_size', 8))
    loss_rate  = float(data.get('loss_rate', 0.2))
    bandwidth  = int(data.get('bandwidth', 30))
    sort_algo  = data.get('sort_algo', 'quick')
    encrypt    = data.get('encrypt', True)
    nodes, graph, edges, trusted = _get_network_from_request(data)

    result  = {}
    packets = packetize_message(message, packet_size, encrypt)
    result['packets']       = packets
    result['total_packets'] = len(packets)

    path, cost, _ = dijkstra(graph, source, dest, trusted)
    result['path']      = path
    result['path_cost'] = cost if cost != float('inf') else -1

    mst, mst_cost, _ = kruskal(nodes, edges)
    result['mst']      = [{'u': e[0], 'v': e[1], 'w': e[2]} for e in mst]
    result['mst_cost'] = mst_cost

    shuffled   = packets.copy(); random.shuffle(shuffled)
    sort_steps = []
    if sort_algo == 'quick':
        sorted_packets = quick_sort([dict(p) for p in shuffled], sort_steps)
        result['sort_algo_used'] = 'Quick Sort'
    elif sort_algo == 'merge':
        sorted_packets = merge_sort([dict(p) for p in shuffled], sort_steps)
        result['sort_algo_used'] = 'Merge Sort'
    else:
        sorted_packets, sort_steps = parallel_merge_sort([dict(p) for p in shuffled])
        result['sort_algo_used'] = 'Parallel Merge Sort'

    result['shuffled_order'] = [p['id'] for p in shuffled]
    result['sorted_order']   = [p['id'] for p in sorted_packets]
    result['sort_steps']     = sort_steps[:8]

    packets_with_priority = [{**p, 'priority': p['size'] + random.randint(1,5)} for p in packets]
    selected, knap_value  = knapsack(packets_with_priority, bandwidth)
    result['knapsack_selected'] = [p['id'] for p in selected]
    result['knapsack_value']    = knap_value
    result['bandwidth_used']    = sum(p['size'] for p in selected)

    transmitted, lost_ids       = simulate_transmission(sorted_packets, loss_rate)
    result['transmitted_count'] = len(transmitted)
    result['lost_ids']          = lost_ids
    result['loss_rate_pct']     = round(len(lost_ids)/len(packets)*100, 1) if packets else 0

    retransmitted               = retransmit(packets, lost_ids)
    final_packets               = transmitted + retransmitted
    result['retransmitted_count']= len(retransmitted)

    try:
        recovered = reassemble(final_packets)
        result['recovered_message'] = recovered
        result['success']           = recovered == message
    except:
        result['recovered_message'] = '(Error)'
        result['success']           = False

    result['unauthorized_nodes'] = []
    result['security_alert']     = False
    return JsonResponse(result)

# ─────────────────────────────────────────────────
@csrf_exempt
def get_network(request):
    nodes, graph, edges, trusted = get_default_network()
    return JsonResponse({
        'nodes': nodes, 'graph': graph,
        'edges': [{'from': e[0], 'to': e[1], 'weight': e[2]} for e in edges],
        'trusted': trusted
    })
