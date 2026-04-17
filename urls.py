from django.urls import path
from . import views

urlpatterns = [
    path('',                    views.dashboard,        name='dashboard'),
    path('api/simulate/',       views.simulate_full,    name='simulate'),
    path('api/network/',        views.get_network,      name='network'),
    # New algorithm endpoints
    path('api/bfs/',            views.api_bfs,          name='bfs'),
    path('api/dfs/',            views.api_dfs,          name='dfs'),
    path('api/best-first/',     views.api_best_first,   name='best_first'),
    path('api/astar/',          views.api_astar,        name='astar'),
    path('api/hill-climbing/',  views.api_hill_climbing,name='hill_climbing'),
    path('api/minimax/',        views.api_minimax,      name='minimax'),
    path('api/compare/',        views.api_compare,      name='compare'),
]
