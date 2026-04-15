import numpy as np
import networkx as nx
import matplotlib.pyplot as plt


p = 50
wmin, wmax = 2.0, 5.0
m_ba = 1
p_er = 0.1
neighbors_ws = 5
k_ws = 2 * neighbors_ws
p_rewire = 0.1
radius_rgg = 0.2
seed = 42
save_path = "fig_graph_structures.png"


rng = np.random.default_rng(seed)

graph_specs = [
    ("Barabasi-Albert graph", nx.barabasi_albert_graph(n=p, m=m_ba, seed=seed)),
    ("Erdos-Renyi graph", nx.erdos_renyi_graph(n=p, p=p_er, seed=seed)),
    ("Watts-Strogatz graph", nx.watts_strogatz_graph(n=p, k=k_ws, p=p_rewire, seed=seed)),
    ("Random geometric graph", nx.random_geometric_graph(n=p, radius=radius_rgg, seed=seed)),
]


A_list = []
L_list = []
pos_list = []

for title, G in graph_specs:
    weights = rng.uniform(wmin, wmax, size=G.number_of_edges())
    for (u, v), w in zip(G.edges(), weights):
        G[u][v]["weight"] = float(w)

    A = nx.to_numpy_array(G, weight="weight", dtype=float)
    D = np.diag(A.sum(axis=1))
    L = D - A

    A_list.append(A)
    L_list.append(L)

    if title == "Random geometric graph":
        pos = nx.get_node_attributes(G, "pos")
    else:
        pos = nx.spring_layout(G, seed=seed, weight="weight")
    pos_list.append((G, pos))


adj_vmax = max(A.max() for A in A_list)
lap_vmin = min(L.min() for L in L_list)
lap_vmax = max(L.max() for L in L_list)

fig, axes = plt.subplots(3, 4, figsize=(12, 9), dpi=160)

for j, ((title, _), (G, pos), A, L) in enumerate(zip(graph_specs, pos_list, A_list, L_list)):
    ax = axes[0, j]
    nx.draw_networkx_edges(G, pos, ax=ax, width=0.8, edge_color="black", alpha=0.7)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=28, node_color="#1f77b4", linewidths=0)
    ax.set_title(title, fontsize=11)
    ax.set_axis_off()

    ax = axes[1, j]
    ax.imshow(A, cmap="viridis", vmin=0.0, vmax=adj_vmax, interpolation="nearest")
    ax.set_title("adjacency", fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])

    ax = axes[2, j]
    ax.imshow(L, cmap="viridis", vmin=lap_vmin, vmax=lap_vmax, interpolation="nearest")
    ax.set_title("laplacian", fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])

plt.tight_layout()
plt.savefig(save_path, dpi=300, bbox_inches="tight")
plt.show()
