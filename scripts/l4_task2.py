import random
import networkx as nx
import matplotlib.pyplot as plt

# -----------------------------
# Create Road Network
# -----------------------------
G = nx.grid_2d_graph(6, 6)

# Add travel cost
for u, v in G.edges():
    G[u][v]["weight"] = random.randint(1, 5)

start = (0, 0)
goal = (5, 5)

# -----------------------------
# Draw Graph
# -----------------------------
def draw_graph(graph, path=None, blocked=None):
    pos = {(x, y): (y, -x) for x, y in graph.nodes()}

    edge_colors = []
    for u, v in graph.edges():
        if blocked and ((u, v) in blocked or (v, u) in blocked):
            edge_colors.append("red")
        else:
            edge_colors.append("black")

    nx.draw(graph, pos,
            with_labels=True,
            node_color="lightblue",
            edge_color=edge_colors,
            node_size=500)

    if path:
        edges = list(zip(path[:-1], path[1:]))
        nx.draw_networkx_edges(
            graph,
            pos,
            edgelist=edges,
            edge_color="green",
            width=3
        )

    plt.show()

# -----------------------------
# Monte Carlo Rollout
# -----------------------------
def monte_carlo_rollout(graph, current, goal, simulations=30):
    neighbors = list(graph.neighbors(current))

    if not neighbors:
        return None

    best_neighbor = None
    best_cost = float("inf")

    for neighbor in neighbors:

        total_cost = 0

        for _ in range(simulations):

            try:
                path = nx.shortest_path(
                    graph,
                    neighbor,
                    goal,
                    weight="weight"
                )

                cost = nx.path_weight(graph, path, "weight")

            except:
                cost = 1000

            total_cost += cost

        avg_cost = total_cost / simulations

        if avg_cost < best_cost:
            best_cost = avg_cost
            best_neighbor = neighbor

    return best_neighbor

# -----------------------------
# Simulation
# -----------------------------
current = start
final_path = [current]

blocked_edges = []

episode_step = 0

print("\nStarting Journey...\n")

while current != goal:

    episode_step += 1

    # --------------------------
    # Random traffic after journey starts
    # --------------------------
    if episode_step == 5:

        edge = random.choice(list(G.edges()))

        if G.has_edge(edge[0], edge[1]):

            G.remove_edge(edge[0], edge[1])
            blocked_edges.append(edge)

            print("\nTraffic Jam / Road Block Appeared!")
            print("Blocked Road:", edge)
            print("Agent Replanning...\n")

    next_node = monte_carlo_rollout(G, current, goal)

    if next_node is None:
        print("No available route.")
        break

    final_path.append(next_node)

    print(current, " -> ", next_node)

    current = next_node

print("\nReached Destination!")

print("\nFinal Route:")
print(final_path)

print("\nBlocked Roads:")
print(blocked_edges)

draw_graph(G, final_path, blocked_edges)