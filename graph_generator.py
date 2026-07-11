import random
import networkx as nx


def generate_random_bag(num_nodes: int, max_parents: int = 3, seed: int = 42):
    """
    Generate a random Directed Acyclic Graph (DAG)
    representing a Bayesian Attack Graph.
    """
    random.seed(seed)

    graph = nx.DiGraph()
    graph.add_nodes_from(range(num_nodes))

    for node in range(1, num_nodes):
        possible_parents = list(range(node))
        parent_count = random.randint(1, min(max_parents, len(possible_parents)))
        parents = random.sample(possible_parents, parent_count)

        for parent in parents:
            exploit_probability = round(random.uniform(0.1, 0.95), 3)
            graph.add_edge(parent, node, probability=exploit_probability)

    return graph


def print_graph_summary(graph):
    print("Nodes:", graph.number_of_nodes())
    print("Edges:", graph.number_of_edges())
    print("Is DAG:", nx.is_directed_acyclic_graph(graph))