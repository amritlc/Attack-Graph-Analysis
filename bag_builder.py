import random
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD


def build_bag(graph):
    """
    Build a Bayesian Attack Graph (BAG) from a NetworkX DAG.
    """

    model = DiscreteBayesianNetwork()

    # Add edges from NetworkX graph
    model.add_edges_from(graph.edges())

    cpds = []

    for node in graph.nodes():

        parents = list(graph.predecessors(node))

        # Root node (attacker already has access)
        if len(parents) == 0:

            cpd = TabularCPD(
                variable=node,
                variable_card=2,
                values=[[0.0],
                        [1.0]]
            )

        else:

            probabilities = []

            combinations = 2 ** len(parents)

            for state in range(combinations):

                attack_success = 0

                for i, parent in enumerate(parents):

                    if (state >> i) & 1:

                        attack_success = max(
                            attack_success,
                            graph[parent][node]["probability"]
                        )

                probabilities.append(attack_success)

            cpd = TabularCPD(
                variable=node,
                variable_card=2,
                values=[
                    [1 - p for p in probabilities],
                    probabilities
                ],
                evidence=parents,
                evidence_card=[2] * len(parents)
            )

        cpds.append(cpd)

    model.add_cpds(*cpds)

    return model