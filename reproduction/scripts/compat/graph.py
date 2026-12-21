"""Adapt the original experiment drivers to the package's tree API."""
from cascader.allocation import sle_alloc
from cascader.distances import compute_gradient_distance
from cascader.rooting import medoid_root
from cascader.trees import RootedTree, build_mstc, mst_edges as mst_from_distance_matrix
from cascader.trees import root_tree as orient


def select_seed_node(X, y):
    return medoid_root(list(X), X)


def root_tree(edges, root):
    tree = orient(edges, root)
    return tree.root, tree.edges, tree.parent


def alloc_subtree_log_edge(nodes, root, parents, D, index, B):
    edges = [(p, v) for v, p in parents.items() if v != root]
    tree = RootedTree(root, edges, {**parents, root: None}, nodes)
    return sle_alloc(tree, D, index, B)


def build_mstc_tree_with_distance(*, V, y, X, distance_type, seed, lambda_reach, tau):
    if distance_type != "gradient":
        raise ValueError("Only gradient distances are supported by this adapter")
    tree = build_mstc(V, compute_gradient_distance(V, X, y), seed, lambda_reach, tau)
    return tree.root, tree.parent, tree.edges, {}
