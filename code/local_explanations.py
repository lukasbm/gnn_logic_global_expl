import copy
import os
from collections import defaultdict

import networkx as nx
import numpy as np
from networkx.algorithms import isomorphism
from networkx.generators import classic

import utils

base = "../local_explanations/"

# define patterns
house = nx.Graph()
house.add_edge(0, 1)
house.add_edge(0, 2)
house.add_edge(2, 1)
house.add_edge(2, 3)
house.add_edge(1, 4)
house.add_edge(4, 3)

grid = nx.grid_2d_graph(3, 3)

wheel = classic.wheel_graph(6)

# Mutagenicity patterns for molecular structures
pattern_no2 = nx.Graph()
pattern_no2.add_nodes_from(
    [(0, {"atom_type": 1}), (1, {"atom_type": 4}), (2, {"atom_type": 1})]
)
pattern_no2.add_edges_from([(0, 1), (1, 2)])

pattern_nh2 = nx.Graph()
pattern_nh2.add_nodes_from(
    [(0, {"atom_type": 3}), (1, {"atom_type": 4}), (2, {"atom_type": 3})]
)
pattern_nh2.add_edges_from([(0, 1), (1, 2)])

# Class name mappings for different datasets
bamultishapes_classes_names = [
    "house", "grid", "wheel", "ba",
    "house+grid", "house+wheel", "wheel+grid", "all"
]
mutag_classes_names = ["NO2", "Others"]
priori_etn_classes_names = ["M", "N", "NA", "PAT", "NP", "MN", "MP", "OTHERS"]
posteriori_etn_classes_names = ["N", "M", "NA", "NP", "NM", "MA", "NMA", "O"]


# determine cutting point using elbow method
def elbow_method(weights, index_stopped=None, min_num_include=7, backup=None):
    # weights usually a 2D array
    # index_stopped is a list to store the cutting point
    # min_num_include: minimum number of edges to include in the explanation
    # backup: backup threshold if no cutting point is found
    sorted_weights = sorted(weights, reverse=True)
    sorted_weights = (
            np.convolve(sorted_weights, np.ones(min_num_include), "valid") / min_num_include
    )

    stop = np.mean(sorted_weights) if backup is None else backup  # backup threshold
    for i in range(len(sorted_weights) - 2):
        if i < min_num_include:
            continue
        if sorted_weights[i - 1] - sorted_weights[i] > 0.0:
            if sorted_weights[i - 1] - sorted_weights[i] >= 40 * (
                    sorted_weights[0] - sorted_weights[i - 2]
            ) / 100 + (sorted_weights[0] - sorted_weights[i - 2]):
                stop = sorted_weights[i]
                if index_stopped is not None:
                    index_stopped.append(stop)
                break
    return stop


def assign_class(pattern_matched):
    if len(pattern_matched) == 0:  # ba
        return 3
    elif len(pattern_matched) == 1:  # single motif
        return pattern_matched[0]
    else:
        assert len(pattern_matched) <= 3
        if 0 in pattern_matched and 1 in pattern_matched and 2 in pattern_matched:
            return 7
        elif 0 in pattern_matched and 1 in pattern_matched:
            return 4
        elif 0 in pattern_matched and 2 in pattern_matched:
            return 5
        elif 1 in pattern_matched and 2 in pattern_matched:
            return 6
        else:
            return None


def label_explanation(G, house, grid, wheel, return_raw=False):
    """
    Given a graph G, check which patterns it contains (subgraph isomorphism) among house, grid, and wheel.
    """
    pattern_matched = []
    for i, pattern in enumerate([house, grid, wheel]):
        GM = isomorphism.GraphMatcher(G, pattern)
        if GM.subgraph_is_isomorphic():
            pattern_matched.append(i)
    if return_raw:
        return pattern_matched
    else:
        return assign_class(pattern_matched)


def label_explanations(adjs, num_graphs):
    """Label a list of adjacency matrices with their matched patterns."""
    classes = []
    classes_names = [
        "house", "grid", "wheel", "ba",
        "house+grid", "house+wheel", "wheel+grid", "all"
    ]
    for k in range(num_graphs):
        G = nx.from_numpy_array(adjs[k])
        c = label_explanation(G, house, grid, wheel)
        classes.append(c)
    classes = np.array(classes)
    return classes, classes_names


def evaluate_cutting(ori_adjs, adjs):
    """Evaluate how well the cutting preserves patterns."""
    # Count original patterns
    num_shapes = sum(
        1
        for adj in ori_adjs
        for pattern in [house, grid, wheel]
        if len(list(isomorphism.GraphMatcher(nx.from_numpy_array(adj), pattern).subgraph_isomorphisms_iter())) > 0
    )

    # Count preserved patterns
    num_preserved = 0
    num_multipleshapes = 0
    for adj in adjs:
        G = nx.from_numpy_array(adj)
        for cc in nx.connected_components(G):
            if len(cc) > 2:
                G1 = G.subgraph(cc)
                pattern_found = False
                for pattern in [house, grid, wheel]:
                    GM = isomorphism.GraphMatcher(G1, pattern)
                    if len(list(GM.subgraph_isomorphisms_iter())) > 0:
                        if pattern_found:
                            num_multipleshapes += 1
                        num_preserved += 1
                        pattern_found = True

    ratio = round(num_preserved / num_shapes, 3) if num_shapes > 0 else 0.0
    print(f"Num shapes: {num_shapes}, Num Preserved: {num_preserved}, "
          f"Ratio: {ratio}, Num Multipleshapes: {num_multipleshapes}")
    return ratio


##
# read local explanations and cut them based on a certain policy
##
def _process_file(file_path, class_label, house, grid, wheel, remove_mix, min_num_include, manual_cut, index_stopped):
    """Process a single explanation file and return extracted components."""
    adj = np.load(file_path, allow_pickle=True)
    g = nx.from_numpy_array(adj)

    # Determine threshold to cut the adjacency matrix
    cut = elbow_method(np.triu(adj).flatten(), index_stopped, min_num_include) if manual_cut is None else manual_cut

    # Apply threshold mask
    masked = copy.deepcopy(adj)
    masked[masked <= cut] = 0
    masked[masked > cut] = 1
    G = nx.from_numpy_array(masked)

    # Extract graph-level patterns
    graph_labels = label_explanation(g, house, grid, wheel, return_raw=True)
    gnn_pred = int(os.path.basename(file_path).split("_")[0])

    # Process connected components
    components = []
    for cc in nx.connected_components(G):
        if len(cc) > 2:
            G1 = G.subgraph(cc)
            # Skip if it's a line graph
            if nx.diameter(G1) == len(G1.edges()):
                continue

            cc_lbl = label_explanation(G1, house, grid, wheel, return_raw=True)

            # Skip mixed patterns if requested
            if remove_mix and assign_class(cc_lbl) >= 4:
                return None  # Signal to skip this file

            components.append({
                'adj': nx.to_numpy_array(G1),
                'edge_weights': nx.get_edge_attributes(G1, "weight"),
                'label': assign_class(cc_lbl),
                'cc_label': cc_lbl
            })

    if not components:
        return None

    return {
        'components': components,
        'ori_adj': adj,
        'ori_edge_weights': nx.get_edge_attributes(g, "weight"),
        'ori_class': gnn_pred,
        'graph_labels': graph_labels,
        'assigned_class': assign_class(graph_labels)
    }


def read_bamultishapes(
        explainer="PGExplainer",
        dataset="BAMultiShapes",
        model="GCN",
        split="TRAIN",
        evaluate_method=False,
        remove_mix=False,
        min_num_include=5,
        manual_cut=None,
):
    """Read and process BAMultiShapes explanations."""
    base_path = base + f"{explainer}/{dataset}/{model}/"
    path = base_path + split + "/"

    # Initialize collections
    adjs, edge_weights, belonging, le_classes = [], [], [], []
    ori_adjs, ori_edge_weights, ori_classes = [], [], []
    index_stopped = []
    summary_predictions = {"correct": [], "wrong": []}

    stats = {
        'num_multi_shapes_removed': 0,
        'num_class_relationship_broken': 0
    }

    graph_id = 0

    # Process files by class
    for class_label in ["1", "0"]:
        class_path = os.path.join(path, class_label)

        for filename in os.listdir(class_path):
            file_path = os.path.join(class_path, filename)

            # Process single file
            result = _process_file(
                file_path, class_label, house, grid, wheel,
                remove_mix, min_num_include, manual_cut, index_stopped
            )

            if result is None:
                stats['num_multi_shapes_removed'] += 1
                continue

            # Extract components
            cc_labels = []
            for comp in result['components']:
                adjs.append(comp['adj'])
                edge_weights.append(comp['edge_weights'])
                belonging.append(graph_id)
                le_classes.append(comp['label'])
                cc_labels.extend(comp['cc_label'])

            # Store original data
            ori_adjs.append(result['ori_adj'])
            ori_edge_weights.append(result['ori_edge_weights'])
            ori_classes.append(result['ori_class'])
            summary_predictions["correct"].append(result['assigned_class'])

            # Check if patterns were preserved
            if result['graph_labels'] and any(lbl not in cc_labels for lbl in result['graph_labels']):
                stats['num_class_relationship_broken'] += 1

            graph_id += 1

    belonging = utils.normalize_belonging(belonging)

    if evaluate_method:
        evaluate_cutting(ori_adjs, adjs)
        print(f"num_class_relationship_broken: {stats['num_class_relationship_broken']}, "
              f"num_multi_shapes_removed: {stats['num_multi_shapes_removed']}")

    return adjs, edge_weights, ori_classes, belonging, summary_predictions, le_classes


##
# read local explanations and cut them based on a certain policy
##
def _process_mutagenicity_file(file_path, features_path, class_label, manual_cut, index_stopped):
    """Process a single mutagenicity explanation file."""
    graph_id = int(os.path.basename(file_path).split("_")[1].split(".")[0])
    gnn_pred = int(os.path.basename(file_path).split("_")[0])

    adj = np.load(file_path, allow_pickle=True)
    features = np.load(features_path, allow_pickle=True)

    # Determine threshold
    cut = elbow_method(np.triu(adj).flatten(), index_stopped, min_num_include=2) if manual_cut is None else manual_cut

    # Apply mask
    masked = copy.deepcopy(adj)
    masked[masked < cut] = 0
    masked[masked >= cut] = 1
    G = nx.from_numpy_array(masked)

    connected_components = list(nx.connected_components(G))

    # Skip if only isolated nodes
    if len(connected_components) == adj.shape[0]:
        return None

    # Process connected components
    components = []
    for cc in connected_components:
        if len(cc) < 2:  # Skip single nodes
            continue

        G1 = G.subgraph(cc)

        # Skip if too large
        if len(G1.nodes()) >= len(G.nodes()) - 3:
            continue

        nodes_to_keep = list(G1.nodes())
        to_keep = features[nodes_to_keep]

        # Add atom type attribute
        for n in nodes_to_keep:
            G1.nodes[n]["atom_type"] = features[n].argmax(-1)

        # Match patterns
        pattern_class = 2  # Default: others
        for i, pattern in enumerate([pattern_nh2, pattern_no2]):
            GM = isomorphism.GraphMatcher(
                G1, pattern,
                node_match=isomorphism.categorical_node_match(["atom_type"], [0])
            )
            if GM.subgraph_is_isomorphic():
                pattern_class = i
                break

        # Skip class 0 (only 1 example)
        if pattern_class == 0:
            continue

        components.append({
            'adj': nx.to_numpy_array(G1),
            'edge_weights': nx.get_edge_attributes(G1, "weight"),
            'embeddings': to_keep,
            'nodes_kept': nodes_to_keep,
            'class': pattern_class - 1  # Adjust class
        })

    if not components:
        return None

    return {
        'components': components,
        'ori_adj': adj,
        'ori_features': features,
        'ori_edge_weights': nx.get_edge_attributes(nx.from_numpy_array(adj), "weight"),
        'ori_class': gnn_pred,
        'graph_id': graph_id,
        'class_label': int(class_label)
    }


def read_mutagenicity(
        explainer="PGExplainer",
        model="GCN_TF",
        split="TRAIN",
        evaluate_method=True,
        min_num_include=None,
        manual_cut=None,
):
    """Read and process Mutagenicity explanations."""
    base_path = base + f"{explainer}/Mutagenicity/{model}/"
    path = base_path + split + "/"

    # Initialize collections
    adjs, edge_weights, belonging, le_classes = [], [], [], []
    ori_adjs, ori_edge_weights, ori_classes = [], [], []
    precomputed_embeddings, nodes_kept = [], []
    ori_idxs = []
    index_stopped = []
    summary_predictions = defaultdict(list)

    graph_id = 0

    # Process files by class
    for class_label in ["0", "1"]:
        class_path = os.path.join(path, class_label)
        features_path = os.path.join(path, "features")

        for filename in os.listdir(class_path):
            file_path = os.path.join(class_path, filename)
            feature_file_path = os.path.join(features_path, filename)

            result = _process_mutagenicity_file(
                file_path, feature_file_path, class_label, manual_cut, index_stopped
            )

            if result is None:
                continue

            summary_predictions["correct"].append(result['class_label'])

            # Extract components
            for comp in result['components']:
                adjs.append(comp['adj'])
                edge_weights.append(comp['edge_weights'])
                belonging.append(graph_id)
                le_classes.append(comp['class'])
                precomputed_embeddings.append(comp['embeddings'])
                nodes_kept.append(comp['nodes_kept'])
                ori_idxs.append(result['graph_id'])

            # Store original data
            ori_adjs.append(result['ori_adj'])
            ori_edge_weights.append(result['ori_edge_weights'])
            ori_classes.append(result['ori_class'])

            graph_id += 1

    belonging = utils.normalize_belonging(belonging)

    return (
        adjs, edge_weights, ori_adjs, ori_classes, belonging,
        summary_predictions, le_classes, precomputed_embeddings
    )


def _classify_hin_subgraph(node_attrs, priori_annotation, all_names):
    """Classify a HIN subgraph based on node attributes."""
    # Extract non-ego attributes
    no_ego_attrs = {v.item() for v in node_attrs.values() if v.item() != 4}

    if priori_annotation:
        # Map attribute sets to class labels
        class_map = {
            frozenset([0]): 0,      # MED
            frozenset([3]): 1,      # NUR
            frozenset([2, 3]): 2,   # NA
            frozenset([1]): 3,      # PAT
            frozenset([1, 3]): 4,   # NUR + PAT
            frozenset([0, 3]): 5,   # MED + NUR
            frozenset([0, 1]): 6,   # MED + PAT
        }
        return class_map.get(frozenset(no_ego_attrs), 7)  # Default: OTHERS
    else:
        # Dynamic naming
        names = "".join(sorted(convert_labels_to_names(no_ego_attrs)))
        if names not in all_names:
            all_names[names] = len(all_names)
        return all_names[names]


def _process_hin_file(file_path, features_path, class_label, manual_cut, index_stopped,
                     min_num_include, priori_annotation, all_names):
    """Process a single HIN explanation file."""
    graph_id = int(os.path.basename(file_path).split("_")[1].split(".")[0])
    gnn_pred = int(os.path.basename(file_path).split("_")[0])

    adj = np.load(file_path, allow_pickle=True)
    features = np.load(features_path, allow_pickle=True)

    # Determine threshold
    cut = elbow_method(
        np.triu(adj).flatten(), index_stopped, min_num_include=min_num_include
    ) if manual_cut is None else manual_cut

    # Apply mask
    masked = copy.deepcopy(adj)
    masked[masked < cut] = 0
    masked[masked >= cut] = 1
    G = nx.from_numpy_matrix(masked)

    # Find ego node
    ego_node = int(np.argmax(features[:, 4] == 1))
    assert sum(features[:, 4] == 1) == 1

    # Process connected components containing ego
    components = []
    for cc in nx.connected_components(G):
        if len(cc) < 2 or ego_node not in cc:
            continue

        G1 = G.subgraph(cc)
        nodes_to_keep = list(G1.nodes())
        to_keep = features[nodes_to_keep]

        # Add node attributes
        for n in nodes_to_keep:
            G1.nodes[n]["x"] = features[n].argmax(-1)

        # Classify subgraph
        node_attrs = nx.get_node_attributes(G1, "x")
        class_label = _classify_hin_subgraph(node_attrs, priori_annotation, all_names)

        components.append({
            'adj': nx.to_numpy_matrix(G1),
            'edge_weights': nx.get_edge_attributes(G1, "weight"),
            'embeddings': to_keep,
            'nodes_kept': nodes_to_keep,
            'class': class_label
        })

    if not components:
        return None

    return {
        'components': components,
        'ori_adj': adj,
        'ori_features': features,
        'ori_edge_weights': nx.get_edge_attributes(nx.from_numpy_array(adj), "weight"),
        'ori_class': gnn_pred,
        'graph_id': graph_id,
        'class_label': int(class_label)
    }


def read_hin(
        explainer="PGExplainer",
        model="GCN",
        split="TRAIN",
        min_num_include=2,
        manual_cut=None,
        priori_annotation=True,
):
    """Read and process HIN explanations."""
    base_path = base + f"{explainer}/HIN/{model}/"
    path = base_path + split + "/"

    # Initialize collections
    adjs, edge_weights, belonging, le_classes = [], [], [], []
    ori_adjs, ori_edge_weights, ori_classes = [], [], []
    precomputed_embeddings, nodes_kept = [], []
    ori_idxs = []
    index_stopped = []
    summary_predictions = defaultdict(list)
    all_names = {}

    graph_id = 0

    # Process files by class
    for class_label in ["0", "1"]:
        class_path = os.path.join(path, class_label)
        features_path = os.path.join(path, "features")

        for filename in os.listdir(class_path):
            file_path = os.path.join(class_path, filename)
            feature_file_path = os.path.join(features_path, filename)

            result = _process_hin_file(
                file_path, feature_file_path, class_label, manual_cut,
                index_stopped, min_num_include, priori_annotation, all_names
            )

            if result is None:
                continue

            summary_predictions["correct"].append(result['class_label'])

            # Extract components
            for comp in result['components']:
                adjs.append(comp['adj'])
                edge_weights.append(comp['edge_weights'])
                belonging.append(graph_id)
                le_classes.append(comp['class'])
                precomputed_embeddings.append(comp['embeddings'])
                nodes_kept.append(comp['nodes_kept'])
                ori_idxs.append(result['graph_id'])

            # Store original data
            ori_adjs.append(result['ori_adj'])
            ori_edge_weights.append(result['ori_edge_weights'])
            ori_classes.append(result['ori_class'])

            graph_id += 1

    belonging = utils.normalize_belonging(belonging)

    return (
        adjs, edge_weights, ori_adjs, ori_classes, belonging,
        summary_predictions, le_classes, precomputed_embeddings
    )


def convert_labels_to_names(attrs):
    """Convert attribute indices to label names."""
    label_map = {0: "M", 1: "P", 2: "A", 3: "N", 4: "EGO"}
    return [label_map[x] for x in attrs]
