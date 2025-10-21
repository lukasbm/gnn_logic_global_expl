import random

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import InMemoryDataset, Data
from torch_geometric.loader import DataLoader
from torch_geometric.utils import from_networkx, to_networkx


class LocalExplanationsDataset(InMemoryDataset):
    """
    PyG Dataset object containing all disconnected local explanations.

    This dataset transforms adjacency matrices into PyG Data objects with
    computed node features based on graph structure or pre-computed embeddings.
    """

    def __init__(
            self,
            root,  # root directory where the dataset should be saved
            adjs,  # list of adjacency matrices of the local explanations
            feature_type,
            belonging,
            y=None,
            task_y=None,
            precomputed_embeddings=None,
            transform=None,  # transform function that takes in a Data object and returns a transformed version
            pre_transform=None,  # pre-transform function that takes in a Data object and returns a transformed version
            pre_filter=None,  # pre-filter function that takes in a Data object and returns a boolean value
    ):
        super().__init__(root, transform, pre_transform, pre_filter)

        # Convert each adjacency matrix to a PyG Data object with computed features
        data_list = [
            self._create_data_object(i, adj, feature_type, belonging, y, task_y, precomputed_embeddings)
            for i, adj in enumerate(adjs)
        ]

        # Apply optional filters and transforms
        if self.pre_filter is not None:
            data_list = [data for data in data_list if self.pre_filter(data)]
        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]

        # Collate into a single batch for efficient processing
        self.data, self.slices = self.collate(data_list)

    def _create_data_object(self, i, adj, feature_type, belonging, y, task_y, precomputed_embeddings):
        """Create a single PyG Data object from adjacency matrix."""
        # Generate node features based on selected feature type
        features = self._generate_features(adj, feature_type, precomputed_embeddings, i)

        # Convert adjacency matrix to graph and extract edge information
        G = nx.from_numpy_array(adj)
        t = from_networkx(G)

        return Data(
            x=features,
            edge_index=t.edge_index,
            edge_attr=torch.tensor(t.weight).reshape(-1, 1),
            num_nodes=adj.shape[0],
            y=torch.tensor(int(y[i]), dtype=torch.long) if y is not None else None,  # Local explanation type
            task_y=torch.tensor(int(task_y[belonging[i]]), dtype=torch.long) if y is not None else None,  # Original graph class
            le_id=torch.tensor(i, dtype=torch.long),
            graph_id=belonging[i],
        )

    def _generate_features(self, adj, feature_type, precomputed_embeddings, idx):
        """Generate node features based on the specified feature type."""
        if feature_type == "same":
            # Use constant features for all nodes
            return torch.full((adj.shape[0], 5), 0.1)

        elif feature_type == "weights_sum":
            # Sum of edge weights per node
            return self._compute_weight_sum_features(adj)

        elif feature_type == "features":
            # Structural graph features (degree, centrality, etc.)
            return self._compute_graph_features(adj)

        elif feature_type == "embeddings":
            # Use pre-computed embeddings
            return torch.tensor(precomputed_embeddings[idx])

        raise ValueError(f"Unknown feature_type: {feature_type}")

    def _compute_weight_sum_features(self, adj):
        """Sum edge weights for each node."""
        G = nx.from_numpy_array(adj)
        weights = nx.get_edge_attributes(G, "weight")

        features = torch.zeros(len(G.nodes()))
        for n in G.nodes():
            # Sum weights of all incident edges
            features[n] = sum(
                weights.get((n, p), weights.get((p, n), 0))
                for p in G.neighbors(n)
            )
        return features.reshape(-1, 1)

    def _compute_graph_features(self, adj):
        """Compute structural graph features for each node."""
        G = nx.from_numpy_array(adj)
        num_nodes = len(G.nodes())
        features = torch.zeros((num_nodes, 5))

        # Compute graph-level metrics once (expensive operations)
        density = nx.density(G)
        clustering = nx.clustering(G)
        betweenness = nx.betweenness_centrality(G)
        closeness = nx.closeness_centrality(G)

        # Average metrics across all nodes
        avg_clustering = np.mean(list(clustering.values()))
        avg_betweenness = np.mean(list(betweenness.values()))
        avg_closeness = np.mean(list(closeness.values()))

        # Create feature vector: [degree, density, avg_clustering, avg_betweenness, avg_closeness]
        for n in G.nodes():
            features[n, 0] = G.degree[n]
            features[n, 1] = density
            features[n, 2] = avg_clustering
            features[n, 3] = avg_betweenness
            features[n, 4] = avg_closeness

        return features


class GroupBatchSampler:
    """
    Custom sampler that groups all local explanations belonging to the same input graph.

    This ensures that disconnected components from the same original graph
    are processed together in a single batch.
    """

    def __init__(self, num_input_graphs, drop_last, belonging):
        self.batch_size = num_input_graphs
        self.drop_last = drop_last
        self.belonging = belonging
        self.num_input_graphs = num_input_graphs

        torch.manual_seed(42)
        random.seed(42)

    def __iter__(self):
        batch = []
        num_graphs_added = 0
        graph_idxs = random.sample(
            np.unique(self.belonging).tolist(), len(np.unique(self.belonging))
        )
        for graph_id in graph_idxs:
            le_idxs = np.where(self.belonging == graph_id)[0]
            batch.extend(le_idxs.tolist())
            if num_graphs_added >= self.batch_size:
                yield batch
                batch = []
                num_graphs_added = 0
            num_graphs_added += 1

        if len(batch) > 1 and not self.drop_last:
            yield batch

    def __len__(self):
        length = len(self.belonging) // self.batch_size
        if self.drop_last:
            return length
        else:
            return length + 1


class EarlyStopping:
    def __init__(self, min_delta=0, patience=0):
        self.min_delta = min_delta
        self.patience = patience
        self.wait = 0
        self.stopped_epoch = 0
        self.best = np.inf
        self.best_epoch = 0
        self.stop_training = False

    def on_epoch_end(self, epoch, current_value):
        if np.less((current_value + self.min_delta), self.best):
            self.best = current_value
            self.best_epoch = epoch
            self.wait = 0
        else:
            self.wait += 1
            if self.wait > self.patience:
                self.stopped_epoch = epoch
                self.stop_training = True
        return self.stop_training


def build_dataloader(dataset, belonging, num_input_graphs):
    batch_sampler = GroupBatchSampler(
        num_input_graphs=num_input_graphs,
        drop_last=False,
        belonging=np.array(belonging),
    )
    return DataLoader(dataset, batch_sampler=batch_sampler)


def pairwise_dist(embeddings, squared=False):
    """
    Compute pairwise Euclidean distances between embeddings efficiently.

    Uses the identity: ||a - b||^2 = ||a||^2 + ||b||^2 - 2<a,b>
    to avoid explicit pairwise subtraction.
    """
    dot_prod = embeddings.mm(embeddings.T)
    square_norm = dot_prod.diag()
    dist = (
            square_norm.unsqueeze(0) - 2 * dot_prod + square_norm.unsqueeze(1)
    )  # Pairwise distances
    dist = dist.clamp(
        min=0
    )  # Some values might be negative due to numerical instability. Set distences to >=0
    if not squared:
        mask = (dist == 0).float()  # 1 in the positions where dist==0, otherwise 0
        dist = (
                dist + 1e-16 * mask
        )  # Because the gradient of sqrt is infinite when dist==0, add a small epsilon where dist==0
        dist = torch.sqrt(dist)
        dist = dist * (
                1 - mask
        )  # Correct the epsilon added: set the distances on the mask to be 0
    return dist


def inverse(x):
    x = 1 / (x + 0.0000001)
    return x / x.sum(-1).unsqueeze(1)


def prototype_assignement(assign_func, le_embeddings, prototype_vectors, temp):
    """
    Convert sample-prototype distances into probability distributions.

    Different assignment functions control how samples are assigned to prototypes:
    - softmax*10: Normalized similarity with fixed temperature
    - 1/x: Inverse distance
    - sim: ProtoPNet-style log similarity
    - gumbel: Differentiable sampling
    - discrete: Hard assignment with straight-through estimator
    """
    if assign_func == "softmax*10":
        le_assignments = F.softmax(
            -torch.nn.functional.normalize(
                torch.cdist(le_embeddings, prototype_vectors, p=2)
            )
            * 10,
            dim=-1,
        )
    elif assign_func == "1/x":
        le_assignments = inverse(
            torch.cdist(le_embeddings, prototype_vectors, p=2)
        )  # 1/x
    elif assign_func == "sim":  # from ProtoPNet
        dist = torch.cdist(le_embeddings, prototype_vectors, p=2) ** 2
        sim = torch.log((dist + 1) / (dist + 1e-6))
        le_assignments = F.softmax(sim / temp, dim=-1)
    elif assign_func == "gumbel":
        dist = torch.cdist(le_embeddings, prototype_vectors, p=2) ** 2
        sim = torch.log((dist + 1) / (dist + 1e-6))
        le_assignments = F.gumbel_softmax(sim, tau=temp, hard=True)
    elif assign_func == "discrete":
        dist = torch.cdist(le_embeddings, prototype_vectors, p=2) ** 2
        sim = torch.log((dist + 1) / (dist + 1e-6))
        y_soft = F.softmax(sim / temp, dim=-1)

        # reparametrization trick from Gumbel Softmax
        index = y_soft.max(-1, keepdim=True)[1]
        y_hard = torch.zeros_like(y_soft).scatter_(-1, index, 1.0)
        le_assignments = y_hard - y_soft.detach() + y_soft
    return le_assignments


def entropy_loss(logits, return_raw=False):
    logp = torch.log(logits + 0.0000000001)
    entropy = torch.sum(-logits * logp, dim=1)
    if not return_raw:
        entropy = torch.mean(entropy)
    return entropy


def focal_loss(logits, targets, gamma, alpha):
    p = torch.sigmoid(logits)
    ce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss
    loss = loss.mean()
    return loss


def bce_with_logits_loss(logits, targets, gamma, alpha):
    loss = F.binary_cross_entropy_with_logits(logits, targets)
    return loss


def ce_with_logits_loss(logits, targets, gamma, alpha):
    loss = F.cross_entropy(logits, targets)
    return loss


@torch.no_grad()
def get_cluster_accuracy(concept_predictions, classes):
    accs = []
    for cl in np.unique(concept_predictions):
        _, counts = np.unique(classes[concept_predictions == cl], return_counts=True)
        accs.append(np.max(counts) / np.sum(counts))
    return accs


def normalize_belonging(belonging):
    """
    Normalize belonging IDs to consecutive integers starting from 0.

    Example: [5, 5, 7, 7, 7, 12] -> [0, 0, 1, 1, 1, 2]
    """
    if not belonging:
        return []

    normalized = []
    current_id = 0
    prev_value = None

    for value in belonging:
        if value != prev_value:
            current_id += 1
            prev_value = value
        normalized.append(current_id - 1)

    return normalized


def rewrite_formula_to_close(formula):
    """
    Convert open-world formula to closed-world assumption.

    Removes negated literals, assuming missing literals are false by default.
    Example: "(p0 & ~p1) | (p2 & ~p3)" -> "(p0) | (p2)"
    """
    clauses = []
    for clause in formula.split("|"):
        # Filter out negated literals and join with &
        positive_literals = [
            f.strip().replace(")", "")
            for f in clause.split("&")
            if "~" not in f
        ]
        if positive_literals:
            clauses.append(f"({' & '.join(positive_literals)})")

    # Sort by length and join
    clauses.sort(key=len)
    return " | ".join(clauses)


def assemble_raw_explanations(explanations_raw):
    """Wrap explanations in parentheses and join with OR."""
    return " | ".join(f"({expl})" for expl in explanations_raw)


##############################
###### EXPERIMENT SPECIFIC STUFF
##############################

def plot_molecule(data, adj=None, node_features=None, composite_plot=False):
    """
    Plot molecular graph with colored atoms.

    Each atom type (C, O, N, etc.) is represented by a different color.
    """
    # Create graph
    G = to_networkx(data) if adj is None else nx.from_numpy_array(adj)

    # Get node labels from features
    node_label = data.x.argmax(-1) if node_features is None else node_features.argmax(-1)
    max_label = node_label.max() + 1

    # Color mapping for common atoms in molecules
    colors = [
        "orange", "red", "lime", "green", "lightseagreen", "orchid",
        "darksalmon", "darkslategray", "gold", "bisque", "tan", "blue", "indigo", "navy"
    ]
    color_to_atom = {
        "orange": "C", "red": "O", "lime": "Cl", "green": "H",
        "lightseagreen": "N", "orchid": "F", "darksalmon": "Br", "darkslategray": "S",
        "gold": "P", "bisque": "I", "tan": "Na", "blue": "K", "indigo": "Li", "navy": "Ca"
    }

    # Group nodes by their label (atom type)
    label2nodes = [
        [i for i in G.nodes() if node_label[i] == label]
        for label in range(max_label)
    ]

    # Clean graph by removing self-loops and isolated nodes
    if adj is not None and node_features is not None:
        G.remove_edges_from(nx.selfloop_edges(G))
        G.remove_nodes_from(list(nx.isolates(G)))

    # Draw graph with color-coded atom types
    pos = nx.kamada_kawai_layout(G)
    for label, nodes in enumerate(label2nodes):
        if nodes:
            color = colors[label]
            nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_color=color, node_size=300)
            nx.draw_networkx_labels(G, pos, {k: color_to_atom[color] for k in nodes})

    nx.draw_networkx_edges(G, pos, width=2, edge_color="grey")
    plt.box(False)

    if not composite_plot:
        plt.axis("off")
        plt.show()


def convert_hin_labels(g):
    """Convert one-hot encoded node attributes to label strings."""
    label_map = {0: "D", 1: "P", 2: "A", 3: "N", 4: "Ego"}
    node_attrs = nx.get_node_attributes(g, "x")

    return {
        node: label_map[np.argmax(attrs)]
        for node, attrs in node_attrs.items()
    }


def plot_etn(data, ax=None):
    G = to_networkx(data, node_attrs=["x"], to_undirected=True)
    pos = nx.kamada_kawai_layout(G)
    nx.draw(G, pos, node_color="orange", node_size=400, ax=ax)
    nx.draw_networkx_labels(
        G,
        pos,
        {k: v for k, v in convert_hin_labels(G).items() if k in G.nodes()},
        font_size=18,
        font_color="black",
        ax=ax,
    )
