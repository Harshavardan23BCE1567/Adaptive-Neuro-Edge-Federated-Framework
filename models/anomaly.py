import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.data import Data
import networkx as nx

class BioSemanticSTGNN(nn.Module):
    """Bio-Semantic Spatio-Temporal Graph Neural Network for anomaly detection"""

    def __init__(self, n_features=128, n_hidden=64, n_classes=2):
        super(BioSemanticSTGNN, self).__init__()
        self.gat1 = GATConv(n_features, n_hidden, heads=4, concat=True)
        self.gat2 = GATConv(n_hidden * 4, n_hidden, heads=1, concat=False)
        self.temporal_conv = nn.Conv1d(n_hidden, n_hidden, kernel_size=3, padding=1)
        self.classifier = nn.Linear(n_hidden, n_classes)

    def forward(self, x, edge_index):
        # Spatial attention
        x = F.elu(self.gat1(x, edge_index))
        x = F.elu(self.gat2(x, edge_index))

        # Temporal convolution (assuming x has temporal dimension)
        if x.dim() == 3:  # (batch, nodes, time)
            x = x.permute(0, 2, 1)  # (batch, time, nodes)
            x = self.temporal_conv(x)
            x = x.permute(0, 2, 1)  # (batch, nodes, time)
            x = torch.mean(x, dim=2)  # Average over time

        # Classification
        x = self.classifier(x)
        return x

class AnomalyDetector:
    """Anomaly detection system using BS-ST-GNN"""

    def __init__(self, n_clients=10, feature_dim=128):
        self.n_clients = n_clients
        self.feature_dim = feature_dim
        self.model = BioSemanticSTGNN(n_features=feature_dim)

    def build_spatio_temporal_graph(self, client_updates, historical_data=None):
        """Build graph from client gradient updates"""
        n_nodes = len(client_updates)

        # Node features: gradient statistics or compressed representations
        node_features = []
        for update in client_updates:
            # Extract features from gradients (e.g., mean, std, norm)
            grad_features = []
            for grad in update.values():
                grad_features.extend([
                    grad.mean().item(),
                    grad.std().item(),
                    grad.norm().item(),
                    (grad != 0).float().mean().item()  # Sparsity
                ])
            # Pad or truncate to feature_dim
            features = torch.tensor(grad_features[:self.feature_dim])
            if len(features) < self.feature_dim:
                features = F.pad(features, (0, self.feature_dim - len(features)))
            node_features.append(features)

        node_features = torch.stack(node_features)

        # Edge construction: similarity-based
        edge_index = []
        edge_attr = []

        for i in range(n_nodes):
            for j in range(i+1, n_nodes):
                # Cosine similarity between node features
                sim = F.cosine_similarity(node_features[i], node_features[j], dim=0)
                if sim > 0.5:  # Threshold for connection
                    edge_index.extend([[i, j], [j, i]])
                    edge_attr.extend([sim, sim])

        if edge_index:
            edge_index = torch.tensor(edge_index).t()
            edge_attr = torch.tensor(edge_attr)
        else:
            # Fully connected if no edges
            edge_index = torch.combinations(torch.arange(n_nodes), r=2).t()
            edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
            edge_attr = torch.ones(edge_index.shape[1])

        return Data(x=node_features, edge_index=edge_index, edge_attr=edge_attr)

    def detect_anomalies(self, client_updates):
        """Detect anomalous updates using simple statistical method"""
        # For simulation, use statistical outlier detection
        norms = []
        for update in client_updates:
            total_norm = 0
            for grad in update.values():
                total_norm += grad.norm().item()
            norms.append(total_norm)

        norms = torch.tensor(norms)
        mean_norm = norms.mean()
        std_norm = norms.std()

        # Anomalies are 2 standard deviations above mean
        threshold = mean_norm + 2 * std_norm
        anomalies = norms > threshold

        return anomalies, norms

    def filter_updates(self, client_updates, anomalies):
        """Filter out anomalous updates"""
        filtered_updates = []
        for i, update in enumerate(client_updates):
            if not anomalies[i]:
                filtered_updates.append(update)
        return filtered_updates

if __name__ == "__main__":
    # Test anomaly detection
    detector = AnomalyDetector(n_clients=5)

    # Dummy client updates
    client_updates = []
    for _ in range(5):
        update = {'conv1.weight': torch.randn(32, 64, 5),
                  'conv1.bias': torch.randn(32),
                  'fc.weight': torch.randn(2, 256)}
        client_updates.append(update)

    anomalies, scores = detector.detect_anomalies(client_updates)
    print(f"Anomaly detection completed. Anomalies: {anomalies}")
    print(f"Scores: {scores}")