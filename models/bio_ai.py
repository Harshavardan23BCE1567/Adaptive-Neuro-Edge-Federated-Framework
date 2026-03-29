import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

class BioAIModel(nn.Module):
    """CNN-LSTM model for EEG signal processing and classification"""

    def __init__(self, n_channels=64, n_classes=2, hidden_size=128):
        super(BioAIModel, self).__init__()
        self.n_channels = n_channels
        self.hidden_size = hidden_size

        # CNN layers for spatial feature extraction
        self.conv1 = nn.Conv1d(n_channels, 32, kernel_size=5, stride=1, padding=2)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2)
        self.pool = nn.MaxPool1d(2)

        # LSTM for temporal dynamics
        self.lstm = nn.LSTM(64, hidden_size, batch_first=True, bidirectional=True)

        # Classification head
        self.fc = nn.Linear(hidden_size * 2, n_classes)  # *2 for bidirectional

        # Dropout for regularization
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        # x shape: (batch, channels, time)
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)

        # Reshape for LSTM: (batch, time, features)
        x = x.permute(0, 2, 1)

        # LSTM
        lstm_out, _ = self.lstm(x)
        lstm_out = self.dropout(lstm_out[:, -1, :])  # Take last time step

        # Classification
        out = self.fc(lstm_out)
        return out

class FisherGuidedCompression:
    """Implements FG-GACS: Fisher Information Matrix guided adaptive compression"""

    def __init__(self, model, threshold=0.1):
        self.model = model
        self.threshold = threshold

    def compute_fisher_information(self, data_loader, device='cpu'):
        """Compute Fisher Information Matrix for parameter importance"""
        self.model.eval()
        fisher_info = {}

        for name, param in self.model.named_parameters():
            if param.requires_grad:
                fisher_info[name] = torch.zeros_like(param)

        for batch in data_loader:
            inputs, targets = batch
            inputs, targets = inputs.to(device), targets.to(device)

            self.model.zero_grad()
            outputs = self.model(inputs)
            loss = F.cross_entropy(outputs, targets)
            loss.backward()

            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    fisher_info[name] += param.grad.data ** 2

        # Average over batches
        n_batches = len(data_loader)
        for name in fisher_info:
            fisher_info[name] /= n_batches

        return fisher_info

    def compress_gradients(self, gradients, fisher_info):
        """Apply adaptive compression based on Fisher information"""
        compressed = {}
        masks = {}

        for name, grad in gradients.items():
            if name in fisher_info:
                fim = fisher_info[name]
                # Create mask for important parameters
                importance_mask = (fim > self.threshold).float()
                masks[name] = importance_mask

                # Apply sparsification
                compressed[name] = grad * importance_mask
            else:
                compressed[name] = grad
                masks[name] = torch.ones_like(grad)

        return compressed, masks

class BioSemanticSTGNN(nn.Module):
    """Bio-Semantic Spatio-Temporal Graph Neural Network for anomaly detection"""

    def __init__(self, n_features=128, n_hidden=64, n_classes=2):
        super(BioSemanticSTGNN, self).__init__()
        self.gat1 = GATConv(n_features, n_hidden, heads=4, concat=True)
        self.gat2 = GATConv(n_hidden * 4, n_hidden, heads=1, concat=False)
        self.classifier = nn.Linear(n_hidden, n_classes)

    def forward(self, x, edge_index):
        x = F.elu(self.gat1(x, edge_index))
        x = F.elu(self.gat2(x, edge_index))
        x = self.classifier(x)
        return x

if __name__ == "__main__":
    # Test the model
    model = BioAIModel()
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

    # Test with dummy data
    x = torch.randn(2, 64, 2500)  # batch=2, channels=64, time=2500
    output = model(x)
    print(f"Output shape: {output.shape}")