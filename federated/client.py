import torch
import torch.nn as nn
import torch.optim as optim
from models.bio_ai import BioAIModel
from models.compression import FisherGuidedGACS
from security.crypto import SecureEncryption
from data.generators import EEGDataGenerator
import numpy as np

class WearableClient:
    """Federated learning client on wearable device"""

    def __init__(self, client_id, model, data_generator):
        self.client_id = client_id
        self.model = model
        self.data_generator = data_generator
        self.encryption = SecureEncryption()
        self.compression = FisherGuidedGACS(model)
        self.optimizer = optim.Adam(model.parameters(), lr=0.001)
        self.criterion = nn.CrossEntropyLoss()

    def local_train(self, n_epochs=5, batch_size=16):
        """Perform local training on wearable data"""
        self.model.train()

        # Generate local data
        raw_data = self.data_generator.generate_eeg_signal(self.client_id)
        data = raw_data.get_data()  # Shape: (n_channels, n_times)

        # Create dummy labels (simulate classification task)
        n_samples = data.shape[1] // 250  # 1-second windows
        labels = torch.randint(0, 2, (n_samples,))  # Binary classification

        # Create data loader
        dataset = []
        for i in range(n_samples):
            start = i * 250
            end = start + 250
            if end <= data.shape[1]:
                window = data[:, start:end]
                dataset.append((torch.tensor(window, dtype=torch.float32), labels[i]))

        # Local training
        for epoch in range(n_epochs):
            epoch_loss = 0
            for inputs, targets in dataset:
                inputs = inputs.unsqueeze(0)  # Add batch dim
                targets = targets.unsqueeze(0)

                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()

            print(f"Client {self.client_id} Epoch {epoch+1}/{n_epochs} Loss: {epoch_loss/len(dataset):.4f}")

        # Compute gradients for federation
        gradients = {name: param.grad.clone() for name, param in self.model.named_parameters() if param.grad is not None}

        return gradients

    def compress_and_encrypt(self, gradients, server_public_key):
        """Compress gradients using FG-GACS and encrypt"""
        # Compute Fisher information (simplified)
        fisher_info = {name: torch.ones_like(grad) for name, grad in gradients.items()}

        # Compress
        compressed_grads, masks = self.compression.compress_gradients(gradients, fisher_info)

        # Encrypt
        encrypted_update = self.encryption.encrypt_data(compressed_grads, server_public_key)

        return encrypted_update

    def update_model(self, global_update):
        """Update local model with global parameters"""
        for name, param in self.model.named_parameters():
            if name in global_update:
                param.data = global_update[name].clone()

if __name__ == "__main__":
    # Test client
    model = BioAIModel()
    generator = EEGDataGenerator()
    client = WearableClient(0, model, generator)

    gradients = client.local_train(n_epochs=2)
    print(f"Local training completed. Gradients: {len(gradients)} parameters")