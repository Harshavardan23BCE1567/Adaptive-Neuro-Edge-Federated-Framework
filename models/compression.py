import torch
import torch.nn as nn
import torch.nn.functional as F
from models.bio_ai import BioAIModel

class AdaptiveCompressiveSensing:
    """Adaptive Compressive Sensing for gradient compression"""

    def __init__(self, compression_ratio=0.1):
        self.compression_ratio = compression_ratio

    def compress(self, tensor):
        """Apply compressive sensing to tensor"""
        # Simple top-k sparsification as baseline
        k = int(tensor.numel() * self.compression_ratio)
        values, indices = torch.topk(tensor.abs().flatten(), k)
        mask = torch.zeros_like(tensor).flatten()
        mask[indices] = 1
        mask = mask.reshape(tensor.shape)

        compressed = tensor * mask
        return compressed, mask

    def decompress(self, compressed, mask):
        """Decompress (for reconstruction if needed)"""
        return compressed  # For sparsification, decompression is just the sparse tensor

class FisherGuidedGACS:
    """Fisher-Guided Generative Adaptive Compressive Sensing"""

    def __init__(self, model, compression_ratio=0.1):
        self.model = model
        self.compression_ratio = compression_ratio
        self.acs = AdaptiveCompressiveSensing(compression_ratio)

    def compute_fisher_matrix(self, data_loader, device='cpu'):
        """Compute Fisher Information Matrix"""
        fisher_info = {}
        self.model.eval()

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
                if param.requires_grad and param.grad is not None:
                    fisher_info[name] += param.grad.data ** 2 / len(data_loader)

        return fisher_info

    def compress_gradients(self, gradients, fisher_info):
        """Compress gradients using Fisher-guided adaptive sensing"""
        compressed_grads = {}
        masks = {}

        for name, grad in gradients.items():
            if name in fisher_info:
                fim = fisher_info[name]
                # Use Fisher information to guide compression
                # Higher Fisher values = more important parameters
                importance_scores = fim.abs().flatten()
                k = int(importance_scores.numel() * self.compression_ratio)

                # Select top-k most important parameters
                _, indices = torch.topk(importance_scores, k)
                mask = torch.zeros_like(importance_scores)
                mask[indices] = 1
                mask = mask.reshape(fim.shape)

                compressed_grads[name] = grad * mask
                masks[name] = mask
            else:
                # Fallback to standard compression
                compressed, mask = self.acs.compress(grad)
                compressed_grads[name] = compressed
                masks[name] = mask

        return compressed_grads, masks

if __name__ == "__main__":
    # Test compression
    model = BioAIModel()
    fg_gacs = FisherGuidedGACS(model)

    # Dummy gradients
    gradients = {name: torch.randn_like(param) for name, param in model.named_parameters()}

    # Dummy data loader
    class DummyLoader:
        def __init__(self):
            self.data = [(torch.randn(2, 64, 2500), torch.randint(0, 2, (2,))) for _ in range(5)]
        def __iter__(self):
            return iter(self.data)
        def __len__(self):
            return len(self.data)

    loader = DummyLoader()
    fisher_info = fg_gacs.compute_fisher_matrix(loader)

    compressed, masks = fg_gacs.compress_gradients(gradients, fisher_info)
    print("Compression test completed")