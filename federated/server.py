import torch
from models.anomaly import AnomalyDetector
from security.crypto import TEESimulator, ZeroKnowledgeAggregation
from models.bio_ai import BioAIModel

class MECServer:
    """Mobile Edge Computing server with TEE and anomaly detection"""

    def __init__(self, server_id, global_model):
        self.server_id = server_id
        self.global_model = global_model
        self.tee = TEESimulator()
        self.anomaly_detector = AnomalyDetector()
        self.zka = ZeroKnowledgeAggregation()

    def receive_updates(self, encrypted_updates):
        """Receive encrypted updates from clients"""
        self.pending_updates = encrypted_updates

    def process_updates(self):
        """Process updates: decrypt, detect anomalies, aggregate"""
        # Decrypt updates in TEE
        decrypted_updates = []
        for encrypted_update in self.pending_updates:
            update = self.tee.encryption.decrypt_data(encrypted_update)
            decrypted_updates.append(update)

        # Detect anomalies
        anomalies, scores = self.anomaly_detector.detect_anomalies(decrypted_updates)
        print(f"Server {self.server_id}: Detected {anomalies.sum().item()} anomalies out of {len(decrypted_updates)}")

        # Filter anomalous updates
        valid_updates = self.anomaly_detector.filter_updates(decrypted_updates, anomalies)

        if not valid_updates:
            print("No valid updates after anomaly filtering - using all updates")
            valid_updates = decrypted_updates

        # Secure aggregation
        global_update = self.tee.secure_aggregate(
            [self.tee.encryption.encrypt_data(update, self.tee.encryption.get_public_key_bytes()) for update in valid_updates]
        )

        # Update global model
        for name, param in self.global_model.named_parameters():
            if name in global_update:
                param.data = global_update[name].clone()

        return global_update

    def get_global_model_params(self):
        """Get current global model parameters"""
        return {name: param.data.clone() for name, param in self.global_model.named_parameters()}

    def broadcast_model(self):
        """Broadcast updated model to clients"""
        model_params = self.get_global_model_params()
        encrypted_model = self.tee.encryption.encrypt_data(model_params, self.tee.encryption.get_public_key_bytes())
        return encrypted_model

class CloudOrchestrator:
    """Cloud orchestrator for global coordination"""

    def __init__(self, n_servers=3):
        self.n_servers = n_servers
        self.global_model = BioAIModel()
        self.servers = [MECServer(i, BioAIModel()) for i in range(n_servers)]
        self.round = 0

    def initialize_clients(self, clients):
        """Initialize clients with global model"""
        global_params = self.get_global_model()
        for client in clients:
            client.update_model(global_params)

    def federated_round(self, clients_per_server=5):
        """Execute one federated learning round"""
        self.round += 1
        print(f"\n=== Federated Round {self.round} ===")

        # Each server collects updates from its clients
        for server in self.servers:
            # Simulate clients training and sending updates
            encrypted_updates = []
            for client_id in range(clients_per_server):
                # In real implementation, this would come from actual clients
                # For simulation, we'll create dummy updates
                dummy_update = {name: torch.randn_like(param) for name, param in server.global_model.named_parameters()}
                encrypted = server.tee.encryption.encrypt_data(dummy_update, server.tee.encryption.get_public_key_bytes())
                encrypted_updates.append(encrypted)

            server.receive_updates(encrypted_updates)
            server.process_updates()

        # Aggregate across servers
        self.aggregate_server_updates()

    def aggregate_server_updates(self):
        """Aggregate updates from all MEC servers"""
        server_models = [server.get_global_model_params() for server in self.servers]

        # Simple averaging
        aggregated = {}
        for name in server_models[0]:
            params = [model[name] for model in server_models]
            aggregated[name] = torch.stack(params).mean(dim=0)

        # Update global model
        for name, param in self.global_model.named_parameters():
            param.data = aggregated[name].clone()

    def get_global_model(self):
        """Get current global model"""
        return {name: param.data.clone() for name, param in self.global_model.named_parameters()}

if __name__ == "__main__":
    # Test server
    global_model = BioAIModel()
    server = MECServer(0, global_model)

    # Dummy encrypted updates
    updates = [{name: torch.randn_like(param) for name, param in global_model.named_parameters()} for _ in range(3)]
    encrypted_updates = [server.tee.encryption.encrypt_data(update, server.tee.encryption.get_public_key_bytes()) for update in updates]

    server.receive_updates(encrypted_updates)
    result = server.process_updates()
    print("Server processing completed")