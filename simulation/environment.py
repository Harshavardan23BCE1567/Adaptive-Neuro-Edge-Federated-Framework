import torch
import numpy as np
import matplotlib.pyplot as plt
from data.generators import EEGDataGenerator
from models.bio_ai import BioAIModel
from federated.client import WearableClient
from federated.server import CloudOrchestrator
from models.compression import FisherGuidedGACS

class ANEFSimulator:
    """Complete ANEF framework simulator"""

    def __init__(self, n_clients=20, n_servers=3, n_rounds=10):
        self.n_clients = n_clients
        self.n_servers = n_servers
        self.n_rounds = n_rounds

        # Initialize components
        self.data_generator = EEGDataGenerator()
        self.orchestrator = CloudOrchestrator(n_servers)

        # Create clients
        self.clients = []
        for i in range(n_clients):
            model = BioAIModel()
            client = WearableClient(i, model, self.data_generator)
            self.clients.append(client)

        # Initialize clients with global model
        self.orchestrator.initialize_clients(self.clients)

        # Metrics tracking
        self.metrics = {
            'rounds': [],
            'accuracy': [],
            'communication_cost': [],
            'anomalies_detected': []
        }

    def simulate_federated_learning(self):
        """Run the complete federated learning simulation"""
        print("Starting ANEF Federated Learning Simulation")
        print(f"Clients: {self.n_clients}, Servers: {self.n_servers}, Rounds: {self.n_rounds}")

        for round_num in range(self.n_rounds):
            print(f"\n--- Round {round_num + 1}/{self.n_rounds} ---")

            # Clients perform local training
            client_updates = []
            for client in self.clients:
                gradients = client.local_train(n_epochs=3)
                # In real scenario, compress and encrypt here
                client_updates.append(gradients)

            # Servers aggregate (simplified)
            self.orchestrator.federated_round()

            # Update all clients with new global model
            global_model = self.orchestrator.get_global_model()
            for client in self.clients:
                client.update_model(global_model)

            # Evaluate performance
            accuracy = self.evaluate_global_model()
            comm_cost = self.calculate_communication_cost(client_updates)

            self.metrics['rounds'].append(round_num + 1)
            self.metrics['accuracy'].append(accuracy)
            self.metrics['communication_cost'].append(comm_cost)
            self.metrics['anomalies_detected'].append(0)  # Placeholder

            print(".4f")
            print(".2f")

    def evaluate_global_model(self):
        """Evaluate global model accuracy on test data"""
        global_model = self.orchestrator.global_model
        global_model.eval()

        # Generate test data
        test_data = []
        test_labels = []
        for _ in range(50):  # 50 test samples
            raw = self.data_generator.generate_eeg_signal()
            data = raw.get_data()
            # Take first 250 samples (1 second)
            window = data[:, :250]
            label = torch.randint(0, 2, (1,)).item()  # Random label for simulation
            test_data.append(torch.tensor(window, dtype=torch.float32))
            test_labels.append(label)

        correct = 0
        total = len(test_data)

        with torch.no_grad():
            for inputs, target in zip(test_data, test_labels):
                inputs = inputs.unsqueeze(0)
                outputs = global_model(inputs)
                pred = outputs.argmax(dim=1).item()
                if pred == target:
                    correct += 1

        return correct / total

    def calculate_communication_cost(self, updates):
        """Calculate communication cost (total parameters transmitted)"""
        total_params = 0
        for update in updates:
            for param in update.values():
                total_params += param.numel()
        return total_params

    def plot_metrics(self):
        """Plot simulation metrics"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))

        ax1.plot(self.metrics['rounds'], self.metrics['accuracy'])
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Round')
        ax1.set_ylabel('Accuracy')

        ax2.plot(self.metrics['rounds'], self.metrics['communication_cost'])
        ax2.set_title('Communication Cost')
        ax2.set_xlabel('Round')
        ax2.set_ylabel('Parameters Transmitted')

        ax3.plot(self.metrics['rounds'], self.metrics['anomalies_detected'])
        ax3.set_title('Anomalies Detected')
        ax3.set_xlabel('Round')
        ax3.set_ylabel('Count')

        ax4.axis('off')  # Empty subplot

        plt.tight_layout()
        plt.savefig('anef_simulation_results.png')
        plt.show()

    def run_security_test(self):
        """Test security features"""
        print("\n--- Security Test ---")

        # Test anomaly detection
        server = self.orchestrator.servers[0]

        # Create normal and anomalous updates
        normal_updates = []
        anomalous_updates = []

        for _ in range(5):
            normal = {name: torch.randn_like(param) * 0.1 for name, param in server.global_model.named_parameters()}
            anomalous = {name: torch.randn_like(param) * 10 for name, param in server.global_model.named_parameters()}  # Much larger
            normal_updates.append(normal)
            anomalous_updates.append(anomalous)

        all_updates = normal_updates + anomalous_updates
        encrypted_updates = [server.tee.encryption.encrypt_data(update, server.tee.encryption.get_public_key_bytes()) for update in all_updates]

        server.receive_updates(encrypted_updates)
        result = server.process_updates()

        print("Security test: Anomaly detection and secure aggregation completed")

if __name__ == "__main__":
    # Run simulation
    simulator = ANEFSimulator(n_clients=10, n_servers=2, n_rounds=5)
    simulator.simulate_federated_learning()
    simulator.run_security_test()
    simulator.plot_metrics()

    print("\nANEF Simulation completed successfully!")