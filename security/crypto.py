import torch
from cryptography.hazmat.primitives import serialization, hashes
from cryptography.hazmat.primitives.asymmetric import rsa, padding
from cryptography.hazmat.backends import default_backend
import pickle
import base64

class SecureEncryption:
    """Encryption utilities for secure communication"""

    def __init__(self):
        self.private_key = None
        self.public_key = None
        self.generate_keys()

    def generate_keys(self):
        """Generate RSA key pair"""
        self.private_key = rsa.generate_private_key(
            public_exponent=65537,
            key_size=2048,
            backend=default_backend()
        )
        self.public_key = self.private_key.public_key()

    def get_public_key_bytes(self):
        """Get public key as bytes for sharing"""
        return self.public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo
        )

    def encrypt_data(self, data, public_key_bytes):
        """Encrypt data with public key"""
        public_key = serialization.load_pem_public_key(
            public_key_bytes,
            backend=default_backend()
        )

        # Serialize data
        data_bytes = pickle.dumps(data)

        # Encrypt in chunks (RSA has size limits)
        chunk_size = 190  # Safe size for 2048-bit RSA
        encrypted_chunks = []

        for i in range(0, len(data_bytes), chunk_size):
            chunk = data_bytes[i:i + chunk_size]
            encrypted_chunk = public_key.encrypt(
                chunk,
                padding.OAEP(
                    mgf=padding.MGF1(algorithm=hashes.SHA256()),
                    algorithm=hashes.SHA256(),
                    label=None
                )
            )
            encrypted_chunks.append(encrypted_chunk)

        return encrypted_chunks

    def decrypt_data(self, encrypted_chunks):
        """Decrypt data with private key"""
        decrypted_chunks = []

        for encrypted_chunk in encrypted_chunks:
            decrypted_chunk = self.private_key.decrypt(
                encrypted_chunk,
                padding.OAEP(
                    mgf=padding.MGF1(algorithm=hashes.SHA256()),
                    algorithm=hashes.SHA256(),
                    label=None
                )
            )
            decrypted_chunks.append(decrypted_chunk)

        # Reassemble data
        data_bytes = b''.join(decrypted_chunks)
        data = pickle.loads(data_bytes)
        return data

class TEESimulator:
    """Simulates Trusted Execution Environment for secure aggregation"""

    def __init__(self):
        self.encryption = SecureEncryption()
        self.secure_memory = {}  # Simulated secure enclave memory

    def secure_aggregate(self, encrypted_updates):
        """Perform secure aggregation within TEE"""
        # Decrypt all updates
        decrypted_updates = []
        for encrypted_update in encrypted_updates:
            update = self.encryption.decrypt_data(encrypted_update)
            decrypted_updates.append(update)

        # Aggregate gradients
        aggregated_update = self._federated_average(decrypted_updates)

        # Store in secure memory
        self.secure_memory['global_model'] = aggregated_update

        return aggregated_update

    def _federated_average(self, updates):
        """Simple FedAvg implementation"""
        if not updates:
            return {}

        # Initialize with first update
        aggregated = {name: torch.zeros_like(param) for name, param in updates[0].items()}

        # Sum all updates
        for update in updates:
            for name, param in update.items():
                aggregated[name] += param

        # Average
        n_clients = len(updates)
        for name in aggregated:
            aggregated[name] /= n_clients

        return aggregated

    def get_global_model(self):
        """Retrieve global model from secure memory"""
        return self.secure_memory.get('global_model', {})

class ZeroKnowledgeAggregation:
    """Zero-knowledge aggregation pipeline"""

    def __init__(self):
        self.tee = TEESimulator()

    def aggregate_updates(self, encrypted_updates):
        """Aggregate without revealing individual updates"""
        # All processing happens in TEE
        global_update = self.tee.secure_aggregate(encrypted_updates)

        # Re-encrypt for distribution
        encrypted_global = self.tee.encryption.encrypt_data(
            global_update,
            self.tee.encryption.get_public_key_bytes()
        )

        return encrypted_global

if __name__ == "__main__":
    # Test encryption
    client_enc = SecureEncryption()
    server_enc = SecureEncryption()

    # Client encrypts data
    test_data = {'param1': torch.randn(10, 10), 'param2': torch.randn(5)}
    encrypted = client_enc.encrypt_data(test_data, server_enc.get_public_key_bytes())

    # Server decrypts
    decrypted = server_enc.decrypt_data(encrypted)
    print("Encryption test passed:", torch.equal(decrypted['param1'], test_data['param1']))

    # Test TEE aggregation
    tee = TEESimulator()
    updates = [test_data, {'param1': torch.randn(10, 10), 'param2': torch.randn(5)}]
    encrypted_updates = [server_enc.encrypt_data(update, server_enc.get_public_key_bytes()) for update in updates]

    aggregated = tee.secure_aggregate(encrypted_updates)
    print("TEE aggregation completed")