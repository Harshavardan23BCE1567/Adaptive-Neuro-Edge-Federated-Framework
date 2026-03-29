#!/usr/bin/env python3
"""
Simple test of ANEF components
"""

import torch
from models.bio_ai import BioAIModel
from models.compression import FisherGuidedGACS
from models.anomaly import AnomalyDetector
from security.crypto import SecureEncryption, TEESimulator

def test_bio_ai_model():
    print("Testing Bio-AI Model...")
    model = BioAIModel()
    x = torch.randn(2, 64, 250)  # batch=2, channels=64, time=250
    output = model(x)
    assert output.shape == (2, 2), f"Expected (2, 2), got {output.shape}"
    print("✓ Bio-AI Model test passed")

def test_compression():
    print("Testing FG-GACS Compression...")
    model = BioAIModel()
    fg_gacs = FisherGuidedGACS(model)

    gradients = {name: torch.randn_like(param) for name, param in model.named_parameters()}
    fisher_info = {name: torch.ones_like(grad) for name, grad in gradients.items()}

    compressed, masks = fg_gacs.compress_gradients(gradients, fisher_info)
    assert len(compressed) == len(gradients), "Compression failed"
    print("✓ Compression test passed")

def test_anomaly_detection():
    print("Testing Anomaly Detection...")
    detector = AnomalyDetector()

    # Create test updates
    updates = []
    for _ in range(5):
        update = {'param1': torch.randn(10, 10), 'param2': torch.randn(5)}
        updates.append(update)

    anomalies, scores = detector.detect_anomalies(updates)
    assert len(anomalies) == 5, f"Expected 5 results, got {len(anomalies)}"
    print("✓ Anomaly detection test passed")

def test_security():
    print("Testing Security Components...")
    client_enc = SecureEncryption()
    server_enc = SecureEncryption()

    test_data = {'param': torch.randn(5, 5)}
    encrypted = client_enc.encrypt_data(test_data, server_enc.get_public_key_bytes())
    decrypted = server_enc.decrypt_data(encrypted)

    assert torch.equal(decrypted['param'], test_data['param']), "Encryption/decryption failed"
    print("✓ Security test passed")

def test_tee():
    print("Testing TEE Simulation...")
    tee = TEESimulator()

    updates = [{'param': torch.randn(5, 5)} for _ in range(3)]
    encrypted_updates = [tee.encryption.encrypt_data(update, tee.encryption.get_public_key_bytes()) for update in updates]

    aggregated = tee.secure_aggregate(encrypted_updates)
    assert 'param' in aggregated, "TEE aggregation failed"
    print("✓ TEE test passed")

if __name__ == "__main__":
    print("ANEF Component Tests")
    print("=" * 30)

    test_bio_ai_model()
    test_compression()
    test_anomaly_detection()
    test_security()
    test_tee()

    print("\nAll tests passed! ✓")