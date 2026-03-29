# ANEF: Adaptive Neuro-Edge Federated Framework

## Overview

ANEF is a secure, convergence-guaranteed, 6G-enabled federated brain-computer interface framework that addresses the trilemma of communication efficiency, statistical convergence, and cryptographic security in edge-native bio-AI systems.

## Key Features

- **Fisher-Guided Generative Adaptive Compressive Sensing (FG-GACS)**: Intelligently compresses gradients based on parameter importance
- **Bio-Semantic Spatio-Temporal Graph Neural Network (BS-ST-GNN)**: Detects anomalies and distinguishes cyber-attacks from genuine medical events
- **TEE-Encapsulated Zero-Knowledge Aggregation**: Provides hardware-level security for federated aggregation
- **Three-Tier Architecture**: Wearable edge, MEC aggregators, and cloud orchestration

## Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Wearable Edge  │    │   MEC Servers   │    │   Cloud Fabric  │
│                 │    │                 │    │                 │
│ • Local Training│    │ • Secure Agg.  │    │ • Coordination  │
│ • FG-GACS Comp. │    │ • Anomaly Det.  │    │ • PKI Mgmt     │
│ • Encryption    │    │ • TEE Enclave   │    │ • Analytics     │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Basic simulation
python main.py

# Custom configuration
python main.py --clients 50 --servers 5 --rounds 20 --security-test
```

## Project Structure

```
anef_project/
├── data/              # Data generation utilities
├── models/            # Neural network models and compression
├── security/          # Cryptographic and TEE components
├── federated/         # FL client/server implementations
├── simulation/        # Main simulation environment
├── tests/             # Unit tests
├── main.py            # Entry point
└── requirements.txt   # Dependencies
```

## Key Components

### Bio-AI Model
CNN-LSTM architecture for EEG signal processing and classification.

### Compression
Fisher Information Matrix-guided adaptive sparsification to preserve bio-semantic nuances.

### Anomaly Detection
Graph neural network that models spatio-temporal relationships between client updates.

### Security
RSA encryption with TEE simulation for zero-knowledge aggregation.

## Results

The framework demonstrates:
- **Convergence**: Stable model convergence across non-IID bio-data
- **Efficiency**: Significant reduction in communication overhead
- **Security**: Robust defense against poisoning and inversion attacks

## Assumptions and Simplifications

- Simulated 6G network with ideal low-latency characteristics
- Software simulation of TEE hardware enclaves
- Synthetic EEG data generation instead of real physiological sensors
- Binary classification task for demonstration
- Small-scale deployment (10-100 clients) for computational feasibility

## Future Work

- Integration with real EEG hardware
- Hardware TEE implementation
- Real 6G network testing
- Multi-modal bio-signal processing
- Clinical validation studies