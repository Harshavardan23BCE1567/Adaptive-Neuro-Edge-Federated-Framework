# ANEF System Architecture

## High-Level Overview
ANEF is a three-tier federated learning framework for secure BCI over 6G:

1. **Tier 1: Bio-Perception Layer (Wearable Edge)**
   - Devices: Consumer wearables with EEG/ECG sensors
   - Functionality: Local data collection, lightweight model training, adaptive compression, encryption
   - Output: Encrypted compressed gradients

2. **Tier 2: 6G Cognitive Edge Layer (MEC Aggregators)**
   - Devices: 6G base stations with GPU clusters and TEE hardware
   - Functionality: Secure aggregation, anomaly detection, model updates
   - Output: Filtered global model updates

3. **Tier 3: Global Orchestration Layer (Cloud Fabric)**
   - Devices: Decentralized cloud servers
   - Functionality: Global model management, cross-regional coordination, PKI
   - Output: Orchestrated updates and analytics

## Module Breakdown

### Wearable Client Module
- **Inputs**: Raw physiological signals (EEG/ECG)
- **Processing**:
  - Preprocess data (filtering, normalization)
  - Local model training on bio-AI model (CNN/LSTM for classification/reconstruction)
  - Compute Fisher Information Matrix for parameter importance
  - Apply FG-GACS compression based on FIM
  - Encrypt compressed gradients with MEC's public key
- **Outputs**: Encrypted sparse gradients
- **Interactions**: Sends to MEC server, receives global model updates

### MEC Server Module
- **Inputs**: Encrypted gradients from multiple clients
- **Processing**:
  - Decrypt gradients in TEE enclave
  - Map gradients to spatio-temporal graph nodes
  - Run BS-ST-GNN to detect anomalies (poisoning vs. genuine bio-events)
  - Aggregate valid gradients using secure FedAvg
  - Re-encrypt updated global model
- **Outputs**: Encrypted global model updates
- **Interactions**: Receives from clients, sends to clients and cloud

### Cloud Orchestrator Module
- **Inputs**: Aggregated model updates from MEC servers
- **Processing**:
  - Maintain global foundation model
  - Coordinate asynchronous aggregation across regions
  - Track epidemiological trends
  - Manage PKI for TEE handshakes
- **Outputs**: Updated global models, analytics
- **Interactions**: Orchestrates MEC servers

## Data Flow
1. Wearables collect bio-data and train local models
2. Compress and encrypt gradients, send to MEC
3. MEC decrypts, filters anomalies, aggregates securely
4. Sends updated model back to wearables
5. Cloud coordinates global updates and analytics

## Security Layers
- **Encryption**: End-to-end encryption for all transmissions
- **TEE**: Hardware isolation for aggregation
- **Anomaly Detection**: Graph-based filtering of malicious updates
- **Zero-Knowledge**: Aggregation without revealing individual gradients