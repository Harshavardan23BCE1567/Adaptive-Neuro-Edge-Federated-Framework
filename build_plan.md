# ANEF Project Build Plan

## Phase 1: System Design
- Define three-tier architecture
- Identify modules: Wearable client, MEC server, Cloud orchestrator
- Specify interfaces and data flows

## Phase 2: Module Design
- **Wearable Client**: Local training, FG-GACS compression, encryption
- **MEC Server**: TEE simulation, BS-ST-GNN anomaly detection, secure aggregation
- **Cloud Orchestrator**: Global model management, PKI, epidemiological tracking

## Phase 3: Data Flow Design
- Physiological data generation (simulate EEG/ECG)
- Local gradient computation and compression
- Encrypted transmission over simulated 6G
- Secure aggregation and anomaly filtering
- Global model update and distribution

## Phase 4: Simulation/Training
- Implement deep learning models for bio-signal processing (CNN/LSTM for EEG)
- Federated learning algorithm with FedAvg
- FG-GACS: Fisher Information Matrix guided compression
- BS-ST-GNN: Graph neural network for spatio-temporal anomaly detection

## Phase 5: Integration
- Connect modules with secure communication
- Implement TEE-encrypted aggregation pipeline
- Add zero-knowledge proofs for privacy

## Phase 6: Testing and Validation
- Simulate non-IID data distributions
- Test convergence under heterogeneous data
- Validate communication efficiency
- Test security against poisoning and inversion attacks
- Performance benchmarks: latency, accuracy, privacy

## Technologies and Tools
- Programming: Python 3.10+
- ML Frameworks: PyTorch for neural networks, federated learning
- Compression: Custom implementation of adaptive compressive sensing
- Security: Cryptography library for encryption, simulate TEE with secure enclaves
- Networking: Simulate 6G with low-latency channels
- Data: Generate synthetic EEG data using libraries like MNE or custom
- Graph NN: PyTorch Geometric for GNN implementation

## Assumptions and Simplifications
- Simulate 6G network as ideal low-latency, high-bandwidth
- Use software simulation for TEE instead of hardware
- Generate synthetic bio-data instead of real sensors
- Focus on EEG-based visual reconstruction as use case
- Assume small-scale deployment (10-100 clients) for simulation