#!/usr/bin/env python3
"""
ANEF: Adaptive Neuro-Edge Federated Framework
Main entry point for the ANEF simulation
"""

from simulation.environment import ANEFSimulator
import argparse

def main():
    parser = argparse.ArgumentParser(description='ANEF Federated Learning Simulation')
    parser.add_argument('--clients', type=int, default=20, help='Number of clients')
    parser.add_argument('--servers', type=int, default=3, help='Number of MEC servers')
    parser.add_argument('--rounds', type=int, default=10, help='Number of federated rounds')
    parser.add_argument('--security-test', action='store_true', help='Run security tests')

    args = parser.parse_args()

    print("ANEF: Adaptive Neuro-Edge Federated Framework")
    print("=" * 50)
    print(f"Configuration:")
    print(f"  Clients: {args.clients}")
    print(f"  MEC Servers: {args.servers}")
    print(f"  Federated Rounds: {args.rounds}")
    print(f"  Security Test: {args.security_test}")
    print()

    # Run simulation
    simulator = ANEFSimulator(
        n_clients=args.clients,
        n_servers=args.servers,
        n_rounds=args.rounds
    )

    simulator.simulate_federated_learning()

    if args.security_test:
        simulator.run_security_test()

    simulator.plot_metrics()

    print("\nSimulation completed!")
    print("Results saved to anef_simulation_results.png")

if __name__ == "__main__":
    main()