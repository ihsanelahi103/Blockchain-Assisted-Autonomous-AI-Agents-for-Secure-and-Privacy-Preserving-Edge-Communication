# EdgeChain — Docker Deployment

## Blockchain-Assisted Autonomous AI Agents for Secure Edge Communication

This project runs EdgeChain experiments on a **real FISCO BCOS v3 blockchain** 
inside Docker containers. Each blockchain node runs in its own container, 
simulating a distributed edge computing environment.

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                  Docker Network (172.25.0.0/16)      │
│                                                      │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌────────┐ │
│  │ Node 0   │ │ Node 1   │ │ Node 2   │ │ Node 3 │ │
│  │ :8545    │ │ :8546    │ │ :8547    │ │ :8548  │ │
│  │ PBFT     │ │ PBFT     │ │ PBFT     │ │ PBFT   │ │
│  │ 172.25.  │ │ 172.25.  │ │ 172.25.  │ │172.25. │ │
│  │ 0.10     │ │ 0.11     │ │ 0.12     │ │0.13    │ │
│  └────┬─────┘ └────┬─────┘ └────┬─────┘ └───┬────┘ │
│       └─────────┬───┴────────────┴───────────┘      │
│                 │ P2P Consensus                      │
│       ┌─────────┴──────────┐                         │
│       │  EdgeChain Runner  │                         │
│       │  172.25.0.20       │                         │
│       │  - 20 AI Agents    │                         │
│       │  - Smart Contract  │                         │
│       │  - DQN Models      │                         │
│       └────────────────────┘                         │
└─────────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites
- Docker & Docker Compose installed
- Existing FISCO BCOS native setup at `~/edge_lab/EdgeChain_FISCO/`

### Step 1: Setup
```bash
cd ~/edge_lab/EdgeChain_FISCO_Docker
chmod +x setup_docker_chain.sh
./setup_docker_chain.sh
```

### Step 2: Start Blockchain Nodes
```bash
docker compose up -d fisco-node0 fisco-node1 fisco-node2 fisco-node3
sleep 15
docker compose ps
```

### Step 3: Build & Start Experiment Container
```bash
docker compose up -d edgechain
```

### Step 4: Run Experiment
```bash
# Quick test (1 dataset, 3 episodes, ~5 min)
docker compose exec edgechain python3 run_all.py --dataset MNIST --episodes 3

# Full run (all 5 datasets, 15 episodes, ~2.5 hours)
docker compose exec edgechain python3 run_all.py --episodes 15
```

### Step 5: View Results
```bash
cat results/fisco_real_results.json
ls plots/
```

### Step 6: Stop
```bash
docker compose down
```

## Files

| File | Description |
|------|-------------|
| `docker-compose.yml` | 4 FISCO nodes + experiment runner |
| `Dockerfile` | Python container with all dependencies |
| `setup_docker_chain.sh` | Copies native configs for Docker |
| `run_all.py` | Orchestrator: deploy + experiment + plots |
| `main_fisco_real.py` | Main experiment (auto-deploys per dataset) |
| `deploy_contract_python.py` | Smart contract deployer |
| `plot_results.py` | Generates 7 publication-quality plots |

## Docker Commands Reference

```bash
# View node logs
docker compose logs fisco-node0 --tail 20

# Check container status
docker compose ps

# Enter experiment container
docker compose exec edgechain bash

# Restart nodes
docker compose restart fisco-node0 fisco-node1 fisco-node2 fisco-node3

# Full cleanup
docker compose down -v
```
