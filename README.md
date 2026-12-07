# EdgeChain: Blockchain-Assisted Autonomous AI Agents for Secure and Privacy-Preserving Edge Communication

EdgeChain is a research prototype in which autonomous AI agents at the network edge share, verify and act on data through a permissioned **FISCO BCOS v3** blockchain. Each agent runs a lightweight CNN (EdgeCNN) for inference, and a **Deep Q-Network (DQN)** decides how it communicates and validates data. A smart contract records data hashes, validations and Byzantine reports, so misbehaving agents can be detected and audited.

All experiments run on a **real 4-node FISCO BCOS chain (PBFT consensus)** inside Docker, not a simulator.

> **Status:** research code accompanying an article under preparation. Interfaces and results may still change.

---

## Key features

- **Autonomous agents:** 20 agents by default, 6 of them Byzantine, each with its own EdgeCNN model.
- **Learned decision-making:** a DQN agent picks actions; `rl_comparison.py` compares it with Random, ε-greedy, Q-learning, DDQN and a simplified PPO.
- **Real Byzantine behaviour (v11):** Byzantine agents run real inference and corrupt their output through label flipping, confidence falsification, replay or inconsistency. Detection uses a statistical suspicion score against a shared reference batch (`byzantine_engine.py`).
- **On-chain accountability:** the `EdgeCommunication` Solidity contract handles device registration, data-hash upload, validation, Byzantine reporting and record verification.
- **Native FISCO BCOS v3 RPC:** `fisco_native_rpc.py` builds and signs FISCO's own binary transaction format rather than Ethereum RLP.
- **Ablation study:** removes each component in turn (adaptive cryptographic verification, adaptive adjustment, differential privacy, Byzantine-aware DQN, blockchain).
- **Live dashboard:** a Flask page at `http://localhost:5002` shows node and chain status.

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│              Docker network fisco-net (172.25.0.0/16)│
│                                                      │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌────────┐  │
│  │ Node 0   │ │ Node 1   │ │ Node 2   │ │ Node 3 │  │
│  │ RPC 8545 │ │ RPC 8546 │ │ RPC 8547 │ │RPC 8548│  │
│  │ P2P 30300│ │ P2P 30301│ │ P2P 30302│ │P2P30303│  │
│  │.0.10     │ │.0.11     │ │.0.12     │ │.0.13   │  │
│  └────┬─────┘ └────┬─────┘ └────┬─────┘ └───┬────┘  │
│       └────────────┴──── PBFT ──┴───────────┘       │
│                       │                             │
│            ┌──────────┴──────────┐                  │
│            │  edgechain-runner   │  172.25.0.20     │
│            │  20 AI agents + DQN │  dashboard :5002 │
│            │  smart contract I/O │                  │
│            └─────────────────────┘                  │
└─────────────────────────────────────────────────────┘
```

---

## Repository structure

| Path | Description |
|------|-------------|
| `contracts/EdgeCommunication.sol` | Smart contract (Solidity ^0.6.10) |
| `EdgeCommunication_abi.json` | Compiled contract ABI |
| `config/experiment_config.py` | Shared settings: seed, number of agents and Byzantine agents, episodes, datasets |
| `main_fisco_real.py` | Main experiment, v10 (Article 1 version) |
| `main_fisco_real_v11.py` | Revised experiment with real Byzantine behaviour and statistical detection; adds `--threshold` |
| `byzantine_engine.py` | Byzantine attack strategies and the reference-batch detector used by v11 |
| `fisco_native_rpc.py` | FISCO BCOS v3 native RPC and transaction-signing layer |
| `deploy_contract_python.py` | Compiles and deploys the contract; reads the key from `deployer_key.txt` |
| `generate_account.py` | Creates `deployer_key.txt` (the deployer account) if it doesn't exist |
| `ablation_study.py` | Six-configuration ablation study |
| `rl_comparison.py` | Compares DQN against other RL algorithms on the same chain and agents |
| `validate_detection.py` | Sanity check of the detection logic; needs no GPU, PyTorch or blockchain |
| `run_all.py` | Orchestrator: deploy, run the experiment, plot |
| `run_complete_experiment.py` | Full pipeline: main experiment, RL comparison and plots |
| `plot_results.py` | Generates the result figures |
| `edgechain_dashboard.py` | Flask monitoring dashboard on port 5002 |
| `dev_features.py` | Feature distributions from development runs |
| `build_chain.sh` | FISCO BCOS chain builder script |
| `setup_docker_chain.sh` | Copies native node configs into `chain_data/` and rewrites IPs for Docker |
| `docker-compose.yml` | Four FISCO nodes plus the experiment runner |
| `Dockerfile` | Runner image (PyTorch 2.4 + CUDA 12.4) |
| `results/` | Result JSON files from completed runs |
| `plots/` | Generated figures |

---

## Requirements

- Linux, or Windows 11 with **WSL2 (Ubuntu)**
- **Docker** and **Docker Compose v2**
- **NVIDIA GPU with the NVIDIA Container Toolkit.** This is optional; see *Running without a GPU*.
- About 10 GB of free disk space for the images and datasets

---

## Setup

### 1. Clone

```bash
git clone https://github.com/ihsanelahi103/Blockchain-Assisted-Autonomous-AI-Agents-for-Secure-and-Privacy-Preserving-Edge-Communication.git
cd Blockchain-Assisted-Autonomous-AI-Agents-for-Secure-and-Privacy-Preserving-Edge-Communication
```

### 2. Build the FISCO BCOS v3 nodes

Generate four local nodes with the FISCO BCOS v3 builder. See the official FISCO BCOS v3 documentation for downloading the `fisco-bcos` binary.

```bash
bash build_chain.sh -l 127.0.0.1:4 -p 30300,8545 -o ~/edge_lab/EdgeChain_FISCO/fisco_nodes/nodes
```

`setup_docker_chain.sh` expects the nodes, and the `fisco-bcos` binary, in:

```
~/edge_lab/EdgeChain_FISCO/fisco_nodes/nodes/127.0.0.1/
```

If yours are somewhere else, edit `SRC_NODES` at the top of `setup_docker_chain.sh`.

### 3. Prepare the chain data for Docker

```bash
chmod +x setup_docker_chain.sh
./setup_docker_chain.sh
```

### 4. Build the runner image

`docker-compose.yml` uses a pre-built image, so build it first:

```bash
docker build -t edgechain-with-torch:latest .
```

### 5. Start the blockchain

```bash
docker compose up -d fisco-node0 fisco-node1 fisco-node2 fisco-node3
sleep 15
docker compose ps
```

### 6. Start the experiment container

```bash
docker compose up -d edgechain
```

---

## Running experiments

```bash
# Quick test: one dataset, 3 episodes (about 5 minutes)
docker compose exec edgechain python3 run_all.py --dataset MNIST --episodes 3

# Full main experiment
docker compose exec edgechain python3 run_all.py --episodes 15

# Full pipeline: main experiment, RL comparison and plots
docker compose exec edgechain python3 run_complete_experiment.py --episodes 15

# Ablation study
docker compose exec edgechain python3 ablation_study.py --dataset MNIST --episodes 5

# RL algorithm comparison
docker compose exec edgechain python3 rl_comparison.py --dataset MNIST

# v11 experiment with real Byzantine detection (see the Dockerfile note under Known issues)
docker compose exec edgechain python3 main_fisco_real_v11.py --dataset MNIST --episodes 100 --seed 42 --threshold 0.45
```

Common options: `--dataset` (`MNIST`, `Fashion-MNIST`), `--episodes`, `--seed`, and `--rpc` (default `http://172.25.0.10:8545`, which can also be set with the `RPC_URL` environment variable).

### Detection sanity check (no GPU or blockchain needed)

```bash
python3 validate_detection.py
```

### Dashboard

```bash
docker compose exec edgechain python3 edgechain_dashboard.py
# then open http://localhost:5002
```

### Results

```bash
ls results/    # JSON results
ls plots/      # figures
```

### Stop and clean up

```bash
docker compose down        # stop
docker compose down -v     # stop and delete volumes
```

---

## Running without a GPU

`docker-compose.yml` reserves an NVIDIA GPU for the runner. On a machine without one, delete the `deploy:` block under the `edgechain` service. The code falls back to the CPU automatically, but training is much slower.

---

## Configuration

Default settings are in `config/experiment_config.py`:

| Setting | Default |
|---------|---------|
| `RANDOM_SEED` | 42 |
| `N_AGENTS` | 20 |
| `N_BYZANTINE` | 6 |
| `N_EPISODES` | 15 |
| `N_STEPS` | 50 |

---

## Security notes

The following files are **not** in this repository and must never be committed:

- `deployer_key.txt`, the deployer account's private key. It is created automatically by `generate_account.py`.
- The node certificates and keys (`ssl.key`, `ssl.crt`, `ca.crt`, and the files under `chain_data/`). They are created by `build_chain.sh`.

`.gitignore` already excludes `*.key`, `*.crt`, `*.pem`, `deployer_key.txt` and `.env`.

---

## Known issues

- The `Dockerfile` copies only the v10 files. To run `main_fisco_real_v11.py`, `rl_comparison.py` or the dashboard inside the container, add `byzantine_engine.py`, `fisco_native_rpc.py`, `main_fisco_real_v11.py`, `rl_comparison.py` and `edgechain_dashboard.py` to its `COPY` lines, then rebuild the image.
- `requirements.txt` does not list `torch`, `torchvision`, `flask` or `eth-abi`. The Docker image provides PyTorch and torchvision; install the others yourself when running outside Docker.
- `docker-compose.yml` sets `RPC_URL=https://...`, but the scripts default to `http://...`. Use whichever scheme your node's RPC is configured for.

---

## Citation

If you use this code, please cite the accompanying article (details to be added after publication).

## License

To be decided. Until a license is added, all rights are reserved by the author.

## Contact

Ihsan Elahi ([@ihsanelahi103](https://github.com/ihsanelahi103))
