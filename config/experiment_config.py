"""Experiment configuration for EdgeChain FISCO BCOS."""

RANDOM_SEED       = 42
N_AGENTS          = 20
N_BYZANTINE       = 6
N_EPISODES        = 15
N_STEPS           = 50
INFERENCE_TIME_MS = 156.0
COMM_TIME_MS      = 145.0
INFEDGE_GAS_PER_CALL = 4_300_000
RESULTS_DIR       = "results"

DATASETS = {
    'MNIST':          {'base_acc': 0.9926, 'train_acc': 0.9997, 'n_attacks': 5},
    'Fashion-MNIST':  {'base_acc': 0.9292, 'train_acc': 0.9881, 'n_attacks': 3},
    'Fashion-Easy':   {'base_acc': 0.9955, 'train_acc': 0.9997, 'n_attacks': 5},
    'Fashion-Medium': {'base_acc': 0.8778, 'train_acc': 0.9760, 'n_attacks': 2},
    'Fashion-Hard':   {'base_acc': 0.9803, 'train_acc': 0.9984, 'n_attacks': 2},
}
