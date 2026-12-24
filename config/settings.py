import torch


class LLMConfig:
    # Paths
    DATASET_PATH: str = "data/input.txt"
    WEIGHTS_PATH: str = "weights/custom_gpt_model.pt"

    # Model hyperparameters
    BATCH_SIZE: int = 64
    BLOCK_SIZE: int = 64
    N_EMBD: int = 128
    N_HEAD: int = 4
    N_LAYER: int = 4

    # Training hyperparameters
    MAX_ITERS: int = 5000
    LEARNING_RATE: float = 3e-4
    EVAL_INTERVAL: int = 500
    EVAL_ITERS: int = 50

    # Hardware
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"


settings = LLMConfig()