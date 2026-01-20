import torch

class Config:
    MAX_LEN = 50
    MIN_LEN = 5
    HIDDEN_SIZE = 64
    NUM_BLOCKS = 2
    NUM_HEADS = 2
    DROPOUT_RATE = 0.2
    BATCH_SIZE = 128
    LEARNING_RATE = 0.001
    EPOCHS = 10
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

config = Config()