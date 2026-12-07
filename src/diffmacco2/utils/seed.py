import random


def seed_all(seed, cuda=False):
    import torch
    random.seed(seed)
    # CPU generator only: local tests do not query or initialize CUDA.
    torch.random.default_generator.manual_seed(seed)
    if cuda:
        torch.cuda.manual_seed_all(seed)
