import torch

def get_device():
    """
    Returns the most optimal device (CUDA, then CPU).
    Ensures system works on both local machines and cloud GPU environments.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def is_cuda_available():
    return torch.cuda.is_available()
