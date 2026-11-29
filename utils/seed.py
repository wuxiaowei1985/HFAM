import os
import random
import numpy as np
import torch

def seed_everything(seed = 42):
    """
    固定所有随机种子，保证实验可复现
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    deterministic = os.environ.get("CUDNN_DETERMINISTIC", "0") == "1"
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic