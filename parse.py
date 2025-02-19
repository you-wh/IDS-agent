import argparse
import os
import random

import numpy as np

from utils import read_yaml


def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/base_config.yaml', dest='config')
    parser.add_argument('--dataset', default='ACI-IoT-2023.csv', dest='dataset')
    args = parser.parse_args()

    return args


def load_cfg(base_cfg):
    cfg = read_yaml(base_cfg)
    cfg['prompts-description'] = read_yaml(cfg['prompts-description'])
    cfg['long-term-memory-base'] = os.path.join(cfg['data-dir'], 'long_term_memory_base')
    cfg['external-knowledge-base'] = os.path.join(cfg['data-dir'], 'external_knowledge_base')
    return cfg


def update_base_config(cfg, base_config):
    assert os.path.exists(base_config)

    cfg.update(read_yaml(base_config))
    return cfg


def seed_torch(seed=1029):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)  # 为了禁止hash随机化，使得实验可复现
    np.random.seed(seed)
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
#     torch.backends.cudnn.benchmark = False
#     torch.backends.cudnn.deterministic = True
