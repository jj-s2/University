
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.base_model import BaseModel
from models.networks.cnn import CNNFeatureExtractor
from models.networks.mlp import MLP
import numpy as np

class PPOAgent(BaseModel):
    def __init__(self, config):
        super().__init__(config)
        self.input_channel = config['input_channel']
        self.seq_len = config['seq_len']
        self.feature_dim = config['feature_dim']
        self.cnn = CNNFeatureExtractor(self.input_channel, self.seq_len, self.feature_dim)