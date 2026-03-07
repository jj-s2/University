import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class CustomCNN(BaseFeaturesExtractor):
    """
    自定义CNN特征提取器，用于处理微电网环境的观测空间
    
    观测空间结构 (78维):
    - 当前时刻特征 (6维): [t/24, WT_norm, PV_norm, Load_norm, SOC_norm, DG_prev_norm]
    - 未来24时刻预测 (72维): WT(24) + PV(24) + Load(24)
    
    处理方式:
    - 当前特征 → MLP处理
    - 未来预测 → 1D-CNN处理 (reshape为 [batch, 3, 24])
    """
    
    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)
        
        # 当前时刻特征处理 (6维)
        self.current_feature_extractor = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU()
        )
        
        # 未来预测特征处理 (72维 → reshape为 [batch, 3, 24])
        self.future_cnn = nn.Sequential(
            nn.Conv1d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(32, 128),
            nn.ReLU()
        )
        
        # 融合层: 64 (当前) + 128 (未来) = 192 → features_dim
        self.fusion_layer = nn.Sequential(
            nn.Linear(192, features_dim),
            nn.ReLU()
        )

    def forward(self, observations):
        """
        参数:
            observations: (batch, 78) 的张量
        返回:
            features: (batch, features_dim) 的特征向量
        """
        batch_size = observations.shape[0]
        
        # 分离当前特征和未来预测
        current_features = observations[:, :6]  # (batch, 6)
        future_predictions = observations[:, 6:]  # (batch, 72)
        
        # 处理当前特征
        current_encoded = self.current_feature_extractor(current_features)  # (batch, 64)
        
        # 处理未来预测 (reshape为 [batch, 3, 24])
        future_reshaped = future_predictions.view(batch_size, 3, 24)  # (batch, 3, 24)
        future_encoded = self.future_cnn(future_reshaped)  # (batch, 128)
        
        # 融合特征
        combined = torch.cat([current_encoded, future_encoded], dim=1)  # (batch, 192)
        features = self.fusion_layer(combined)  # (batch, features_dim)
        
        return features


class CNNFeatureExtractor(nn.Module):
    """
    独立的CNN特征提取器（用于自定义PPO实现）
    """
    
    def __init__(self, input_channels=3, seq_len=24, output_dim=64):
        super().__init__()
        self.conv1 = nn.Conv1d(input_channels, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, output_dim)

    def forward(self, x):
        """
        参数:
            x: (batch, input_channels, seq_len)
        返回:
            features: (batch, output_dim)
        """
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))
        x = self.pool(x).squeeze(-1)
        return self.fc(x)
