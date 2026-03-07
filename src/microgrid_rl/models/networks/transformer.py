
import torch
import torch.nn as nn

class TransformerFeatureExtractor(nn.Module):
    def __init__(self, feat_dim=3, d_model=64, nhead=4, num_layers=3, output_dim=64):
        super().__init__()
        self.input_proj = nn.Linear(feat_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc_out = nn.Linear(d_model, output_dim)

    def forward(self, x):
        # x: (batch, 78) -> (batch, 24, 3)
        x = x.view(-1, 24, 3)
        x = self.input_proj(x)  # (batch, 24, d_model)
        x = self.transformer(x)  # (batch, 24, d_model)
        # 取全局平均池化或CLS token
        x = x.mean(dim=1)       # (batch, d_model)
        return self.fc_out(x)