"""
LSTM气候预测模型
使用PyTorch实现多层LSTM网络进行多步时间序列预测
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class AttentionMechanism(nn.Module):
    """
    注意力机制
    用于增强LSTM对重要时间步的关注
    """
    
    def __init__(self, hidden_dim: int):
        super(AttentionMechanism, self).__init__()
        self.hidden_dim = hidden_dim
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, lstm_output: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            lstm_output: (batch_size, seq_len, hidden_dim)
        Returns:
            context: (batch_size, hidden_dim) - 加权上下文向量
            attention_weights: (batch_size, seq_len) - 注意力权重
        """
        # 计算注意力分数
        attention_scores = self.attention(lstm_output).squeeze(-1)  # (batch_size, seq_len)
        attention_weights = F.softmax(attention_scores, dim=1)  # (batch_size, seq_len)
        
        # 计算加权上下文
        context = torch.bmm(
            attention_weights.unsqueeze(1),  # (batch_size, 1, seq_len)
            lstm_output  # (batch_size, seq_len, hidden_dim)
        ).squeeze(1)  # (batch_size, hidden_dim)
        
        return context, attention_weights


class LSTMClimateModel(nn.Module):
    """
    LSTM气候预测模型
    
    架构:
    - 多层LSTM编码器
    - 注意力机制（可选）
    - 全连接解码器
    - 多步预测输出
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        output_dim: int = 7,
        prediction_horizon: int = 24,
        dropout: float = 0.2,
        bidirectional: bool = False,
        use_attention: bool = True,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        初始化LSTM气候预测模型
        
        Args:
            input_dim: 输入特征维度
            hidden_dim: LSTM隐藏层维度
            num_layers: LSTM层数
            output_dim: 输出目标维度
            prediction_horizon: 预测时间步长
            dropout: Dropout比率
            bidirectional: 是否使用双向LSTM
            use_attention: 是否使用注意力机制
            device: 计算设备
        """
        super(LSTMClimateModel, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim
        self.prediction_horizon = prediction_horizon
        self.bidirectional = bidirectional
        self.use_attention = use_attention
        self.device = device
        
        # 计算实际的隐藏维度（双向LSTM需要乘以2）
        self.directions = 2 if bidirectional else 1
        self.actual_hidden_dim = hidden_dim * self.directions
        
        # LSTM编码器
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # 注意力机制
        if use_attention:
            self.attention = AttentionMechanism(self.actual_hidden_dim)
        
        # 全连接层 - 解码器
        # 输入: LSTM输出 + 注意力上下文
        decoder_input_dim = self.actual_hidden_dim
        
        self.decoder = nn.Sequential(
            nn.Linear(decoder_input_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim * prediction_horizon)
        )
        
        # 初始化权重
        self._init_weights()
        
        # 移动到设备
        self.to(device)
    
    def _init_weights(self):
        """初始化网络权重"""
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        
        for module in self.decoder:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        前向传播
        
        Args:
            x: 输入序列 (batch_size, seq_len, input_dim)
            
        Returns:
            predictions: 预测结果 (batch_size, prediction_horizon, output_dim)
            attention_weights: 注意力权重（如果启用）
        """
        batch_size = x.size(0)
        
        # LSTM编码
        lstm_output, (hidden, cell) = self.lstm(x)
        # lstm_output: (batch_size, seq_len, actual_hidden_dim)
        # hidden: (num_layers * directions, batch_size, hidden_dim)
        
        # 应用注意力机制
        if self.use_attention:
            context, attention_weights = self.attention(lstm_output)
            # context: (batch_size, actual_hidden_dim)
        else:
            # 使用最后一个时间步的隐藏状态
            if self.bidirectional:
                # 拼接前向和后向的最后隐藏状态
                context = torch.cat([
                    hidden[-2],  # 前向最后层
                    hidden[-1]   # 后向最后层
                ], dim=1)
            else:
                context = hidden[-1]  # (batch_size, actual_hidden_dim)
            attention_weights = None
        
        # 解码预测
        output = self.decoder(context)  # (batch_size, output_dim * prediction_horizon)
        
        # 重塑为 (batch_size, prediction_horizon, output_dim)
        predictions = output.view(batch_size, self.prediction_horizon, self.output_dim)
        
        return predictions, attention_weights
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        预测接口（无梯度）
        
        Args:
            x: 输入序列 (batch_size, seq_len, input_dim) 或 (seq_len, input_dim)
            
        Returns:
            predictions: 预测结果 (batch_size, prediction_horizon, output_dim)
        """
        # 处理单样本输入
        if x.dim() == 2:
            x = x.unsqueeze(0)
        
        self.eval()
        with torch.no_grad():
            x = x.to(self.device)
            predictions, _ = self.forward(x)
        
        return predictions.cpu()


class LSTMClimateModelSeq2Seq(nn.Module):
    """
    Sequence-to-Sequence LSTM模型
    使用编码器-解码器架构进行多步预测
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        output_dim: int = 7,
        prediction_horizon: int = 24,
        dropout: float = 0.2,
        teacher_forcing_ratio: float = 0.5,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        super(LSTMClimateModelSeq2Seq, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim
        self.prediction_horizon = prediction_horizon
        self.teacher_forcing_ratio = teacher_forcing_ratio
        self.device = device
        
        # 编码器
        self.encoder_lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 解码器
        self.decoder_lstm = nn.LSTM(
            input_size=output_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 输出层
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
        # 初始输入（全零）
        self.start_token = nn.Parameter(torch.zeros(1, 1, output_dim))
        
        self.to(device)
    
    def forward(self, x: torch.Tensor, y_true: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入序列 (batch_size, seq_len, input_dim)
            y_true: 真实目标序列（用于teacher forcing）(batch_size, prediction_horizon, output_dim)
            
        Returns:
            predictions: 预测结果 (batch_size, prediction_horizon, output_dim)
        """
        batch_size = x.size(0)
        
        # 编码
        _, (hidden, cell) = self.encoder_lstm(x)
        
        # 解码
        predictions = []
        decoder_input = self.start_token.expand(batch_size, 1, -1)
        
        for t in range(self.prediction_horizon):
            # 解码一步
            decoder_output, (hidden, cell) = self.decoder_lstm(decoder_input, (hidden, cell))
            prediction = self.output_layer(decoder_output)  # (batch_size, 1, output_dim)
            predictions.append(prediction)
            
            # Teacher forcing
            if y_true is not None and torch.rand(1).item() < self.teacher_forcing_ratio:
                decoder_input = y_true[:, t:t+1, :]
            else:
                decoder_input = prediction
        
        predictions = torch.cat(predictions, dim=1)  # (batch_size, prediction_horizon, output_dim)
        return predictions
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """预测接口"""
        if x.dim() == 2:
            x = x.unsqueeze(0)
        
        self.eval()
        with torch.no_grad():
            x = x.to(self.device)
            predictions = self.forward(x)
        
        return predictions.cpu()


def create_lstm_model(
    input_dim: int,
    output_dim: int,
    model_type: str = 'attention',
    **kwargs
) -> nn.Module:
    """
    工厂函数：创建LSTM模型
    
    Args:
        input_dim: 输入维度
        output_dim: 输出维度
        model_type: 模型类型 ('attention' 或 'seq2seq')
        **kwargs: 其他模型参数
        
    Returns:
        model: LSTM模型实例
    """
    if model_type == 'attention':
        return LSTMClimateModel(input_dim=input_dim, output_dim=output_dim, **kwargs)
    elif model_type == 'seq2seq':
        return LSTMClimateModelSeq2Seq(input_dim=input_dim, output_dim=output_dim, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
