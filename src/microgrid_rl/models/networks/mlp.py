import torch.nn as nn
import torch

class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_sizes=(64,64), activation=nn.ReLU):
        super().__init__()
        sizes = [input_dim] + list(hidden_sizes) + [output_dim]
        layers = []
        for i in range(len(sizes)-2):
            layers.append(nn.Linear(sizes[i], sizes[i+1]))
            layers.append(activation())
        layers.append(nn.Linear(sizes[-2], sizes[-1]))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        if isinstance(x, torch.Tensor):
            return self.net(x)
        else:
            x = torch.tensor(x, dtype=torch.float32)
            return self.net(x)
