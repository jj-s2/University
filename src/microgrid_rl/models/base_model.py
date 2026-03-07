import abc
from typing import Dict, Any, Optional, Tuple
import torch
import torch.nn as nn

class BaseModel(nn.Module, abc.ABC):
    """所有模型的基类"""
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self._init_layers()
        
    @abc.abstractmethod
    def _init_layers(self):
        """初始化网络层 - 子类必须实现"""
        pass
    
    @abc.abstractmethod
    def forward(self, x, **kwargs):
        """前向传播 - 子类必须实现"""
        pass
    
    def get_optimizer(self, lr: float):
        """创建优化器"""
        optimizer_type = self.config.get('optimizer', 'adam')
        
        if optimizer_type.lower() == 'adam':
            optimizer = torch.optim.Adam(
                self.parameters(),
                lr=lr,
                betas=(0.9, 0.999),
                weight_decay=self.config.get('weight_decay', 0.0)
            )
        elif optimizer_type.lower() == 'sgd':
            optimizer = torch.optim.SGD(
                self.parameters(),
                lr=lr,
                momentum=0.9,
                weight_decay=self.config.get('weight_decay', 0.0)
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")
        
        return optimizer
    
    def get_scheduler(self, optimizer, total_steps: int):
        """创建学习率调度器"""
        scheduler_type = self.config.get('scheduler', 'cosine')
        
        if scheduler_type == 'cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=total_steps
            )
        elif scheduler_type == 'step':
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=self.config.get('step_size', 30),
                gamma=self.config.get('gamma', 0.1)
            )
        elif scheduler_type == 'plateau':
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',
                patience=self.config.get('patience', 10),
                factor=0.5
            )
        else:
            scheduler = None
            
        return scheduler
    
    def save(self, path: str,
             optimizer: Optional[torch.optim.Optimizer] = None,
             scheduler: Optional[Any] = None,
             epoch: Optional[int] = None,
             best_loss: Optional[float] = None):
        """保存模型。可选传入 optimizer/scheduler 实例以保存它们的 state_dict。
        若未传入，会尝试从 self.optimizer_state_dict / self.epoch / self.best_loss 读取。"""
        data = {
            'model_state_dict': self.state_dict(),
            'config': self.config,
            'optimizer_state_dict': None,
            'scheduler_state_dict': None,
            'epoch': getattr(self, 'epoch', 0),
            'loss': getattr(self, 'best_loss', float('inf'))
        }

        if optimizer is not None:
            data['optimizer_state_dict'] = optimizer.state_dict()
        else:
            # 向后兼容：如果用户之前把 optimizer_state_dict 保存在 model 上
            data['optimizer_state_dict'] = getattr(self, 'optimizer_state_dict', None)

        if scheduler is not None and hasattr(scheduler, 'state_dict'):
            # 某些 scheduler（如 ReduceLROnPlateau）有 state_dict
            data['scheduler_state_dict'] = scheduler.state_dict()
        else:
            data['scheduler_state_dict'] = getattr(self, 'scheduler_state_dict', None)

        if epoch is not None:
            data['epoch'] = epoch
        if best_loss is not None:
            data['loss'] = best_loss

        torch.save(data, path)
        
    @classmethod
    def load(cls, path: str, device='cpu',
             optimizer: Optional[torch.optim.Optimizer] = None,
             scheduler: Optional[Any] = None):
        """加载模型。可选传入 optimizer/scheduler 实例以将 checkpoint 中的 state_dict 恢复到这些实例上。
        返回已加载的 model（不会返回 optimizer/scheduler，调用方应保留它们的引用）。"""
        checkpoint = torch.load(path, map_location=device)
        model = cls(checkpoint['config'])
        model.load_state_dict(checkpoint['model_state_dict'])

        # 恢复 epoch / best_loss 到 model 属性，便于训练脚本继续使用
        model.epoch = checkpoint.get('epoch', 0)
        model.best_loss = checkpoint.get('loss', float('inf'))

        # 可选地恢复 optimizer / scheduler 状态到外部实例
        opt_sd = checkpoint.get('optimizer_state_dict', None)
        if optimizer is not None and opt_sd is not None:
            optimizer.load_state_dict(opt_sd)
            # 也把它保存在 model 上供记录/检查
            model.optimizer_state_dict = opt_sd

        sch_sd = checkpoint.get('scheduler_state_dict', None)
        if scheduler is not None and sch_sd is not None and hasattr(scheduler, 'load_state_dict'):
            scheduler.load_state_dict(sch_sd)
            model.scheduler_state_dict = sch_sd

        return model
    
    def count_parameters(self):
        """计算可训练参数数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)