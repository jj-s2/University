"""
日志工具模块

提供wandb和tensorboard的集成支持
"""

import os
from typing import Dict, Any, Optional
import json


class Logger:
    """统一的日志记录器，支持wandb和tensorboard"""
    
    def __init__(
        self,
        project_name: str = "microgrid-rl",
        run_name: Optional[str] = None,
        use_wandb: bool = False,
        use_tensorboard: bool = True,
        tensorboard_log: str = "./logs/",
        config: Optional[Dict[str, Any]] = None
    ):
        """
        初始化日志记录器
        
        参数:
            project_name: 项目名称
            run_name: 运行名称
            use_wandb: 是否使用wandb
            use_tensorboard: 是否使用tensorboard
            tensorboard_log: tensorboard日志目录
            config: 配置字典
        """
        self.project_name = project_name
        self.run_name = run_name
        self.use_wandb = use_wandb
        self.use_tensorboard = use_tensorboard
        self.config = config or {}
        
        self.wandb_run = None
        self.tb_writer = None
        
        # 初始化wandb
        if self.use_wandb:
            try:
                import wandb
                self.wandb_run = wandb.init(
                    project=project_name,
                    name=run_name,
                    config=config,
                    reinit=True
                )
                print(f"Wandb已初始化: {project_name}/{run_name}")
            except ImportError:
                print("警告: wandb未安装，跳过wandb日志记录")
                self.use_wandb = False
        
        # 初始化tensorboard
        if self.use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb_writer = SummaryWriter(log_dir=tensorboard_log)
                print(f"Tensorboard已初始化: {tensorboard_log}")
            except ImportError:
                print("警告: tensorboard未安装，跳过tensorboard日志记录")
                self.use_tensorboard = False
    
    def log_scalar(self, tag: str, value: float, step: int):
        """记录标量值"""
        if self.use_wandb and self.wandb_run:
            import wandb
            wandb.log({tag: value}, step=step)
        
        if self.tb_writer:
            self.tb_writer.add_scalar(tag, value, step)
    
    def log_scalars(self, scalars: Dict[str, float], step: int):
        """批量记录标量值"""
        for tag, value in scalars.items():
            self.log_scalar(tag, value, step)
    
    def log_histogram(self, tag: str, values, step: int):
        """记录直方图"""
        if self.use_wandb and self.wandb_run:
            import wandb
            wandb.log({tag: wandb.Histogram(values)}, step=step)
        
        if self.tb_writer:
            self.tb_writer.add_histogram(tag, values, step)
    
    def log_image(self, tag: str, image, step: int):
        """记录图像"""
        if self.use_wandb and self.wandb_run:
            import wandb
            wandb.log({tag: wandb.Image(image)}, step=step)
        
        if self.tb_writer:
            self.tb_writer.add_image(tag, image, step)
    
    def log_config(self, config: Dict[str, Any]):
        """记录配置"""
        if self.use_wandb and self.wandb_run:
            import wandb
            wandb.config.update(config)
        
        # 保存到本地文件
        config_path = os.path.join(self.tb_writer.log_dir if self.tb_writer else "./logs", "config.json")
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
    
    def log_artifact(self, artifact_path: str, artifact_type: str = "model"):
        """记录模型或其他文件为artifact"""
        if self.use_wandb and self.wandb_run:
            import wandb
            artifact = wandb.Artifact(name=os.path.basename(artifact_path), type=artifact_type)
            artifact.add_file(artifact_path)
            self.wandb_run.log_artifact(artifact)
    
    def close(self):
        """关闭日志记录器"""
        if self.wandb_run:
            self.wandb_run.finish()
        
        if self.tb_writer:
            self.tb_writer.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class TrainingCallback:
    """
    自定义训练回调，用于记录训练过程中的指标
    
    可与Stable-Baselines3的回调机制集成
    """
    
    def __init__(self, logger: Logger, log_interval: int = 100):
        self.logger = logger
        self.log_interval = log_interval
        self.step_count = 0
    
    def on_step(self, locals_dict: Dict, globals_dict: Dict):
        """
        每步调用的回调函数
        
        参数:
            locals_dict: 本地变量字典
            globals_dict: 全局变量字典
        """
        self.step_count += 1
        
        if self.step_count % self.log_interval == 0:
            # 记录训练指标
            if 'self' in locals_dict:
                model = locals_dict['self']
                
                # 记录学习率
                if hasattr(model, 'learning_rate'):
                    lr = model.learning_rate if isinstance(model.learning_rate, float) else model.learning_rate(1)
                    self.logger.log_scalar("train/learning_rate", lr, self.step_count)
                
                # 记录其他指标...
    
    def on_rollout_end(self, locals_dict: Dict, globals_dict: Dict):
        """Rollout结束时的回调"""
        if 'self' in locals_dict:
            model = locals_dict['self']
            
            # 记录rollout指标
            if hasattr(model, 'logger') and model.logger is not None:
                for key, value in model.logger.name_to_value.items():
                    if isinstance(value, (int, float)):
                        self.logger.log_scalar(f"rollout/{key}", value, self.step_count)


def setup_logger_from_config(config_path: str) -> Logger:
    """
    从配置文件创建日志记录器
    
    参数:
        config_path: 配置文件路径
        
    返回:
        Logger实例
    """
    from .config import load_config
    
    config = load_config(config_path)
    
    logging_config = config.get("logging", {})
    
    return Logger(
        project_name=logging_config.get("project_name", "microgrid-rl"),
        run_name=logging_config.get("run_name"),
        use_wandb=logging_config.get("use_wandb", False),
        use_tensorboard=logging_config.get("use_tensorboard", True),
        tensorboard_log=logging_config.get("tensorboard_log", "./logs/"),
        config=config.to_dict()
    )
