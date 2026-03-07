import yaml
import os
from typing import Dict, Any


class Config:
    """配置管理类，支持字典和属性访问"""
    
    def __init__(self, config_dict: Dict[str, Any]):
        self._config = config_dict
        
    def __getitem__(self, key):
        return self._config[key]
    
    def __setitem__(self, key, value):
        self._config[key] = value
    
    def get(self, key, default=None):
        """获取配置项，支持嵌套访问（如 'algorithm.learning_rate'）"""
        keys = key.split('.')
        value = self._config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value
    
    def set(self, key, value):
        """设置配置项，支持嵌套访问"""
        keys = key.split('.')
        config = self._config
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        config[keys[-1]] = value
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return self._config.copy()
    
    def update(self, updates: Dict[str, Any]):
        """批量更新配置"""
        self._config.update(updates)
    
    def __repr__(self):
        return f"Config({self._config})"


def load_config(config_path: str) -> Config:
    """
    从YAML文件加载配置
    
    参数:
        config_path: 配置文件路径
        
    返回:
        Config对象
        
    示例:
        >>> config = load_config("configs/ppo_config.yaml")
        >>> learning_rate = config.get("algorithm.learning_rate")
        >>> print(config.to_dict())
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)
    
    return Config(config_dict)


def save_config(config: Config, save_path: str):
    """
    保存配置到YAML文件
    
    参数:
        config: Config对象
        save_path: 保存路径
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    with open(save_path, 'w', encoding='utf-8') as f:
        yaml.dump(config.to_dict(), f, default_flow_style=False, allow_unicode=True)


def merge_configs(base_config: Config, override_config: Dict[str, Any]) -> Config:
    """
    合并配置，override_config中的值会覆盖base_config
    
    参数:
        base_config: 基础配置
        override_config: 覆盖配置
        
    返回:
        合并后的新Config对象
    """
    merged = base_config.to_dict()
    
    def deep_update(d, u):
        for k, v in u.items():
            if isinstance(v, dict) and k in d and isinstance(d[k], dict):
                d[k] = deep_update(d[k], v)
            else:
                d[k] = v
        return d
    
    merged = deep_update(merged, override_config)
    return Config(merged)
