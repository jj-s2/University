"""
可靠的LSTM模型加载机制
包含完整性校验和错误处理
"""

import os
import json
import hashlib
import torch
import numpy as np
from typing import Dict, Optional, Tuple, Any
from pathlib import Path


class ModelLoadError(Exception):
    """模型加载错误"""
    pass


class ModelIntegrityError(Exception):
    """模型完整性错误"""
    pass


def calculate_file_hash(filepath: str, algorithm: str = 'md5') -> str:
    """
    计算文件哈希值
    
    Args:
        filepath: 文件路径
        algorithm: 哈希算法 ('md5', 'sha256')
        
    Returns:
        hash_value: 哈希值字符串
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"文件不存在: {filepath}")
    
    hash_obj = hashlib.md5() if algorithm == 'md5' else hashlib.sha256()
    
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_obj.update(chunk)
    
    return hash_obj.hexdigest()


def verify_model_integrity(
    model_path: str,
    expected_hash: Optional[str] = None,
    check_file_size: bool = True
) -> Dict[str, Any]:
    """
    验证模型文件的完整性
    
    Args:
        model_path: 模型文件路径
        expected_hash: 预期的哈希值（可选）
        check_file_size: 是否检查文件大小
        
    Returns:
        verification_result: 验证结果字典
        
    Raises:
        ModelIntegrityError: 完整性验证失败
    """
    result = {
        'valid': False,
        'exists': False,
        'readable': False,
        'hash_match': None,
        'file_size': 0,
        'errors': []
    }
    
    # 1. 检查文件是否存在
    if not os.path.exists(model_path):
        result['errors'].append(f"模型文件不存在: {model_path}")
        raise ModelIntegrityError(f"模型文件不存在: {model_path}")
    
    result['exists'] = True
    
    # 2. 检查文件大小
    if check_file_size:
        file_size = os.path.getsize(model_path)
        result['file_size'] = file_size
        
        # 模型文件应该大于1KB
        if file_size < 1024:
            result['errors'].append(f"模型文件过小: {file_size} bytes")
            raise ModelIntegrityError(f"模型文件可能损坏: 大小异常 ({file_size} bytes)")
    
    # 3. 检查文件是否可读
    try:
        with open(model_path, 'rb') as f:
            _ = f.read(1024)  # 尝试读取前1KB
        result['readable'] = True
    except Exception as e:
        result['errors'].append(f"文件无法读取: {e}")
        raise ModelIntegrityError(f"模型文件无法读取: {e}")
    
    # 4. 计算并验证哈希值
    try:
        actual_hash = calculate_file_hash(model_path, 'md5')
        result['hash'] = actual_hash
        
        if expected_hash is not None:
            result['hash_match'] = (actual_hash == expected_hash)
            if not result['hash_match']:
                result['errors'].append(f"哈希值不匹配: 预期 {expected_hash}, 实际 {actual_hash}")
                raise ModelIntegrityError("模型文件哈希值不匹配，可能已被修改")
    except Exception as e:
        result['errors'].append(f"哈希计算失败: {e}")
    
    # 5. 尝试加载模型验证结构
    try:
        checkpoint = torch.load(model_path, map_location='cpu')
        
        # 检查必要的键
        required_keys = ['model_state_dict', 'model_config']
        missing_keys = [key for key in required_keys if key not in checkpoint]
        
        if missing_keys:
            result['errors'].append(f"缺少必要的键: {missing_keys}")
            raise ModelIntegrityError(f"模型文件结构不完整，缺少: {missing_keys}")
        
        # 检查模型配置
        config = checkpoint['model_config']
        required_config_keys = ['input_dim', 'output_dim', 'prediction_horizon']
        missing_config = [key for key in required_config_keys if key not in config]
        
        if missing_config:
            result['errors'].append(f"配置缺少必要参数: {missing_config}")
            raise ModelIntegrityError(f"模型配置不完整，缺少: {missing_config}")
        
        result['checkpoint_keys'] = list(checkpoint.keys())
        result['model_config'] = config
        
    except torch.serialization.pickle.UnpicklingError as e:
        result['errors'].append(f"模型文件损坏: {e}")
        raise ModelIntegrityError(f"模型文件已损坏，无法加载: {e}")
    except Exception as e:
        result['errors'].append(f"模型验证失败: {e}")
        raise ModelIntegrityError(f"模型验证失败: {e}")
    
    result['valid'] = True
    return result


class ModelLoader:
    """
    可靠的模型加载器
    
    功能:
    - 自动发现可用模型
    - 完整性校验
    - 版本管理
    - 回退机制
    """
    
    def __init__(
        self,
        models_dir: str = './climate_models',
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        初始化模型加载器
        
        Args:
            models_dir: 模型目录
            device: 计算设备
        """
        self.models_dir = Path(models_dir)
        self.device = device
        self.loaded_models = {}
        
    def discover_models(self) -> Dict[str, Dict]:
        """
        自动发现可用的模型
        
        Returns:
            models: 发现的模型字典 {model_id: model_info}
        """
        models = {}
        
        if not self.models_dir.exists():
            return models
        
        # 遍历模型目录
        for model_dir in self.models_dir.iterdir():
            if not model_dir.is_dir():
                continue
            
            model_id = model_dir.name
            model_info = {
                'id': model_id,
                'path': str(model_dir),
                'files': {},
                'valid': False
            }
            
            # 检查模型文件
            model_file = model_dir / 'best_model.pth'
            if model_file.exists():
                model_info['files']['model'] = str(model_file)
                model_info['model_size'] = os.path.getsize(model_file)
            
            # 检查归一化器
            scaler_file = model_dir / 'scalers.pkl'
            if scaler_file.exists():
                model_info['files']['scaler'] = str(scaler_file)
            
            # 检查配置文件
            config_file = model_dir / 'model_config.json'
            if config_file.exists():
                try:
                    with open(config_file, 'r') as f:
                        model_info['config'] = json.load(f)
                except:
                    pass
            
            # 验证模型完整性
            if 'model' in model_info['files']:
                try:
                    verification = verify_model_integrity(model_info['files']['model'])
                    model_info['valid'] = verification['valid']
                    model_info['verification'] = verification
                except ModelIntegrityError as e:
                    model_info['valid'] = False
                    model_info['error'] = str(e)
            
            models[model_id] = model_info
        
        return models
    
    def load_model(
        self,
        model_path: Optional[str] = None,
        model_id: Optional[str] = None,
        verify_integrity: bool = True
    ) -> Tuple[torch.nn.Module, Dict]:
        """
        加载模型
        
        Args:
            model_path: 模型文件路径（优先）
            model_id: 模型ID（如果未提供路径）
            verify_integrity: 是否验证完整性
            
        Returns:
            model: 加载的模型
            config: 模型配置
            
        Raises:
            ModelLoadError: 加载失败
        """
        # 确定模型路径
        if model_path is None:
            if model_id is None:
                # 自动选择最佳模型
                models = self.discover_models()
                valid_models = {k: v for k, v in models.items() if v.get('valid', False)}
                
                if not valid_models:
                    raise ModelLoadError("未找到有效的模型")
                
                # 选择最新的有效模型
                model_id = max(valid_models.keys())
                model_path = valid_models[model_id]['files']['model']
                print(f"自动选择模型: {model_id}")
            else:
                model_path = str(self.models_dir / model_id / 'best_model.pth')
        
        # 验证完整性
        if verify_integrity:
            try:
                verification = verify_model_integrity(model_path)
                print(f"模型完整性验证通过: {model_path}")
            except ModelIntegrityError as e:
                raise ModelLoadError(f"模型完整性验证失败: {e}")
        
        # 加载模型
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            
            config = checkpoint['model_config']
            
            # 动态导入模型类
            from .lstm_model import create_lstm_model
            
            model = create_lstm_model(
                input_dim=config['input_dim'],
                output_dim=config['output_dim'],
                model_type='attention',
                hidden_dim=config.get('hidden_dim', 128),
                num_layers=config.get('num_layers', 2),
                prediction_horizon=config['prediction_horizon'],
                device=self.device
            )
            
            model.load_state_dict(checkpoint['model_state_dict'])
            model.eval()
            
            # 缓存加载的模型
            self.loaded_models[model_path] = {
                'model': model,
                'config': config,
                'checkpoint': checkpoint
            }
            
            print(f"模型加载成功: {model_path}")
            print(f"  输入维度: {config['input_dim']}")
            print(f"  输出维度: {config['output_dim']}")
            print(f"  预测步长: {config['prediction_horizon']}")
            
            return model, config
            
        except Exception as e:
            raise ModelLoadError(f"模型加载失败: {e}")
    
    def load_scaler(self, scaler_path: str) -> Dict:
        """
        加载归一化器
        
        Args:
            scaler_path: 归一化器文件路径
            
        Returns:
            scalers: 归一化器字典
        """
        import joblib
        
        if not os.path.exists(scaler_path):
            raise ModelLoadError(f"归一化器文件不存在: {scaler_path}")
        
        try:
            data = joblib.load(scaler_path)
            
            required_keys = ['feature_scaler', 'target_scaler', 'feature_columns', 'target_columns']
            missing = [key for key in required_keys if key not in data]
            
            if missing:
                raise ModelLoadError(f"归一化器缺少必要的键: {missing}")
            
            print(f"归一化器加载成功: {scaler_path}")
            print(f"  特征数: {len(data['feature_columns'])}")
            print(f"  目标数: {len(data['target_columns'])}")
            
            return data
            
        except Exception as e:
            raise ModelLoadError(f"归一化器加载失败: {e}")
    
    def get_model_info(self, model_path: str) -> Dict:
        """
        获取模型信息（不加载）
        
        Args:
            model_path: 模型文件路径
            
        Returns:
            info: 模型信息字典
        """
        info = {
            'path': model_path,
            'exists': os.path.exists(model_path),
            'size': 0,
            'valid': False
        }
        
        if info['exists']:
            info['size'] = os.path.getsize(model_path)
            
            try:
                verification = verify_model_integrity(model_path)
                info['valid'] = verification['valid']
                info['config'] = verification.get('model_config', {})
            except Exception as e:
                info['error'] = str(e)
        
        return info


def quick_load_model(
    model_path: Optional[str] = None,
    scaler_path: Optional[str] = None,
    models_dir: str = './climate_models',
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
) -> Tuple[torch.nn.Module, Dict, Dict]:
    """
    快速加载模型和归一化器
    
    Args:
        model_path: 模型文件路径（可选，自动发现）
        scaler_path: 归一化器路径（可选，自动发现）
        models_dir: 模型目录
        device: 计算设备
        
    Returns:
        model: 加载的模型
        config: 模型配置
        scalers: 归一化器字典
    """
    loader = ModelLoader(models_dir=models_dir, device=device)
    
    # 加载模型
    model, config = loader.load_model(model_path=model_path)
    
    # 自动发现归一化器路径
    if scaler_path is None and model_path is not None:
        scaler_path = os.path.join(os.path.dirname(model_path), 'scalers.pkl')
    
    # 加载归一化器
    if scaler_path and os.path.exists(scaler_path):
        scalers = loader.load_scaler(scaler_path)
    else:
        scalers = {}
        print(f"警告: 未找到归一化器: {scaler_path}")
    
    return model, config, scalers
