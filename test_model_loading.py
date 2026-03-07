"""
测试模型加载机制
验证模型完整性校验和推理功能
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from lstm_climate_predictor.model_loader import (
    ModelLoader, 
    verify_model_integrity, 
    quick_load_model,
    ModelLoadError,
    ModelIntegrityError
)
from lstm_climate_predictor.predictor import ClimatePredictor, load_trained_predictor


def test_model_discovery():
    """测试模型自动发现"""
    print(f"\n{'='*70}")
    print("测试 1: 模型自动发现")
    print(f"{'='*70}\n")
    
    loader = ModelLoader()
    models = loader.discover_models()
    
    print(f"发现 {len(models)} 个模型:")
    for model_id, info in models.items():
        print(f"\n  模型ID: {model_id}")
        print(f"    路径: {info['path']}")
        print(f"    有效: {info['valid']}")
        if 'model_size' in info:
            print(f"    大小: {info['model_size'] / 1024:.1f} KB")
        if 'error' in info:
            print(f"    错误: {info['error']}")
    
    return models


def test_model_integrity_verification():
    """测试模型完整性验证"""
    print(f"\n{'='*70}")
    print("测试 2: 模型完整性验证")
    print(f"{'='*70}\n")
    
    model_path = './climate_models/lstm_optimized_20260304_020433/best_model.pth'
    
    try:
        result = verify_model_integrity(model_path)
        print(f"✓ 完整性验证通过")
        print(f"  文件存在: {result['exists']}")
        print(f"  文件可读: {result['readable']}")
        print(f"  文件大小: {result['file_size'] / 1024:.1f} KB")
        print(f"  MD5哈希: {result['hash']}")
        print(f"  配置信息:")
        config = result.get('model_config', {})
        for key, value in config.items():
            print(f"    {key}: {value}")
        return True
    except ModelIntegrityError as e:
        print(f"✗ 完整性验证失败: {e}")
        return False


def test_model_loading():
    """测试模型加载"""
    print(f"\n{'='*70}")
    print("测试 3: 模型加载")
    print(f"{'='*70}\n")
    
    # 测试1: 使用ModelLoader加载
    print("方法 1: 使用ModelLoader")
    loader = ModelLoader()
    
    try:
        model, config = loader.load_model(
            model_path='./climate_models/lstm_optimized_20260304_020433/best_model.pth',
            verify_integrity=True
        )
        print("✓ 模型加载成功")
        print(f"  模型类型: {type(model).__name__}")
        print(f"  输入维度: {config['input_dim']}")
        print(f"  输出维度: {config['output_dim']}")
    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        return False
    
    # 测试2: 使用quick_load_model
    print("\n方法 2: 使用quick_load_model")
    try:
        model, config, scalers = quick_load_model(
            model_path='./climate_models/lstm_optimized_20260304_020433/best_model.pth',
            scaler_path='./climate_models/lstm_optimized_20260304_020433/scalers.pkl'
        )
        print("✓ 快速加载成功")
        print(f"  特征数: {len(scalers.get('feature_columns', []))}")
        print(f"  目标数: {len(scalers.get('target_columns', []))}")
    except Exception as e:
        print(f"✗ 快速加载失败: {e}")
        return False
    
    # 测试3: 使用ClimatePredictor
    print("\n方法 3: 使用ClimatePredictor")
    try:
        predictor = ClimatePredictor(
            model_path='./climate_models/lstm_optimized_20260304_020433/best_model.pth',
            scaler_path='./climate_models/lstm_optimized_20260304_020433/scalers.pkl',
            verify_integrity=True
        )
        print("✓ 预测器创建成功")
        
        # 验证模型
        verification = predictor.verify_model()
        print(f"  模型验证: {'通过' if verification['valid'] else '失败'}")
    except Exception as e:
        print(f"✗ 预测器创建失败: {e}")
        return False
    
    return True


def test_model_inference():
    """测试模型推理"""
    print(f"\n{'='*70}")
    print("测试 4: 模型推理")
    print(f"{'='*70}\n")
    
    # 加载预测器
    predictor = load_trained_predictor(
        model_dir='./climate_models/lstm_optimized_20260304_020433',
        verify_integrity=True
    )
    
    # 创建测试数据
    print("创建测试数据...")
    batch_size = 1
    seq_length = 24
    input_dim = predictor.model_info['config']['input_dim']
    
    # 随机生成测试数据
    test_data = np.random.randn(seq_length, input_dim).astype(np.float32)
    
    print(f"  输入形状: {test_data.shape}")
    
    # 进行预测
    print("\n进行预测...")
    try:
        result = predictor.predict(test_data)
        predictions = result['predictions']
        
        print(f"✓ 预测成功")
        print(f"  输出形状: {predictions.shape}")
        print(f"  预测范围: [{predictions.min():.3f}, {predictions.max():.3f}]")
        print(f"  预测均值: {predictions.mean():.3f}")
        
        # 测试多次推理（验证一致性）
        print("\n验证推理一致性...")
        result2 = predictor.predict(test_data)
        predictions2 = result2['predictions']
        
        if np.allclose(predictions, predictions2):
            print("✓ 推理结果一致")
        else:
            print("✗ 推理结果不一致")
            return False
        
        return True
        
    except Exception as e:
        print(f"✗ 预测失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_error_handling():
    """测试错误处理"""
    print(f"\n{'='*70}")
    print("测试 5: 错误处理")
    print(f"{'='*70}\n")
    
    # 测试1: 加载不存在的模型
    print("测试 1: 加载不存在的模型")
    try:
        loader = ModelLoader()
        model, config = loader.load_model(model_path='./nonexistent_model.pth')
        print("✗ 应该抛出异常")
        return False
    except ModelLoadError as e:
        print(f"✓ 正确捕获异常: {e}")
    except Exception as e:
        print(f"✗ 异常类型不正确: {type(e).__name__}")
        return False
    
    # 测试2: 验证损坏的文件
    print("\n测试 2: 验证损坏的文件")
    # 创建一个损坏的文件
    corrupted_file = './test_corrupted.pth'
    with open(corrupted_file, 'w') as f:
        f.write("this is not a valid model file")
    
    try:
        verify_model_integrity(corrupted_file)
        print("✗ 应该抛出异常")
        os.remove(corrupted_file)
        return False
    except ModelIntegrityError as e:
        print(f"✓ 正确捕获异常: {e}")
        os.remove(corrupted_file)
    except Exception as e:
        print(f"✗ 异常类型不正确: {type(e).__name__}")
        os.remove(corrupted_file)
        return False
    
    return True


def test_integration():
    """测试与集成系统的兼容性"""
    print(f"\n{'='*70}")
    print("测试 6: 与集成系统兼容性")
    print(f"{'='*70}\n")
    
    try:
        from integrated_microgrid_system.system_core import IntegratedMicrogridSystem, SystemConfig
        
        config = SystemConfig(
            ppo_model_path="models/scheme2/best/best_model.zip",
            lstm_model_path="./climate_models/lstm_optimized_20260304_020433/best_model.pth",
            lstm_scaler_path="./climate_models/lstm_optimized_20260304_020433/scalers.pkl"
        )
        
        system = IntegratedMicrogridSystem(config)
        print("✓ 集成系统创建成功")
        
        # 测试预测
        predictions = system.predict_climate()
        if predictions:
            print("✓ 气候预测成功")
            print(f"  风电预测: {predictions['wt'].mean():.3f} ± {predictions['wt'].std():.3f}")
            print(f"  光伏预测: {predictions['pv'].mean():.3f} ± {predictions['pv'].std():.3f}")
            print(f"  负荷预测: {predictions['load'].mean():.3f} ± {predictions['load'].std():.3f}")
        
        # 测试调度
        observation = system.get_observation()
        if observation is not None:
            action = system.get_scheduling_action(observation)
            print("✓ 调度决策生成成功")
            print(f"  动作: {action}")
        
        return True
        
    except Exception as e:
        print(f"✗ 集成测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """主函数"""
    print(f"\n{'='*70}")
    print("LSTM模型加载机制测试")
    print(f"{'='*70}")
    
    results = {}
    
    # 运行所有测试
    results['discovery'] = test_model_discovery()
    results['integrity'] = test_model_integrity_verification()
    results['loading'] = test_model_loading()
    results['inference'] = test_model_inference()
    results['error_handling'] = test_error_handling()
    results['integration'] = test_integration()
    
    # 打印总结
    print(f"\n{'='*70}")
    print("测试结果总结")
    print(f"{'='*70}\n")
    
    for test_name, passed in results.items():
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"{test_name:<20}: {status}")
    
    all_passed = all(results.values())
    
    print(f"\n{'='*70}")
    if all_passed:
        print("✓ 所有测试通过!")
        print("模型加载机制工作正常，可以安全使用。")
    else:
        print("✗ 部分测试失败")
        print("请检查错误信息并修复问题。")
    print(f"{'='*70}\n")
    
    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
