"""
环境测试模块
测试微电网环境的各项功能
"""

import pytest
import numpy as np
import sys
sys.path.append('..')

from environments.microgrid_env import MicroGridEnv
from data.data_generator import MicroGridDataGenerator


class TestMicroGridEnv:
    """测试微电网环境"""
    
    @pytest.fixture
    def env(self):
        """创建测试环境"""
        data_gen = MicroGridDataGenerator("data/datasets/Xibei_Typical_Data.xlsx")
        env = MicroGridEnv(
            data_generator=data_gen,
            wt_max=0.4,
            pv_max=0.5,
            load_max=0.6
        )
        return env
    
    def test_env_reset(self, env):
        """测试环境重置"""
        obs, info = env.reset()
        
        # 检查观测空间形状
        assert obs.shape == (78,), f"观测空间形状错误: {obs.shape}"
        
        # 检查观测值范围
        assert np.all(obs >= 0) and np.all(obs <= 1), "观测值超出[0,1]范围"
        
        # 检查初始SOC
        assert 0.2 <= info['SOC'] <= 0.8, f"初始SOC错误: {info['SOC']}"
    
    def test_env_step(self, env):
        """测试环境步进"""
        obs, info = env.reset()
        
        # 执行一个动作
        action = np.array([0.5, 0.0])  # 中等柴油机出力，不充放电
        obs, reward, done, truncated, info = env.step(action)
        
        # 检查返回类型
        assert isinstance(obs, np.ndarray)
        assert isinstance(reward, (int, float))
        assert isinstance(done, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)
        
        # 检查时间步进
        assert env.t == 1, "时间未正确步进"
    
    def test_soc_constraint(self, env):
        """测试SOC约束"""
        obs, info = env.reset()
        
        # 执行多个步骤，检查SOC始终在范围内
        for _ in range(24):
            action = np.array([0.5, 0.5])  # 充电
            obs, reward, done, truncated, info = env.step(action)
            
            # 检查SOC约束
            assert 0.2 <= env.SOC <= 0.8, f"SOC越界: {env.SOC}"
            
            if done or truncated:
                break
    
    def test_power_balance(self, env):
        """测试功率平衡"""
        obs, info = env.reset()
        
        # 执行一步
        action = np.array([0.5, 0.0])
        obs, reward, done, truncated, info = env.step(action)
        
        # 检查功率平衡
        wt = info['WT']
        pv = info['PV']
        p_dg = info['P_DG']
        p_dis = info['P_dis']
        p_ch = info['P_ch']
        p_grid_in = info['P_Grid_in']
        p_grid_out = info['P_Grid_out']
        load = info['Load']
        
        # 发电侧
        generation = wt + pv + p_dg + p_dis
        # 用电侧
        consumption = load + p_ch + p_grid_out
        # 电网交互
        grid_exchange = p_grid_in - p_grid_out
        
        # 功率平衡检查（允许小误差）
        balance = abs(generation - consumption - grid_exchange)
        assert balance < 0.1, f"功率不平衡: {balance}"
    
    def test_episode_length(self, env):
        """测试episode长度"""
        obs, info = env.reset()
        
        step_count = 0
        done = False
        truncated = False
        
        while not done and not truncated and step_count < 100:
            action = np.array([0.5, 0.0])
            obs, reward, done, truncated, info = env.step(action)
            step_count += 1
        
        # 检查episode长度
        assert step_count == 24, f"episode长度错误: {step_count}"
    
    def test_reward_calculation(self, env):
        """测试奖励计算"""
        obs, info = env.reset()
        
        action = np.array([0.5, 0.0])
        obs, reward, done, truncated, info = env.step(action)
        
        # 检查奖励为负数（因为是负成本）
        assert reward < 0, f"奖励应该为负数: {reward}"
        
        # 检查成本信息
        assert 'eco_cost' in info
        assert 'env_cost' in info
        assert 'total_cost' in info


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
