"""
智能微电网强化学习环境 (Grid Environment for Deep Reinforcement Learning)
基于PDF《智能微电网建模（改）》的数学模型，使用Gymnasium接口。

状态空间:
    长度为78的向量，归一化到[0,1]:
        - 当前时刻特征(6): [t/24, WT_norm, PV_norm, Load_norm, SOC_norm, DG_prev_norm]
        - 未来24时刻的WT、PV、Load预测(各24维，展平后72维)
动作空间:
    Box(2,), 每个分量均在[-1,1]或[0,1]区间:
        - a1 ∈ [0,1] → 柴油机功率 P_DG = 2 + a1*8 (MW)
        - a2 ∈ [-1,1] → 储能功率:
            若 a2 ≥ 0: 放电功率 P_dis = a2*5, P_ch=0
            若 a2 < 0: 充电功率 P_ch = -a2*5, P_dis=0
奖励:
    - 每步负的综合成本 (经济成本 + 环境成本) + 约束违反惩罚
终止条件:
    - 只有24时段结束才终止
    - SOC越界、电网购电不足只施加惩罚，不终止episode
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from data.data_generator import MicroGridDataGenerator

class MicroGridEnv(gym.Env):
    """
    微电网调度环境

    参数:
        data_generator: 数据生成器实例，提供WT、PV、Load、Buy_Price数据
        wt_max: 风电最大出力 (用于归一化)，默认0.4 MW (400kW)
        pv_max: 光伏最大出力，默认0.5 MW (500kW)
        load_max: 负荷最大值，默认0.6 MW (600kW)
        sell_price: 售电价格，固定值，默认0.4 元/kWh
        w1: 经济成本权重 (ω1)，默认0.5
        w2: 环境成本权重 (ω2)，默认0.5
        reward_scale: 奖励缩放因子，默认0.00001
        seed: 随机种子
    """
    metadata = {"render_modes": []}

    def __init__(
        self,
        data_generator=None,
        wt_max=0.4,           # 400kW = 0.4MW
        pv_max=0.5,           # 500kW = 0.5MW
        load_max=0.6,         # 600kW = 0.6MW
        sell_price=0.4,
        w1=0.5,
        w2=0.5,
        reward_scale=0.00001,  # 调整为更小的缩放因子
        seed=None
    ):
        super().__init__()

        # 成本系数 (元/kWh)
        self.c_DG = 2.5          # 柴油发电成本
        self.alpha = 0.3          # 环境成本系数
        self.sell_price = sell_price

        # 权重与缩放
        self.w1 = w1
        self.w2 = w2
        self.reward_scale = reward_scale

        # 归一化最大值
        self.wt_max = wt_max
        self.pv_max = pv_max
        self.load_max = load_max

        # 动作空间: 连续2维，范围分别为[0,1]和[-1,1]
        self.action_space = spaces.Box(
            low=np.array([0.0, -1.0]),
            high=np.array([1.0, 1.0]),
            dtype=np.float32
        )

        # 观测空间: 78维，每个分量都在[0,1]
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(78,), dtype=np.float32
        )

        # 设置随机种子
        self.np_random = None
        self.seed(seed)

        # 数据生成器
        self.data_generator = data_generator or MicroGridDataGenerator('default_data.xlsx')
        
        # 从数据生成器获取初始数据（固定）
        buy_price = self.data_generator.get_buy_price()
        self.buy_price = buy_price.astype(np.float32)

        # 储能参数 (调整为适合kW级系统的容量)
        self.capacity = 0.5          # 储能容量 0.5 MWh (500kWh)
        self.eta_ch = 0.9              # 充电效率
        self.eta_dis = 0.93            # 放电效率
        self.soc_min = 0.2
        self.soc_max = 0.8
        self.soc_init = 0.5

        # 柴油发电机参数 (调整为kW级)
        self.dg_min = 0.1            # 100kW
        self.dg_max = 0.5            # 500kW
        self.ramp_rate = 0.1         # 100kW/h

        # 电网交互上限
        self.grid_max = 0.5          # 500kW

        # 内部状态变量 (在reset中初始化)
        self.t = None
        self.SOC = None
        self.P_DG_prev = None
        self.wt = None
        self.pv = None
        self.load = None

        # 调试模式
        self.debug = False

    def seed(self, seed=None):
        self.np_random = np.random.RandomState(seed)
        return [seed]

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.seed(seed)

        # 从数据生成器随机获取一天的数据
        wt, pv, load = self.data_generator.random_day()
        self.wt = wt.astype(np.float32)
        self.pv = pv.astype(np.float32)
        self.load = load.astype(np.float32)

        self.t = 0
        self.SOC = self.soc_init
        self.P_DG_prev = self.dg_min
        obs = self._get_obs()
        info = {
            'WT': self.wt[0],
            'PV': self.pv[0],
            'Load': self.load[0],
            'SOC': self.SOC
        }
        return obs, info

    def step(self, action):
        # 确保action是numpy数组
        action = np.asarray(action)
        
        # 1. 解析动作
        a1, a2 = action[0], action[1]

        # 2. 计算物理可行的电池动作（硬约束）
        # 计算最大可放电功率（考虑SOC下限）
        max_discharge_power = max(0, (self.SOC - self.soc_min) * self.capacity * self.eta_dis)
        # 计算最大可充电功率（考虑SOC上限）
        max_charge_power = max(0, (self.soc_max - self.SOC) * self.capacity / self.eta_ch)
        
        # 根据动作计算原始充放电功率
        if a2 >= 0:
            P_dis_raw = a2 * self.grid_max
            P_ch_raw = 0.0
        else:
            P_ch_raw = -a2 * self.grid_max
            P_dis_raw = 0.0
        
        # 裁剪到物理可行范围
        P_dis = np.clip(P_dis_raw, 0, max_discharge_power)
        P_ch = np.clip(P_ch_raw, 0, max_charge_power)
        
        # 记录电池动作违反约束的情况
        battery_violation = (abs(P_dis - P_dis_raw) > 1e-5) or (abs(P_ch - P_ch_raw) > 1e-5)

        # 3. 柴油机出力（带爬坡约束）
        P_DG_raw = self.dg_min + a1 * (self.dg_max - self.dg_min)  # [2,10]
        # 爬坡约束：每步变化不超过ramp_rate
        P_DG = np.clip(P_DG_raw, self.P_DG_prev - self.ramp_rate, self.P_DG_prev + self.ramp_rate)
        dg_ramp_violation = abs(P_DG - P_DG_raw) > 1e-5

        # 4. 获取当前时刻的WT, PV, Load (原始值，单位MW)
        wt = self.wt[self.t]
        pv = self.pv[self.t]
        load = self.load[self.t]

        # 5. 计算功率平衡
        # 总发电 = 风电 + 光伏 + 柴油机 + 电池放电
        generation = wt + pv + P_DG + P_dis
        # 总用电 = 负荷 + 电池充电
        consumption = load + P_ch
        
        # 功率不平衡量（正为缺电，负为余电）
        delta = consumption - generation

        # 6. 电网交互和弃电计算
        P_Grid_in = 0.0
        P_Grid_out = 0.0
        P_curt = 0.0
        grid_shortage = False

        if delta > 0:
            # 缺电：从电网购电
            P_Grid_in = min(delta, self.grid_max)
            # 如果电网购电仍无法满足需求，记录短缺（但不终止）
            if P_Grid_in < delta - 1e-5:
                grid_shortage = True
        else:
            # 余电：向电网售电或弃电
            surplus = -delta
            P_Grid_out = min(surplus, self.grid_max)
            # 弃电 = 余电 - 售电（确保非负）
            P_curt = max(0, surplus - P_Grid_out)

        # 7. 更新SOC
        SOC_new = self.SOC + (self.eta_ch * P_ch) / self.capacity - P_dis / (self.eta_dis * self.capacity)
        
        # 检查SOC是否越界（软约束，只惩罚不终止）
        soc_violation = False
        soc_penalty = 0.0
        if SOC_new < self.soc_min - 1e-5:
            soc_violation = True
            soc_penalty = -1000.0 * (self.soc_min - SOC_new) / self.soc_min
            SOC_new = self.soc_min  # 强制限制在边界
        elif SOC_new > self.soc_max + 1e-5:
            soc_violation = True
            soc_penalty = -1000.0 * (SOC_new - self.soc_max) / self.soc_max
            SOC_new = self.soc_max  # 强制限制在边界

        # 8. 计算成本 (单位: 元)
        # 经济成本
        eco_cost = (
            self.c_DG * P_DG * 1000 +                       # 柴油发电成本
            self.buy_price[self.t] * P_Grid_in * 1000 -     # 购电成本
            self.sell_price * P_Grid_out * 1000             # 售电收益（负成本）
        )
        # 环境成本
        env_cost = self.alpha * P_DG * 1000
        # 加权综合成本
        total_cost = self.w1 * eco_cost + self.w2 * env_cost

        # 9. 计算奖励
        # 基础奖励 = -缩放后的成本
        reward = -total_cost * self.reward_scale
        
        # 添加各种惩罚
        penalty = 0.0
        
        # SOC越界惩罚
        if soc_violation:
            penalty += soc_penalty * self.reward_scale
        
        # 电网短缺惩罚
        if grid_shortage:
            penalty += -500.0 * self.reward_scale
        
        # 电池动作违反约束惩罚
        if battery_violation:
            penalty += -100.0 * self.reward_scale
        
        # 柴油机爬坡约束违反惩罚
        if dg_ramp_violation:
            penalty += -50.0 * self.reward_scale
        
        # 弃电惩罚（鼓励消纳可再生能源）
        if P_curt > 0:
            penalty += -10.0 * P_curt * self.reward_scale
        
        # 功率不平衡惩罚（鼓励功率平衡）
        power_imbalance = abs(generation - consumption - P_Grid_in + P_Grid_out)
        if power_imbalance > 0.1:  # 0.1 MW阈值
            penalty += -100.0 * power_imbalance * self.reward_scale
        
        reward += penalty

        # 10. 更新状态变量
        self.SOC = SOC_new
        self.P_DG_prev = P_DG
        self.t += 1

        # 11. 检查是否完成一天（唯一终止条件）
        done = False
        truncated = False
        if self.t >= 24:
            done = True
            info = {'termination_reason': 'episode_end'}
        else:
            info = {}

        # 12. 记录调试信息
        info.update({
            't': self.t - 1,
            'WT': wt,
            'PV': pv,
            'Load': load,
            'P_DG': P_DG,
            'P_ch': P_ch,
            'P_dis': P_dis,
            'P_Grid_in': P_Grid_in,
            'P_Grid_out': P_Grid_out,
            'P_curt': P_curt,
            'SOC': self.SOC,
            'eco_cost': eco_cost,
            'env_cost': env_cost,
            'total_cost': total_cost,
            'soc_violation': soc_violation,
            'grid_shortage': grid_shortage,
            'battery_violation': battery_violation,
            'power_imbalance': power_imbalance
        })

        if self.debug:
            print(f"t={self.t-1}, WT={wt:.2f}, PV={pv:.2f}, Load={load:.2f}, "
                  f"DG={P_DG:.2f}, ch={P_ch:.2f}, dis={P_dis:.2f}, "
                  f"Grid_in={P_Grid_in:.2f}, Grid_out={P_Grid_out:.2f}, "
                  f"Curt={P_curt:.2f}, SOC={self.SOC:.3f}, Reward={reward:.2f}")

        # 13. 构建下一观测
        # 如果episode已结束，返回零观测
        if done:
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        else:
            obs = self._get_obs()

        return obs, reward, done, truncated, info

    def _get_obs(self):
        """构造当前时刻的观测向量 (78维，归一化到[0,1])"""
        # 当前时刻特征
        t_norm = self.t / 24.0
        wt_norm = self.wt[self.t] / self.wt_max if self.wt_max > 0 else 0
        pv_norm = self.pv[self.t] / self.pv_max if self.pv_max > 0 else 0
        load_norm = self.load[self.t] / self.load_max if self.load_max > 0 else 0
        soc_norm = (self.SOC - self.soc_min) / (self.soc_max - self.soc_min)  # 映射到0-1
        dg_prev_norm = self.P_DG_prev / self.dg_max

        current = np.array([t_norm, wt_norm, pv_norm, load_norm, soc_norm, dg_prev_norm], dtype=np.float32)

        # 未来24个时刻的预测 (从当前时刻的下一个开始，不足补0)
        future_start = self.t + 1
        future_wt = self.wt[future_start:] / self.wt_max if self.wt_max > 0 else np.zeros(24)
        future_pv = self.pv[future_start:] / self.pv_max if self.pv_max > 0 else np.zeros(24)
        future_load = self.load[future_start:] / self.load_max if self.load_max > 0 else np.zeros(24)

        # 填充至24长度
        pad_len = 24 - len(future_wt)
        if pad_len > 0:
            future_wt = np.pad(future_wt, (0, pad_len), mode='constant', constant_values=0)
            future_pv = np.pad(future_pv, (0, pad_len), mode='constant', constant_values=0)
            future_load = np.pad(future_load, (0, pad_len), mode='constant', constant_values=0)

        future = np.concatenate([future_wt, future_pv, future_load]).astype(np.float32)

        obs = np.concatenate([current, future])
        return obs

    def render(self, mode='human'):
        pass

    def close(self):
        pass

# 可选：注册环境 (若使用gymnasium.make)
# gym.register('MicroGrid-v0', entry_point='grid_env:MicroGridEnv')
