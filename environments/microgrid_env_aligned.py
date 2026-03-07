"""
智能微电网强化学习环境 - 对齐PDF《智能微电网建模（改）》的数学模型
基于Gymnasium接口，使用PPO算法求解

状态空间:
    长度为78的向量，归一化到[0,1]:
        - 当前时刻特征(6): [t/24, WT_norm, PV_norm, Load_norm, SOC_norm, DG_prev_norm]
        - 未来24时刻的WT、PV、Load预测(各24维，展平后72维)
动作空间:
    混合动作空间:
        - u_DG ∈ {0, 1} → 柴油机启停状态
        - P_DG ∈ [0, 1] → 柴油机功率比例 (当u_DG=1时有效)
        - P_ESS ∈ [-1, 1] → 储能功率 (正为放电，负为充电)
        - P_grid ∈ [-1, 1] → 电网交互 (正为购电，负为售电)
奖励:
    - 每步负的综合成本 (燃料+维护+启停+储能+环境成本) + 约束违反惩罚
终止条件:
    - 只有24时段结束才终止
    - SOC越界、约束违反只施加惩罚，不终止episode
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from data.data_generator import MicroGridDataGenerator


class MicroGridEnvAligned(gym.Env):
    """
    微电网调度环境 - 对齐PDF建模

    参数:
        data_generator: 数据生成器实例，提供WT、PV、Load、Buy_Price数据
        wt_max: 风电最大出力，默认0.4 MW
        pv_max: 光伏最大出力，默认0.5 MW
        load_max: 负荷最大值，默认0.6 MW
        sell_price: 售电价格，默认0.4 元/kWh
        w1: 经济成本权重，默认0.5
        w2: 环境成本权重，默认0.5
        reward_scale: 奖励缩放因子，默认0.00001
        seed: 随机种子
    """
    metadata = {"render_modes": []}

    def __init__(
        self,
        data_generator=None,
        wt_max=0.4,
        pv_max=0.5,
        load_max=0.6,
        sell_price=0.4,
        w1=0.5,
        w2=0.5,
        reward_scale=0.00001,
        seed=None
    ):
        super().__init__()

        # ========== 成本系数 (元/kWh) ==========
        # 柴油机成本
        self.c_DG_fuel = 2.5          # 燃料成本
        self.c_DG_maint = 0.5         # 维护成本 (新增)
        self.c_DG_startup = 50.0      # 启停成本 (新增，元/次)

        # 储能成本 (新增)
        self.c_ESS_om = 0.1           # 储能运维成本 (元/kWh)

        # 环境成本
        self.alpha = 0.3              # 环境成本系数
        self.sell_price = sell_price

        # 权重与缩放
        self.w1 = w1
        self.w2 = w2
        self.reward_scale = reward_scale

        # ========== 归一化最大值 ==========
        self.wt_max = wt_max
        self.pv_max = pv_max
        self.load_max = load_max

        # ========== 动作空间: MultiDiscrete ==========
        # 使用MultiDiscrete支持混合动作（与PPO兼容）
        # [u_DG(2), P_DG_ratio(10), P_ESS(21), P_grid(41)]
        # u_DG: 0=停机, 1=运行
        # P_DG_ratio: 0-9 (对应0.0-1.0，步长0.1)
        # P_ESS: 0-20 (对应-1.0-1.0，步长0.1，10为0)
        # P_grid: 0-40 (对应-1.0-1.0，步长0.05，20为0)
        self.action_space = spaces.MultiDiscrete([2, 10, 21, 41])
        
        # 动作离散化参数
        self.n_dg_status = 2
        self.n_dg_ratio = 10
        self.n_ess = 21
        self.n_grid = 41

        # 观测空间: 78维，每个分量都在[0,1]
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(78,), dtype=np.float32
        )

        # 设置随机种子
        self.np_random = None
        self.seed(seed)

        # 数据生成器
        self.data_generator = data_generator or MicroGridDataGenerator('default_data.xlsx')
        buy_price = self.data_generator.get_buy_price()
        self.buy_price = buy_price.astype(np.float32)

        # ========== 储能参数 ==========
        self.capacity = 10.0          # 储能容量 10 MWh (匹配大规模系统)
        self.eta_ch = 0.9             # 充电效率
        self.eta_dis = 0.93           # 放电效率
        self.soc_min = 0.2
        self.soc_max = 0.8
        self.soc_init = 0.5

        # ========== 柴油发电机参数 ==========
        self.dg_min = 2.0             # 2 MW (最小出力)
        self.dg_max = 10.0            # 10 MW (最大出力)
        self.ramp_rate = 2.0          # 2 MW/h (爬坡率)

        # ========== 启停时间约束 (新增) ==========
        self.min_startup_time = 2     # 最小启动时间 (小时)
        self.min_shutdown_time = 2    # 最小停机时间 (小时)

        # ========== 电网交互上限 ==========
        self.grid_max = 20.0          # 20 MW (匹配负荷规模)

        # ========== 内部状态变量 ==========
        self.t = None
        self.SOC = None
        self.P_DG_prev = None
        self.u_DG_prev = None         # 上一时刻启停状态 (新增)
        self.u_DG_counter = None      # 启停时间计数器 (新增)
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
        self.u_DG_prev = 1            # 初始状态为运行
        self.u_DG_counter = 0         # 启停时间计数器重置
        obs = self._get_obs()
        info = {
            'WT': self.wt[0],
            'PV': self.pv[0],
            'Load': self.load[0],
            'SOC': self.SOC,
            'u_DG': self.u_DG_prev
        }
        return obs, info

    def step(self, action):
        # 解析MultiDiscrete动作
        # action = [u_DG, P_DG_ratio, P_ESS, P_grid]
        u_DG = int(action[0])
        P_DG_ratio_idx = int(action[1])
        P_ESS_idx = int(action[2])
        P_grid_idx = int(action[3])
        
        # 将离散索引转换为连续值
        P_DG_ratio = P_DG_ratio_idx / (self.n_dg_ratio - 1)  # 0.0 - 1.0
        P_ESS_action = (P_ESS_idx - 10) / 10.0  # -1.0 - 1.0
        P_grid_action = (P_grid_idx - 20) / 20.0  # -1.0 - 1.0

        # ========== 1. 启停时间约束检查 (新增) ==========
        startup_time_violation = False
        shutdown_time_violation = False

        if u_DG == 1 and self.u_DG_prev == 0:
            # 尝试启动，检查是否满足最小停机时间
            if self.u_DG_counter < self.min_shutdown_time and self.u_DG_counter > 0:
                startup_time_violation = True
                u_DG = 0  # 强制保持停机
        elif u_DG == 0 and self.u_DG_prev == 1:
            # 尝试停机，检查是否满足最小运行时间
            if self.u_DG_counter < self.min_startup_time and self.u_DG_counter > 0:
                shutdown_time_violation = True
                u_DG = 1  # 强制保持运行

        # 更新启停时间计数器
        if u_DG == self.u_DG_prev:
            self.u_DG_counter += 1
        else:
            self.u_DG_counter = 0

        # ========== 2. 柴油机出力计算 ==========
        if u_DG == 1:
            P_DG_raw = self.dg_min + P_DG_ratio * (self.dg_max - self.dg_min)
            # 爬坡约束
            P_DG = np.clip(P_DG_raw, self.P_DG_prev - self.ramp_rate, self.P_DG_prev + self.ramp_rate)
        else:
            P_DG = 0.0

        dg_ramp_violation = abs(P_DG - P_DG_raw) > 1e-5 if u_DG == 1 else False

        # ========== 3. 储能功率解析 (分离充放电) ==========
        # P_ESS > 0: 放电, P_ESS < 0: 充电
        if P_ESS_action >= 0:
            P_dis_raw = P_ESS_action * self.grid_max
            P_ch_raw = 0.0
        else:
            P_ch_raw = -P_ESS_action * self.grid_max
            P_dis_raw = 0.0

        # 物理可行功率计算
        max_discharge_power = max(0, (self.SOC - self.soc_min) * self.capacity * self.eta_dis)
        max_charge_power = max(0, (self.soc_max - self.SOC) * self.capacity / self.eta_ch)

        P_dis = np.clip(P_dis_raw, 0, max_discharge_power)
        P_ch = np.clip(P_ch_raw, 0, max_charge_power)

        battery_violation = (abs(P_dis - P_dis_raw) > 1e-5) or (abs(P_ch - P_ch_raw) > 1e-5)

        # ========== 4. 储能互斥约束检查 (新增) ==========
        mutual_exclusion_violation = False
        if P_ch > 1e-5 and P_dis > 1e-5:
            mutual_exclusion_violation = True
            # 优先充电（可根据策略调整）
            P_dis = 0.0

        # ========== 5. 电网交互决策 (改为主动决策) ==========
        if P_grid_action >= 0:
            P_Grid_in = P_grid_action * self.grid_max
            P_Grid_out = 0.0
        else:
            P_Grid_in = 0.0
            P_Grid_out = -P_grid_action * self.grid_max

        # 电网功率限制
        P_Grid_in = np.clip(P_Grid_in, 0, self.grid_max)
        P_Grid_out = np.clip(P_Grid_out, 0, self.grid_max)

        # ========== 6. 获取当前时刻数据 ==========
        wt = self.wt[self.t]
        pv = self.pv[self.t]
        load = self.load[self.t]

        # ========== 7. 功率平衡计算 ==========
        # 总发电 = 风电 + 光伏 + 柴油机 + 电池放电 + 电网购电
        generation = wt + pv + P_DG + P_dis + P_Grid_in
        # 总用电 = 负荷 + 电池充电 + 电网售电
        consumption = load + P_ch + P_Grid_out

        # 功率不平衡量
        delta = generation - consumption

        # 弃电计算 (如果发电过剩)
        P_curt = max(0, delta) if delta > 0 else 0.0

        # 电网短缺检查
        grid_shortage = delta < -1e-5

        # ========== 8. 更新SOC ==========
        SOC_new = self.SOC + (self.eta_ch * P_ch) / self.capacity - P_dis / (self.eta_dis * self.capacity)

        soc_violation = False
        soc_penalty = 0.0
        if SOC_new < self.soc_min - 1e-5:
            soc_violation = True
            soc_penalty = -1000.0 * (self.soc_min - SOC_new) / self.soc_min
            SOC_new = self.soc_min
        elif SOC_new > self.soc_max + 1e-5:
            soc_violation = True
            soc_penalty = -1000.0 * (SOC_new - self.soc_max) / self.soc_max
            SOC_new = self.soc_max

        # ========== 9. 计算完整成本 (对齐PDF) ==========
        # 柴油机成本 = 燃料成本 + 维护成本 + 启停成本
        fuel_cost = self.c_DG_fuel * P_DG * 1000
        maint_cost = self.c_DG_maint * P_DG * u_DG * 1000 if u_DG == 1 else 0.0
        startup_cost = self.c_DG_startup * max(0, u_DG - self.u_DG_prev) if u_DG == 1 and self.u_DG_prev == 0 else 0.0
        DG_cost = fuel_cost + maint_cost + startup_cost

        # 储能成本 = 运维成本
        ESS_cost = self.c_ESS_om * (P_ch + P_dis) * 1000

        # 电网交互成本
        grid_cost = self.buy_price[self.t] * P_Grid_in * 1000 - self.sell_price * P_Grid_out * 1000

        # 环境成本
        env_cost = self.alpha * P_DG * 1000

        # 总经济成本
        eco_cost = DG_cost + ESS_cost + grid_cost

        # 加权综合成本
        total_cost = self.w1 * eco_cost + self.w2 * env_cost

        # ========== 10. 计算奖励 ==========
        reward = -total_cost * self.reward_scale

        # 约束违反惩罚
        penalty = 0.0

        if soc_violation:
            penalty += soc_penalty * self.reward_scale

        if grid_shortage:
            penalty += -500.0 * self.reward_scale

        if battery_violation:
            penalty += -100.0 * self.reward_scale

        if dg_ramp_violation:
            penalty += -50.0 * self.reward_scale

        if mutual_exclusion_violation:
            penalty += -200.0 * self.reward_scale

        if startup_time_violation:
            penalty += -300.0 * self.reward_scale

        if shutdown_time_violation:
            penalty += -300.0 * self.reward_scale

        if P_curt > 0:
            penalty += -10.0 * P_curt * self.reward_scale

        # 功率不平衡惩罚
        power_imbalance = abs(generation - consumption)
        if power_imbalance > 0.1:
            penalty += -100.0 * power_imbalance * self.reward_scale

        reward += penalty

        # ========== 11. 更新状态变量 ==========
        self.SOC = SOC_new
        self.P_DG_prev = P_DG
        self.u_DG_prev = u_DG
        self.t += 1

        # ========== 12. 检查终止条件 ==========
        done = False
        truncated = False
        if self.t >= 24:
            done = True
            info = {'termination_reason': 'episode_end'}
        else:
            info = {}

        # ========== 13. 记录调试信息 ==========
        info.update({
            't': self.t - 1,
            'WT': wt,
            'PV': pv,
            'Load': load,
            'u_DG': u_DG,
            'P_DG': P_DG,
            'P_ch': P_ch,
            'P_dis': P_dis,
            'P_Grid_in': P_Grid_in,
            'P_Grid_out': P_Grid_out,
            'P_curt': P_curt,
            'SOC': self.SOC,
            'DG_cost': DG_cost,
            'ESS_cost': ESS_cost,
            'grid_cost': grid_cost,
            'env_cost': env_cost,
            'total_cost': total_cost,
            'soc_violation': soc_violation,
            'grid_shortage': grid_shortage,
            'battery_violation': battery_violation,
            'mutual_exclusion_violation': mutual_exclusion_violation,
            'startup_time_violation': startup_time_violation,
            'shutdown_time_violation': shutdown_time_violation,
        })

        if self.debug:
            print(f"t={self.t-1}, u_DG={u_DG}, WT={wt:.2f}, PV={pv:.2f}, Load={load:.2f}, "
                  f"DG={P_DG:.2f}, ch={P_ch:.2f}, dis={P_dis:.2f}, "
                  f"Grid_in={P_Grid_in:.2f}, Grid_out={P_Grid_out:.2f}, "
                  f"Curt={P_curt:.2f}, SOC={self.SOC:.3f}, Reward={reward:.2f}")

        # ========== 14. 构建下一观测 ==========
        if done:
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        else:
            obs = self._get_obs()

        return obs, reward, done, truncated, info

    def _get_obs(self):
        """构造当前时刻的观测向量 (78维，归一化到[0,1])"""
        t_norm = self.t / 24.0
        wt_norm = self.wt[self.t] / self.wt_max if self.wt_max > 0 else 0
        pv_norm = self.pv[self.t] / self.pv_max if self.pv_max > 0 else 0
        load_norm = self.load[self.t] / self.load_max if self.load_max > 0 else 0
        soc_norm = (self.SOC - self.soc_min) / (self.soc_max - self.soc_min)
        dg_prev_norm = self.P_DG_prev / self.dg_max if self.dg_max > 0 else 0

        current = np.array([t_norm, wt_norm, pv_norm, load_norm, soc_norm, dg_prev_norm], dtype=np.float32)

        future_start = self.t + 1
        future_wt = self.wt[future_start:] / self.wt_max if self.wt_max > 0 else np.zeros(24)
        future_pv = self.pv[future_start:] / self.pv_max if self.pv_max > 0 else np.zeros(24)
        future_load = self.load[future_start:] / self.load_max if self.load_max > 0 else np.zeros(24)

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
