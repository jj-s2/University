"""
微电网强化学习可视化工具

提供训练曲线、调度结果、功率平衡等可视化功能
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from typing import List, Dict, Optional, Tuple
import os


def set_chinese_font():
    """设置中文字体"""
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False


def plot_training_curves(
    rewards: List[float],
    save_path: Optional[str] = None,
    window: int = 100,
    title: str = "Training Rewards"
):
    """
    绘制训练奖励曲线
    
    参数:
        rewards: 每个episode的奖励列表
        save_path: 保存路径
        window: 移动平均窗口大小
        title: 图表标题
    """
    set_chinese_font()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # 原始奖励
    episodes = range(len(rewards))
    ax.plot(episodes, rewards, alpha=0.3, color='blue', label='Raw Reward')
    
    # 移动平均
    if len(rewards) >= window:
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        ax.plot(range(window-1, len(rewards)), moving_avg, 
                color='red', linewidth=2, label=f'Moving Average ({window})')
    
    ax.set_xlabel('Episode')
    ax.set_ylabel('Reward')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"训练曲线已保存到: {save_path}")
    
    plt.show()
    plt.close()


def plot_daily_schedule(
    time: np.ndarray,
    wt: np.ndarray,
    pv: np.ndarray,
    load: np.ndarray,
    p_dg: np.ndarray,
    p_ch: np.ndarray,
    p_dis: np.ndarray,
    p_grid_in: np.ndarray,
    p_grid_out: np.ndarray,
    p_curt: np.ndarray,
    soc: np.ndarray,
    save_path: Optional[str] = None,
    title: str = "24-Hour Microgrid Schedule"
):
    """
    绘制24小时微电网调度结果
    
    参数:
        time: 时间数组 (0-23)
        wt: 风电出力
        pv: 光伏出力
        load: 负荷
        p_dg: 柴油机出力
        p_ch: 充电功率
        p_dis: 放电功率
        p_grid_in: 购电功率
        p_grid_out: 售电功率
        p_curt: 弃电功率
        soc: 储能SOC
        save_path: 保存路径
        title: 图表标题
    """
    set_chinese_font()
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    
    # 子图1: 发电侧功率
    ax1 = axes[0]
    ax1.plot(time, wt, label='Wind Turbine (WT)', linewidth=2, color='#1f77b4')
    ax1.plot(time, pv, label='Photovoltaic (PV)', linewidth=2, color='#ff7f0e')
    ax1.plot(time, p_dg, label='Diesel Generator (DG)', linewidth=2, color='#2ca02c')
    ax1.set_ylabel('Power (MW)')
    ax1.set_title(f'{title} - Generation Side')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 23)
    
    # 子图2: 负荷与电网交互
    ax2 = axes[1]
    ax2.plot(time, load, label='Load Demand', linewidth=2, color='#d62728')
    ax2.plot(time, p_grid_in, label='Grid Purchase', linewidth=2, color='#9467bd')
    ax2.plot(time, p_grid_out, label='Grid Sale', linewidth=2, color='#8c564b')
    ax2.plot(time, p_curt, label='Curtailment', linewidth=2, color='#e377c2', linestyle='--')
    ax2.set_ylabel('Power (MW)')
    ax2.set_title('Load & Grid Interaction')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, 23)
    
    # 子图3: 储能与SOC
    ax3 = axes[2]
    ax3_twin = ax3.twinx()
    
    # 储能功率（正为放电，负为充电）
    battery_power = p_dis - p_ch
    ax3.bar(time, battery_power, alpha=0.6, color='#17becf', label='Battery Power (discharge > 0)')
    ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax3.set_ylabel('Battery Power (MW)', color='#17becf')
    ax3.tick_params(axis='y', labelcolor='#17becf')
    
    # SOC曲线
    ax3_twin.plot(time, soc * 100, 'r-', linewidth=2, label='SOC (%)')
    ax3_twin.set_ylabel('SOC (%)', color='red')
    ax3_twin.tick_params(axis='y', labelcolor='red')
    ax3_twin.set_ylim(0, 100)
    
    ax3.set_xlabel('Hour')
    ax3.set_title('Battery Operation & SOC')
    ax3.set_xlim(0, 23)
    ax3.set_xticks(range(0, 24))
    ax3.grid(True, alpha=0.3)
    
    # 合并图例
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3_twin.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"调度结果图已保存到: {save_path}")
    
    plt.show()
    plt.close()


def plot_power_balance(
    time: np.ndarray,
    generation: np.ndarray,
    consumption: np.ndarray,
    save_path: Optional[str] = None,
    title: str = "Power Balance"
):
    """
    绘制功率平衡图
    
    参数:
        time: 时间数组
        generation: 总发电量 (WT + PV + DG + Discharge)
        consumption: 总用电量 (Load + Charge + Grid_out)
        save_path: 保存路径
        title: 图表标题
    """
    set_chinese_font()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.plot(time, generation, label='Total Generation', linewidth=2, color='green')
    ax.plot(time, consumption, label='Total Consumption', linewidth=2, color='red')
    
    # 填充供需差异区域
    ax.fill_between(time, generation, consumption, 
                    where=(generation >= consumption), 
                    alpha=0.3, color='green', label='Surplus')
    ax.fill_between(time, generation, consumption, 
                    where=(generation < consumption), 
                    alpha=0.3, color='red', label='Deficit')
    
    ax.set_xlabel('Hour')
    ax.set_ylabel('Power (MW)')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 23)
    ax.set_xticks(range(0, 24))
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"功率平衡图已保存到: {save_path}")
    
    plt.show()
    plt.close()


def plot_soc_trajectory(
    time: np.ndarray,
    soc: np.ndarray,
    soc_min: float = 0.2,
    soc_max: float = 0.8,
    save_path: Optional[str] = None,
    title: str = "SOC Trajectory"
):
    """
    绘制SOC变化轨迹
    
    参数:
        time: 时间数组
        soc: SOC值数组
        soc_min: SOC下限
        soc_max: SOC上限
        save_path: 保存路径
        title: 图表标题
    """
    set_chinese_font()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.plot(time, soc * 100, 'b-', linewidth=2, label='SOC')
    ax.axhline(y=soc_min * 100, color='r', linestyle='--', label=f'SOC Min ({soc_min*100}%)')
    ax.axhline(y=soc_max * 100, color='r', linestyle='--', label=f'SOC Max ({soc_max*100}%)')
    
    # 填充SOC越界区域
    ax.fill_between(time, soc * 100, soc_min * 100, 
                    where=(soc < soc_min), 
                    alpha=0.5, color='red', label='Violation')
    ax.fill_between(time, soc * 100, soc_max * 100, 
                    where=(soc > soc_max), 
                    alpha=0.5, color='red')
    
    ax.set_xlabel('Hour')
    ax.set_ylabel('SOC (%)')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 23)
    ax.set_ylim(0, 100)
    ax.set_xticks(range(0, 24))
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"SOC轨迹图已保存到: {save_path}")
    
    plt.show()
    plt.close()


def plot_cost_breakdown(
    eco_cost: float,
    env_cost: float,
    save_path: Optional[str] = None,
    title: str = "Cost Breakdown"
):
    """
    绘制成本分解饼图
    
    参数:
        eco_cost: 经济成本
        env_cost: 环境成本
        save_path: 保存路径
        title: 图表标题
    """
    set_chinese_font()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # 饼图
    costs = [eco_cost, env_cost]
    labels = ['Economic Cost', 'Environmental Cost']
    colors = ['#ff9999', '#66b3ff']
    explode = (0.05, 0.05)
    
    ax1.pie(costs, explode=explode, labels=labels, colors=colors,
            autopct='%1.1f%%', shadow=True, startangle=90)
    ax1.set_title(f'{title}\nTotal: {eco_cost + env_cost:.2f}元')
    
    # 柱状图
    ax2.bar(labels, costs, color=colors, alpha=0.7, edgecolor='black')
    ax2.set_ylabel('Cost (元)')
    ax2.set_title('Cost Comparison')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 在柱子上添加数值标签
    for i, v in enumerate(costs):
        ax2.text(i, v + max(costs) * 0.01, f'{v:.2f}', 
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"成本分解图已保存到: {save_path}")
    
    plt.show()
    plt.close()


def visualize_evaluation_results(
    results: Dict,
    save_dir: str = "./visualizations",
    prefix: str = "eval"
):
    """
    可视化评估结果（综合函数）
    
    参数:
        results: evaluate.py返回的结果字典
        save_dir: 保存目录
        prefix: 文件名前缀
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # 绘制第一个episode的详细调度结果
    if 'detailed_data' in results and len(results['detailed_data']) > 0:
        ep_data = results['detailed_data'][0]
        time = np.array(ep_data['time'])
        
        # 24小时调度图
        plot_daily_schedule(
            time=time,
            wt=np.array(ep_data['wt']),
            pv=np.array(ep_data['pv']),
            load=np.array(ep_data['load']),
            p_dg=np.array(ep_data['p_dg']),
            p_ch=np.array(ep_data['p_ch']),
            p_dis=np.array(ep_data['p_dis']),
            p_grid_in=np.array(ep_data['p_grid_in']),
            p_grid_out=np.array(ep_data['p_grid_out']),
            p_curt=np.array(ep_data['p_curt']),
            soc=np.array(ep_data['soc']),
            save_path=f"{save_dir}/{prefix}_schedule.png",
            title="24-Hour Microgrid Schedule"
        )
        
        # SOC轨迹图
        plot_soc_trajectory(
            time=time,
            soc=np.array(ep_data['soc']),
            save_path=f"{save_dir}/{prefix}_soc.png",
            title="Battery SOC Trajectory"
        )
        
        # 功率平衡图
        generation = np.array(ep_data['wt']) + np.array(ep_data['pv']) + np.array(ep_data['p_dg']) + np.array(ep_data['p_dis'])
        consumption = np.array(ep_data['load']) + np.array(ep_data['p_ch']) + np.array(ep_data['p_grid_out'])
        plot_power_balance(
            time=time,
            generation=generation,
            consumption=consumption,
            save_path=f"{save_dir}/{prefix}_balance.png",
            title="Power Balance (Generation vs Consumption)"
        )
        
        # 成本分解图
        if 'eco_cost' in ep_data and 'env_cost' in ep_data:
            total_eco = sum(ep_data['eco_cost'])
            total_env = sum(ep_data['env_cost'])
            plot_cost_breakdown(
                eco_cost=total_eco,
                env_cost=total_env,
                save_path=f"{save_dir}/{prefix}_cost.png",
                title="Daily Cost Breakdown"
            )
    
    # 绘制奖励分布图
    if 'episode_rewards' in results:
        plt.figure(figsize=(10, 6))
        plt.hist(results['episode_rewards'], bins=20, alpha=0.7, color='blue', edgecolor='black')
        plt.axvline(results['mean_reward'], color='red', linestyle='--', 
                   linewidth=2, label=f"Mean: {results['mean_reward']:.2f}")
        plt.xlabel('Episode Reward')
        plt.ylabel('Frequency')
        plt.title('Reward Distribution Across Episodes')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(f"{save_dir}/{prefix}_reward_dist.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"奖励分布图已保存到: {save_dir}/{prefix}_reward_dist.png")
    
    print(f"\n所有可视化结果已保存到: {save_dir}")


if __name__ == '__main__':
    # 测试可视化功能
    print("可视化模块测试...")
    
    # 生成测试数据
    time = np.arange(24)
    wt = np.random.uniform(2, 8, 24)
    pv = np.random.uniform(0, 5, 24)
    load = np.random.uniform(5, 12, 24)
    p_dg = np.random.uniform(2, 6, 24)
    p_ch = np.random.uniform(0, 3, 24)
    p_dis = np.random.uniform(0, 3, 24)
    p_grid_in = np.random.uniform(0, 2, 24)
    p_grid_out = np.random.uniform(0, 1, 24)
    p_curt = np.random.uniform(0, 0.5, 24)
    soc = np.linspace(0.6, 0.5, 24)
    
    # 测试各个函数
    plot_daily_schedule(time, wt, pv, load, p_dg, p_ch, p_dis, 
                       p_grid_in, p_grid_out, p_curt, soc,
                       save_path="./test_visualizations/schedule.png")
    
    plot_soc_trajectory(time, soc, save_path="./test_visualizations/soc.png")
    
    generation = wt + pv + p_dg + p_dis
    consumption = load + p_ch + p_grid_out
    plot_power_balance(time, generation, consumption, 
                      save_path="./test_visualizations/balance.png")
    
    plot_cost_breakdown(1000, 500, save_path="./test_visualizations/cost.png")
    
    print("测试完成！")
