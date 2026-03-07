"""
生成未来24小时微电网调度预测
包含详细调度计划和专业可视化图表
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns
from datetime import datetime, timedelta

from integrated_microgrid_system.system_core import IntegratedMicrogridSystem, SystemConfig
from lstm_climate_predictor import ClimatePredictor

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
plt.style.use('seaborn-v0_8-darkgrid')


def generate_24h_schedule():
    """生成未来24小时详细调度计划"""
    print(f"\n{'='*80}")
    print("未来24小时微电网调度预测")
    print(f"{'='*80}\n")
    
    # 1. 初始化集成系统
    print("步骤 1: 初始化集成系统...")
    config = SystemConfig(
        ppo_model_path="models/scheme2/best/best_model.zip",
        lstm_model_path="./climate_models/lstm_optimized_20260304_020433/best_model.pth",
        lstm_scaler_path="./climate_models/lstm_optimized_20260304_020433/scalers.pkl"
    )
    
    system = IntegratedMicrogridSystem(config)
    print("✓ 系统初始化完成\n")
    
    # 2. 生成气候预测
    print("步骤 2: 生成气候预测...")
    predictions = system.predict_climate()
    
    if predictions:
        print("✓ 气候预测完成")
        print(f"  风电预测: 均值={predictions['wt'].mean():.3f} MW, 最大={predictions['wt'].max():.3f} MW")
        print(f"  光伏预测: 均值={predictions['pv'].mean():.3f} MW, 最大={predictions['pv'].max():.3f} MW")
        print(f"  负荷预测: 均值={predictions['load'].mean():.3f} MW, 最大={predictions['load'].max():.3f} MW")
    print()
    
    # 3. 运行24小时仿真
    print("步骤 3: 生成24小时调度计划...")
    history = system.run_simulation(n_hours=24)
    print("✓ 调度计划生成完成\n")
    
    # 4. 整理调度数据
    schedule_data = []
    base_time = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    
    for i, record in enumerate(history):
        current_time = base_time + timedelta(hours=i)
        
        schedule_data.append({
            'hour': i,
            'datetime': current_time,
            'time_str': current_time.strftime('%H:%M'),
            # 气候预测
            'wt_pred': predictions['wt'][i] if predictions else 0,
            'pv_pred': predictions['pv'][i] if predictions else 0,
            'load_pred': predictions['load'][i] if predictions else 0,
            # 调度决策
            'p_dg': record['p_dg'],
            'p_ch': record['p_ch'],
            'p_dis': record['p_dis'],
            'p_batt_net': record['p_dis'] - record['p_ch'],
            'soc': record['soc'],
            # 计算其他指标
            'renewable_total': predictions['wt'][i] + predictions['pv'][i] if predictions else 0,
            'net_power': (predictions['wt'][i] + predictions['pv'][i] - predictions['load'][i]) if predictions else 0,
        })
    
    schedule_df = pd.DataFrame(schedule_data)
    
    # 5. 打印详细调度计划
    print_detailed_schedule(schedule_df)
    
    # 6. 生成可视化图表
    print("\n步骤 4: 生成可视化图表...")
    create_professional_visualizations(schedule_df, predictions)
    
    # 7. 保存调度数据
    schedule_df.to_csv('./schedule_forecast_24h.csv', index=False, encoding='utf-8-sig')
    print("✓ 调度数据已保存: ./schedule_forecast_24h.csv")
    
    return schedule_df, predictions


def print_detailed_schedule(schedule_df):
    """打印详细调度计划表"""
    print(f"\n{'='*100}")
    print("详细调度计划表")
    print(f"{'='*100}")
    print(f"{'时间':<8} {'风电':<8} {'光伏':<8} {'负荷':<8} {'柴油机':<8} {'储能':<8} {'SOC':<8} {'任务类型':<15}")
    print("-"*100)
    
    for _, row in schedule_df.iterrows():
        # 确定任务类型
        if row['p_dg'] > 0.1 and row['p_batt_net'] < 0:
            task_type = "柴油机+充电"
        elif row['p_dg'] > 0.1 and row['p_batt_net'] > 0:
            task_type = "柴油机+放电"
        elif row['p_dg'] > 0.1:
            task_type = "柴油机供电"
        elif row['p_batt_net'] > 0:
            task_type = "储能放电"
        elif row['p_batt_net'] < 0:
            task_type = "储能充电"
        else:
            task_type = "可再生能源"
        
        print(f"{row['time_str']:<8} {row['wt_pred']:<8.3f} {row['pv_pred']:<8.3f} "
              f"{row['load_pred']:<8.3f} {row['p_dg']:<8.3f} {row['p_batt_net']:<8.3f} "
              f"{row['soc']:<8.3f} {task_type:<15}")
    
    print("-"*100)
    
    # 统计信息
    print(f"\n调度统计:")
    print(f"  总发电量: 柴油机={schedule_df['p_dg'].sum():.2f} MWh, "
          f"储能放电={schedule_df[schedule_df['p_batt_net']>0]['p_batt_net'].sum():.2f} MWh")
    print(f"  总充电量: 储能充电={abs(schedule_df[schedule_df['p_batt_net']<0]['p_batt_net'].sum()):.2f} MWh")
    print(f"  SOC范围: [{schedule_df['soc'].min():.3f}, {schedule_df['soc'].max():.3f}]")
    print(f"  可再生能源占比: {(schedule_df['renewable_total'].sum() / schedule_df['load_pred'].sum() * 100):.1f}%")
    print(f"{'='*100}\n")


def create_professional_visualizations(schedule_df, predictions):
    """创建专业可视化图表"""
    
    # 创建大图
    fig = plt.figure(figsize=(20, 16))
    gs = GridSpec(4, 2, figure=fig, hspace=0.3, wspace=0.25)
    
    hours = schedule_df['hour'].values
    time_labels = schedule_df['time_str'].values
    
    # 1. 功率调度总览（主图）
    ax1 = fig.add_subplot(gs[0, :])
    ax1_twin = ax1.twinx()
    
    # 绘制功率曲线
    line1 = ax1.plot(hours, schedule_df['wt_pred'], 'b-', linewidth=2, 
                     marker='o', markersize=4, label='风电预测', alpha=0.8)
    line2 = ax1.plot(hours, schedule_df['pv_pred'], 'orange', linewidth=2, 
                     marker='s', markersize=4, label='光伏预测', alpha=0.8)
    line3 = ax1.plot(hours, schedule_df['load_pred'], 'r-', linewidth=2, 
                     marker='^', markersize=4, label='负荷预测', alpha=0.8)
    line4 = ax1.plot(hours, schedule_df['p_dg'], 'purple', linewidth=2, 
                     marker='d', markersize=4, label='柴油机功率', alpha=0.8)
    
    # 绘制储能（使用柱状图）
    colors = ['green' if x > 0 else 'red' for x in schedule_df['p_batt_net']]
    ax1.bar(hours, schedule_df['p_batt_net'], alpha=0.3, color=colors, 
            label='储能功率(正=放电)', width=0.6)
    
    # SOC曲线
    line5 = ax1_twin.plot(hours, schedule_df['soc'], 'g--', linewidth=2, 
                          marker='*', markersize=6, label='SOC', alpha=0.8)
    ax1_twin.axhline(y=0.2, color='red', linestyle=':', alpha=0.5, label='SOC下限')
    ax1_twin.axhline(y=0.8, color='red', linestyle=':', alpha=0.5, label='SOC上限')
    ax1_twin.fill_between(hours, 0.2, 0.8, alpha=0.1, color='green')
    
    ax1.set_xlabel('时间 (小时)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('功率 (MW)', fontsize=12, fontweight='bold')
    ax1_twin.set_ylabel('SOC', fontsize=12, fontweight='bold', color='green')
    ax1.set_title('未来24小时微电网调度总览', fontsize=14, fontweight='bold', pad=15)
    ax1.set_xticks(hours[::2])
    ax1.set_xticklabels(time_labels[::2], rotation=45)
    ax1.grid(True, alpha=0.3)
    ax1_twin.tick_params(axis='y', labelcolor='green')
    
    # 合并图例
    lines = line1 + line2 + line3 + line4 + line5
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left', fontsize=9, ncol=3)
    
    # 2. 任务类型分布（饼图）
    ax2 = fig.add_subplot(gs[1, 0])
    
    task_types = []
    for _, row in schedule_df.iterrows():
        if row['p_dg'] > 0.1 and row['p_batt_net'] < -0.05:
            task_types.append('柴油机+充电')
        elif row['p_dg'] > 0.1 and row['p_batt_net'] > 0.05:
            task_types.append('柴油机+放电')
        elif row['p_dg'] > 0.1:
            task_types.append('柴油机供电')
        elif row['p_batt_net'] > 0.05:
            task_types.append('储能放电')
        elif row['p_batt_net'] < -0.05:
            task_types.append('储能充电')
        else:
            task_types.append('可再生能源')
    
    task_counts = pd.Series(task_types).value_counts()
    colors_pie = plt.cm.Set3(np.linspace(0, 1, len(task_counts)))
    
    wedges, texts, autotexts = ax2.pie(task_counts.values, labels=task_counts.index, 
                                        autopct='%1.1f%%', colors=colors_pie,
                                        textprops={'fontsize': 10})
    ax2.set_title('任务类型分布', fontsize=12, fontweight='bold', pad=15)
    
    # 3. 资源利用率趋势
    ax3 = fig.add_subplot(gs[1, 1])
    
    # 计算各资源利用率
    wt_util = schedule_df['wt_pred'] / 0.4 * 100  # 假设最大0.4MW
    pv_util = schedule_df['pv_pred'] / 0.5 * 100  # 假设最大0.5MW
    dg_util = schedule_df['p_dg'] / 0.5 * 100     # 假设最大0.5MW
    batt_util = np.abs(schedule_df['p_batt_net']) / 0.5 * 100  # 假设最大0.5MW
    
    ax3.plot(hours, wt_util, 'b-', linewidth=2, marker='o', label='风电利用率', alpha=0.8)
    ax3.plot(hours, pv_util, 'orange', linewidth=2, marker='s', label='光伏利用率', alpha=0.8)
    ax3.plot(hours, dg_util, 'purple', linewidth=2, marker='d', label='柴油机利用率', alpha=0.8)
    ax3.plot(hours, batt_util, 'green', linewidth=2, marker='*', label='储能利用率', alpha=0.8)
    
    ax3.set_xlabel('时间 (小时)', fontsize=11, fontweight='bold')
    ax3.set_ylabel('利用率 (%)', fontsize=11, fontweight='bold')
    ax3.set_title('资源利用率趋势', fontsize=12, fontweight='bold', pad=15)
    ax3.set_xticks(hours[::2])
    ax3.set_xticklabels(time_labels[::2], rotation=45)
    ax3.legend(loc='upper right', fontsize=9)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(0, 100)
    
    # 4. 净功率与供需平衡
    ax4 = fig.add_subplot(gs[2, 0])
    
    net_power = schedule_df['renewable_total'] - schedule_df['load_pred']
    ax4.plot(hours, net_power, 'c-', linewidth=2, marker='o', label='净功率(可再生-负荷)')
    ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax4.fill_between(hours, 0, net_power, where=(net_power > 0), 
                     alpha=0.3, color='green', label='功率盈余')
    ax4.fill_between(hours, 0, net_power, where=(net_power < 0), 
                     alpha=0.3, color='red', label='功率缺额')
    
    ax4.set_xlabel('时间 (小时)', fontsize=11, fontweight='bold')
    ax4.set_ylabel('净功率 (MW)', fontsize=11, fontweight='bold')
    ax4.set_title('供需平衡分析', fontsize=12, fontweight='bold', pad=15)
    ax4.set_xticks(hours[::2])
    ax4.set_xticklabels(time_labels[::2], rotation=45)
    ax4.legend(loc='upper right', fontsize=9)
    ax4.grid(True, alpha=0.3)
    
    # 5. SOC变化与充放电状态
    ax5 = fig.add_subplot(gs[2, 1])
    
    # SOC曲线
    ax5.plot(hours, schedule_df['soc'], 'g-', linewidth=3, marker='o', 
             markersize=6, label='SOC', alpha=0.9)
    ax5.axhline(y=0.2, color='red', linestyle='--', alpha=0.7, linewidth=2, label='安全下限')
    ax5.axhline(y=0.8, color='red', linestyle='--', alpha=0.7, linewidth=2, label='安全上限')
    ax5.fill_between(hours, 0.2, 0.8, alpha=0.1, color='green', label='安全区间')
    
    # 标记充放电时段
    for i, row in schedule_df.iterrows():
        if row['p_batt_net'] > 0.05:
            ax5.scatter(row['hour'], row['soc'], color='red', s=100, 
                       marker='v', zorder=5, alpha=0.7)
        elif row['p_batt_net'] < -0.05:
            ax5.scatter(row['hour'], row['soc'], color='blue', s=100, 
                       marker='^', zorder=5, alpha=0.7)
    
    ax5.set_xlabel('时间 (小时)', fontsize=11, fontweight='bold')
    ax5.set_ylabel('SOC', fontsize=11, fontweight='bold')
    ax5.set_title('电池SOC变化与充放电状态', fontsize=12, fontweight='bold', pad=15)
    ax5.set_xticks(hours[::2])
    ax5.set_xticklabels(time_labels[::2], rotation=45)
    ax5.legend(loc='best', fontsize=9)
    ax5.grid(True, alpha=0.3)
    ax5.set_ylim(0, 1)
    
    # 添加图例说明
    discharge_patch = mpatches.Patch(color='red', label='放电时段')
    charge_patch = mpatches.Patch(color='blue', label='充电时段')
    
    # 6. 关键时间节点甘特图
    ax6 = fig.add_subplot(gs[3, :])
    
    # 定义关键任务
    tasks = [
        ('柴油机运行', schedule_df['p_dg'] > 0.1, '#FF6B6B'),
        ('储能放电', schedule_df['p_batt_net'] > 0.05, '#4ECDC4'),
        ('储能充电', schedule_df['p_batt_net'] < -0.05, '#45B7D1'),
        ('光伏高峰', schedule_df['pv_pred'] > schedule_df['pv_pred'].quantile(0.7), '#FFA07A'),
        ('负荷高峰', schedule_df['load_pred'] > schedule_df['load_pred'].quantile(0.7), '#98D8C8'),
    ]
    
    y_pos = np.arange(len(tasks))
    
    for i, (task_name, condition, color) in enumerate(tasks):
        periods = schedule_df[condition]
        if len(periods) > 0:
            # 合并连续时段
            start_hour = None
            for _, row in periods.iterrows():
                if start_hour is None:
                    start_hour = row['hour']
                    end_hour = row['hour']
                elif row['hour'] == end_hour + 1:
                    end_hour = row['hour']
                else:
                    ax6.barh(i, end_hour - start_hour + 1, left=start_hour, 
                            height=0.6, color=color, alpha=0.8, edgecolor='black', linewidth=0.5)
                    start_hour = row['hour']
                    end_hour = row['hour']
            
            # 绘制最后一个时段
            if start_hour is not None:
                ax6.barh(i, end_hour - start_hour + 1, left=start_hour, 
                        height=0.6, color=color, alpha=0.8, edgecolor='black', linewidth=0.5)
    
    ax6.set_yticks(y_pos)
    ax6.set_yticklabels([t[0] for t in tasks], fontsize=10)
    ax6.set_xlabel('时间 (小时)', fontsize=12, fontweight='bold')
    ax6.set_title('关键任务时间安排（甘特图）', fontsize=12, fontweight='bold', pad=15)
    ax6.set_xticks(hours)
    ax6.set_xticklabels(time_labels, rotation=45, fontsize=9)
    ax6.grid(True, alpha=0.3, axis='x')
    ax6.set_xlim(-0.5, 23.5)
    
    # 添加图例
    legend_elements = [mpatches.Patch(color=t[2], label=t[0]) for t in tasks]
    ax6.legend(handles=legend_elements, loc='upper right', fontsize=9, ncol=5)
    
    # 总标题
    fig.suptitle('微电网24小时调度预测报告', fontsize=18, fontweight='bold', y=0.995)
    
    # 保存图表
    plt.savefig('./schedule_forecast_24h.png', dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    print("✓ 调度预测图表已保存: ./schedule_forecast_24h.png")
    
    # 创建第二个图表：详细分析
    create_detailed_analysis(schedule_df, predictions)
    
    plt.close('all')


def create_detailed_analysis(schedule_df, predictions):
    """创建详细分析图表"""
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('调度计划详细分析', fontsize=16, fontweight='bold')
    
    hours = schedule_df['hour'].values
    
    # 1. 成本分析
    ax = axes[0, 0]
    
    # 假设成本系数
    dg_cost = schedule_df['p_dg'] * 0.5 * 1.5  # 柴油机成本
    grid_cost = np.maximum(0, schedule_df['load_pred'] - schedule_df['renewable_total'] - schedule_df['p_dg']) * 0.385
    total_cost = dg_cost + grid_cost
    
    cumulative_cost = np.cumsum(total_cost)
    
    ax.bar(hours, total_cost, alpha=0.7, color='steelblue', label='小时成本')
    ax_twin = ax.twinx()
    ax_twin.plot(hours, cumulative_cost, 'r-', linewidth=2, marker='o', label='累计成本')
    
    ax.set_xlabel('时间 (小时)', fontsize=11, fontweight='bold')
    ax.set_ylabel('小时成本 (元)', fontsize=11, fontweight='bold')
    ax_twin.set_ylabel('累计成本 (元)', fontsize=11, fontweight='bold', color='red')
    ax.set_title('运行成本分析', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax_twin.tick_params(axis='y', labelcolor='red')
    
    # 2. 可再生能源消纳
    ax = axes[0, 1]
    
    renewable_total = schedule_df['renewable_total']
    load = schedule_df['load_pred']
    
    ax.plot(hours, renewable_total, 'g-', linewidth=2, marker='o', label='可再生能源发电', alpha=0.8)
    ax.plot(hours, load, 'r-', linewidth=2, marker='s', label='负荷需求', alpha=0.8)
    
    # 计算消纳率
    utilization = np.minimum(renewable_total, load) / renewable_total * 100
    utilization = np.where(renewable_total > 0, utilization, 100)
    
    ax_twin = ax.twinx()
    ax_twin.fill_between(hours, utilization, alpha=0.3, color='green', label='消纳率')
    ax_twin.plot(hours, utilization, 'g--', linewidth=1, alpha=0.8)
    
    ax.set_xlabel('时间 (小时)', fontsize=11, fontweight='bold')
    ax.set_ylabel('功率 (MW)', fontsize=11, fontweight='bold')
    ax_twin.set_ylabel('消纳率 (%)', fontsize=11, fontweight='bold', color='green')
    ax.set_title('可再生能源消纳分析', fontsize=12, fontweight='bold')
    ax.legend(loc='upper left', fontsize=9)
    ax_twin.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    
    # 3. 功率分布直方图
    ax = axes[1, 0]
    
    power_data = {
        '风电': schedule_df['wt_pred'],
        '光伏': schedule_df['pv_pred'],
        '柴油机': schedule_df['p_dg'],
        '储能放电': schedule_df[schedule_df['p_batt_net'] > 0]['p_batt_net'],
        '储能充电': abs(schedule_df[schedule_df['p_batt_net'] < 0]['p_batt_net'])
    }
    
    colors_hist = ['blue', 'orange', 'purple', 'green', 'red']
    
    for i, (name, data) in enumerate(power_data.items()):
        if len(data) > 0:
            ax.hist(data, bins=12, alpha=0.5, label=name, color=colors_hist[i], edgecolor='black')
    
    ax.set_xlabel('功率 (MW)', fontsize=11, fontweight='bold')
    ax.set_ylabel('频次', fontsize=11, fontweight='bold')
    ax.set_title('功率分布统计', fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    
    # 4. 关键指标仪表盘
    ax = axes[1, 1]
    ax.axis('off')
    
    # 计算关键指标
    total_generation = schedule_df['renewable_total'].sum() + schedule_df['p_dg'].sum()
    renewable_ratio = schedule_df['renewable_total'].sum() / total_generation * 100
    avg_soc = schedule_df['soc'].mean()
    dg_runtime = len(schedule_df[schedule_df['p_dg'] > 0.1])
    total_cost = np.sum(schedule_df['p_dg'] * 0.5 * 1.5)
    
    metrics = [
        f"总发电量: {total_generation:.2f} MWh",
        f"可再生能源占比: {renewable_ratio:.1f}%",
        f"平均SOC: {avg_soc:.3f}",
        f"柴油机运行时长: {dg_runtime} 小时",
        f"预估总成本: ¥{total_cost:.2f}",
        f"储能循环次数: {len(schedule_df[schedule_df['p_batt_net'] > 0])}",
        f"功率缺额时段: {len(schedule_df[schedule_df['net_power'] < 0])} 小时",
        f"功率盈余时段: {len(schedule_df[schedule_df['net_power'] > 0])} 小时",
    ]
    
    y_start = 0.9
    for i, metric in enumerate(metrics):
        ax.text(0.1, y_start - i*0.1, f"• {metric}", 
               fontsize=12, fontweight='bold', 
               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    ax.set_title('关键性能指标', fontsize=12, fontweight='bold', pad=20)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig('./schedule_analysis_detailed.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print("✓ 详细分析图表已保存: ./schedule_analysis_detailed.png")


def main():
    """主函数"""
    try:
        schedule_df, predictions = generate_24h_schedule()
        
        print(f"\n{'='*80}")
        print("调度预测生成完成！")
        print(f"{'='*80}")
        print("\n生成的文件:")
        print("  1. schedule_forecast_24h.csv - 详细调度数据")
        print("  2. schedule_forecast_24h.png - 调度预测总览图")
        print("  3. schedule_analysis_detailed.png - 详细分析图")
        print(f"{'='*80}\n")
        
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
