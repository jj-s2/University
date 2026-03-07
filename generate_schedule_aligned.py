"""
生成24小时调度预测 - 对齐PDF建模版本
使用训练好的PPO模型和LSTM气候预测器
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from integrated_microgrid_system.system_core_aligned import (
    IntegratedMicrogridSystemAligned,
    SystemConfig
)


def generate_schedule_forecast():
    """
    生成24小时调度预测
    """
    print("=" * 80)
    print("智能微电网24小时调度预测 - 对齐PDF建模")
    print("=" * 80)
    print(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("-" * 80)
    
    # 创建系统配置
    config = SystemConfig()
    
    # 初始化系统
    print("\n[1/3] 初始化系统...")
    system = IntegratedMicrogridSystemAligned(config)
    
    # 运行24小时仿真
    print("\n[2/3] 运行24小时调度仿真...")
    results = system.run_simulation()
    
    # 保存结果
    print("\n[3/3] 保存结果...")
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_path = f"schedule_aligned_{timestamp}.csv"
    results.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"  ✓ CSV文件已保存: {csv_path}")
    
    # 生成可视化
    print("\n[4/4] 生成可视化图表...")
    generate_visualizations(results, timestamp)
    
    # 打印汇总报告
    print_summary_report(results)
    
    print("\n" + "=" * 80)
    print("调度预测生成完成！")
    print("=" * 80)
    
    return results


def generate_visualizations(df: pd.DataFrame, timestamp: str):
    """
    生成可视化图表
    """
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 创建图表
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))
    fig.suptitle('Microgrid 24-Hour Dispatch Schedule - Aligned to PDF Model', fontsize=16, fontweight='bold')
    
    hours = df['hour'].values
    
    # 1. 功率平衡图
    ax1 = axes[0, 0]
    ax1.plot(hours, df['WT'], label='Wind Power', linewidth=2, color='#1f77b4')
    ax1.plot(hours, df['PV'], label='Solar Power', linewidth=2, color='#ff7f0e')
    ax1.plot(hours, df['P_DG'], label='Diesel Generator', linewidth=2, color='#d62728')
    ax1.plot(hours, df['P_dis'] - df['P_ch'], label='Battery (Discharge-Charge)', linewidth=2, color='#9467bd')
    ax1.plot(hours, df['P_Grid_in'] - df['P_Grid_out'], label='Grid (Import-Export)', linewidth=2, color='#8c564b')
    ax1.plot(hours, df['Load'], label='Load', linewidth=2, linestyle='--', color='#2ca02c')
    ax1.set_xlabel('Hour')
    ax1.set_ylabel('Power (MW)')
    ax1.set_title('Power Balance')
    ax1.legend(loc='upper right', fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(range(0, 24, 2))
    
    # 2. SOC变化
    ax2 = axes[0, 1]
    ax2.plot(hours, df['SOC'] * 100, linewidth=2, color='#2ca02c')
    ax2.axhline(y=20, color='r', linestyle='--', alpha=0.5, label='Min SOC (20%)')
    ax2.axhline(y=80, color='r', linestyle='--', alpha=0.5, label='Max SOC (80%)')
    ax2.fill_between(hours, 20, 80, alpha=0.1, color='green')
    ax2.set_xlabel('Hour')
    ax2.set_ylabel('SOC (%)')
    ax2.set_title('Battery State of Charge (SOC)')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(range(0, 24, 2))
    ax2.set_ylim(0, 100)
    
    # 3. 柴油机启停状态
    ax3 = axes[1, 0]
    colors = ['red' if u == 0 else 'green' for u in df['u_DG']]
    ax3.bar(hours, df['u_DG'], color=colors, alpha=0.7, width=0.8)
    ax3.set_xlabel('Hour')
    ax3.set_ylabel('DG Status (0=Off, 1=On)')
    ax3.set_title('Diesel Generator Operation Status')
    ax3.set_xticks(range(0, 24, 2))
    ax3.set_yticks([0, 1])
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. 电网交互
    ax4 = axes[1, 1]
    grid_import = df['P_Grid_in'].values
    grid_export = -df['P_Grid_out'].values
    ax4.bar(hours, grid_import, label='Import', color='#d62728', alpha=0.7, width=0.8)
    ax4.bar(hours, grid_export, label='Export', color='#2ca02c', alpha=0.7, width=0.8)
    ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax4.set_xlabel('Hour')
    ax4.set_ylabel('Power (MW)')
    ax4.set_title('Grid Interaction')
    ax4.legend(loc='upper right')
    ax4.grid(True, alpha=0.3)
    ax4.set_xticks(range(0, 24, 2))
    
    # 5. 成本分析
    ax5 = axes[2, 0]
    ax5.plot(hours, df['DG_cost'], label='DG Cost', linewidth=2, color='#d62728')
    ax5.plot(hours, df['ESS_cost'], label='ESS Cost', linewidth=2, color='#9467bd')
    ax5.plot(hours, df['grid_cost'], label='Grid Cost', linewidth=2, color='#8c564b')
    ax5.plot(hours, df['env_cost'], label='Env Cost', linewidth=2, color='#e377c2')
    ax5.set_xlabel('Hour')
    ax5.set_ylabel('Cost (Yuan)')
    ax5.set_title('Cost Breakdown by Component')
    ax5.legend(loc='upper right', fontsize=8)
    ax5.grid(True, alpha=0.3)
    ax5.set_xticks(range(0, 24, 2))
    
    # 6. 可再生能源发电
    ax6 = axes[2, 1]
    renewable_total = df['WT'] + df['PV']
    ax6.fill_between(hours, 0, renewable_total, alpha=0.3, color='green', label='Renewable Generation')
    ax6.plot(hours, renewable_total, linewidth=2, color='green')
    ax6.plot(hours, df['Load'], label='Load', linewidth=2, linestyle='--', color='#2ca02c')
    ax6.set_xlabel('Hour')
    ax6.set_ylabel('Power (MW)')
    ax6.set_title('Renewable Energy Generation vs Load')
    ax6.legend(loc='upper right')
    ax6.grid(True, alpha=0.3)
    ax6.set_xticks(range(0, 24, 2))
    
    plt.tight_layout()
    
    # 保存图表
    png_path = f"schedule_aligned_{timestamp}.png"
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ 图表已保存: {png_path}")
    
    plt.close()


def print_summary_report(df: pd.DataFrame):
    """
    打印汇总报告
    """
    print("\n" + "=" * 80)
    print("调度预测汇总报告")
    print("=" * 80)
    
    # 基本统计
    total_cost = df['total_cost'].sum()
    total_dg_cost = df['DG_cost'].sum()
    total_ess_cost = df['ESS_cost'].sum()
    total_grid_cost = df['grid_cost'].sum()
    total_env_cost = df['env_cost'].sum()
    
    total_wt = df['WT'].sum()
    total_pv = df['PV'].sum()
    total_renewable = total_wt + total_pv
    total_load = df['Load'].sum()
    
    total_dg_output = df['P_DG'].sum()
    total_discharge = df['P_dis'].sum()
    total_charge = df['P_ch'].sum()
    total_grid_import = df['P_Grid_in'].sum()
    total_grid_export = df['P_Grid_out'].sum()
    total_curtailment = df['P_curt'].sum()
    
    # 柴油机运行统计
    dg_running_hours = df['u_DG'].sum()
    dg_startup_count = sum(1 for i in range(1, len(df)) if df['u_DG'].iloc[i] == 1 and df['u_DG'].iloc[i-1] == 0)
    
    print(f"\n【成本分析】")
    print(f"  总运行成本: {total_cost:,.2f} 元")
    print(f"    - 柴油机成本: {total_dg_cost:,.2f} 元 ({total_dg_cost/total_cost*100:.1f}%)")
    print(f"    - 储能成本: {total_ess_cost:,.2f} 元 ({total_ess_cost/total_cost*100:.1f}%)")
    print(f"    - 电网交互成本: {total_grid_cost:,.2f} 元 ({total_grid_cost/total_cost*100:.1f}%)")
    print(f"    - 环境成本: {total_env_cost:,.2f} 元 ({total_env_cost/total_cost*100:.1f}%)")
    print(f"  平均小时成本: {total_cost/24:,.2f} 元/h")
    
    print(f"\n【能源分析】")
    print(f"  总负荷需求: {total_load:,.2f} MWh")
    print(f"  可再生能源发电: {total_renewable:,.2f} MWh")
    print(f"    - 风电: {total_wt:,.2f} MWh ({total_wt/total_renewable*100:.1f}%)")
    print(f"    - 光伏: {total_pv:,.2f} MWh ({total_pv/total_renewable*100:.1f}%)")
    print(f"  可再生能源占比: {total_renewable/total_load*100:.1f}%")
    print(f"  弃电量: {total_curtailment:,.2f} MWh ({total_curtailment/total_renewable*100:.1f}%)")
    
    print(f"\n【设备运行】")
    print(f"  柴油机:")
    print(f"    - 总出力: {total_dg_output:,.2f} MWh")
    print(f"    - 运行小时数: {dg_running_hours:.0f} h")
    print(f"    - 启动次数: {dg_startup_count} 次")
    print(f"    - 平均出力: {df[df['u_DG']==1]['P_DG'].mean():.2f} MW")
    print(f"  储能:")
    print(f"    - 总放电: {total_discharge:,.2f} MWh")
    print(f"    - 总充电: {total_charge:,.2f} MWh")
    print(f"    - 净放电: {total_discharge-total_charge:,.2f} MWh")
    print(f"    - 初始SOC: {df['SOC'].iloc[0]*100:.1f}%")
    print(f"    - 最终SOC: {df['SOC'].iloc[-1]*100:.1f}%")
    print(f"  电网交互:")
    print(f"    - 总购电: {total_grid_import:,.2f} MWh")
    print(f"    - 总售电: {total_grid_export:,.2f} MWh")
    print(f"    - 净购电: {total_grid_import-total_grid_export:,.2f} MWh")
    
    print(f"\n【约束满足情况】")
    soc_violations = ((df['SOC'] < 0.2) | (df['SOC'] > 0.8)).sum()
    print(f"  SOC越界次数: {soc_violations} 次")
    
    power_balance = df['WT'] + df['PV'] + df['P_DG'] + df['P_dis'] + df['P_Grid_in'] - df['P_ch'] - df['P_Grid_out'] - df['Load']
    imbalance_hours = (abs(power_balance) > 0.1).sum()
    print(f"  功率不平衡时段: {imbalance_hours} 小时")
    
    print("=" * 80)


if __name__ == '__main__':
    # 生成调度预测
    results = generate_schedule_forecast()
