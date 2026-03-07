"""
系统可视化模块
可视化气候预测结果和微电网调度决策
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
import os
from datetime import datetime

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class SystemVisualizer:
    """
    系统可视化器
    
    功能:
    - 可视化气候预测结果
    - 可视化微电网调度决策
    - 可视化系统运行状态
    - 生成综合报告
    """
    
    def __init__(self, output_dir: str = './visualizations'):
        """
        初始化可视化器
        
        Args:
            output_dir: 输出目录
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # 设置样式
        sns.set_style("whitegrid")
        plt.style.use('seaborn-v0_8-darkgrid')
    
    def plot_climate_predictions(
        self,
        predictions: Dict[str, np.ndarray],
        actuals: Optional[Dict[str, np.ndarray]] = None,
        save_path: Optional[str] = None
    ):
        """
        绘制气候预测结果
        
        Args:
            predictions: 预测结果字典
            actuals: 实际值字典（可选）
            save_path: 保存路径
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('气候预测结果', fontsize=16, fontweight='bold')
        
        hours = np.arange(24)
        
        # 风电预测
        ax = axes[0, 0]
        ax.plot(hours, predictions['wt'], 'b-', linewidth=2, label='预测值')
        if actuals is not None:
            ax.plot(hours, actuals['wt'], 'r--', linewidth=2, label='实际值')
        ax.set_xlabel('小时')
        ax.set_ylabel('风电功率 (MW)')
        ax.set_title('风电功率预测')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 光伏预测
        ax = axes[0, 1]
        ax.plot(hours, predictions['pv'], 'g-', linewidth=2, label='预测值')
        if actuals is not None:
            ax.plot(hours, actuals['pv'], 'r--', linewidth=2, label='实际值')
        ax.set_xlabel('小时')
        ax.set_ylabel('光伏功率 (MW)')
        ax.set_title('光伏功率预测')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 负荷预测
        ax = axes[1, 0]
        ax.plot(hours, predictions['load'], 'm-', linewidth=2, label='预测值')
        if actuals is not None:
            ax.plot(hours, actuals['load'], 'r--', linewidth=2, label='实际值')
        ax.set_xlabel('小时')
        ax.set_ylabel('负荷 (MW)')
        ax.set_title('负荷预测')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 净功率（发电-负荷）
        ax = axes[1, 1]
        net_power = predictions['wt'] + predictions['pv'] - predictions['load']
        ax.plot(hours, net_power, 'c-', linewidth=2, label='净功率')
        ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        ax.fill_between(hours, 0, net_power, where=(net_power > 0), 
                        alpha=0.3, color='green', label='功率盈余')
        ax.fill_between(hours, 0, net_power, where=(net_power < 0), 
                        alpha=0.3, color='red', label='功率缺额')
        ax.set_xlabel('小时')
        ax.set_ylabel('净功率 (MW)')
        ax.set_title('净功率预测')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"气候预测图已保存: {save_path}")
        else:
            plt.savefig(os.path.join(self.output_dir, 'climate_predictions.png'), 
                       dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def plot_scheduling_decisions(
        self,
        history: List[Dict],
        save_path: Optional[str] = None
    ):
        """
        绘制调度决策
        
        Args:
            history: 运行历史
            save_path: 保存路径
        """
        # 提取数据
        hours = [h['time'] for h in history]
        p_dg = [h['p_dg'] for h in history]
        p_ch = [h['p_ch'] for h in history]
        p_dis = [h['p_dis'] for h in history]
        soc = [h['soc'] for h in history]
        
        # 电池功率（正为放电，负为充电）
        p_batt = [dis - ch for dis, ch in zip(p_dis, p_ch)]
        
        fig, axes = plt.subplots(3, 1, figsize=(12, 10))
        fig.suptitle('微电网调度决策', fontsize=16, fontweight='bold')
        
        # 功率调度
        ax = axes[0]
        ax.plot(hours, p_dg, 'r-', linewidth=2, label='柴油机', marker='o')
        ax.plot(hours, p_batt, 'b-', linewidth=2, label='电池', marker='s')
        ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        ax.set_ylabel('功率 (MW)')
        ax.set_title('功率调度')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # SOC变化
        ax = axes[1]
        ax.plot(hours, soc, 'g-', linewidth=2, marker='o')
        ax.axhline(y=0.2, color='r', linestyle='--', alpha=0.5, label='SOC下限')
        ax.axhline(y=0.8, color='r', linestyle='--', alpha=0.5, label='SOC上限')
        ax.fill_between(hours, 0.2, 0.8, alpha=0.1, color='green')
        ax.set_ylabel('SOC')
        ax.set_ylim(0, 1)
        ax.set_title('电池SOC变化')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 充放电功率
        ax = axes[2]
        colors = ['green' if p > 0 else 'red' for p in p_batt]
        ax.bar(hours, p_batt, color=colors, alpha=0.7)
        ax.axhline(y=0, color='k', linestyle='-', alpha=0.5)
        ax.set_xlabel('小时')
        ax.set_ylabel('功率 (MW)')
        ax.set_title('电池充放电功率（绿色=放电，红色=充电）')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"调度决策图已保存: {save_path}")
        else:
            plt.savefig(os.path.join(self.output_dir, 'scheduling_decisions.png'), 
                       dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def plot_system_overview(
        self,
        predictions: Dict[str, np.ndarray],
        history: List[Dict],
        save_path: Optional[str] = None
    ):
        """
        绘制系统总览
        
        Args:
            predictions: 预测结果
            history: 运行历史
            save_path: 保存路径
        """
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        fig.suptitle('微电网集成系统运行总览', fontsize=18, fontweight='bold')
        
        hours = np.arange(24)
        
        # 提取历史数据
        hist_hours = [h['time'] for h in history]
        p_dg = [h['p_dg'] for h in history]
        soc = [h['soc'] for h in history]
        
        # 1. 气候预测 - 风电
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(hours, predictions['wt'], 'b-', linewidth=2)
        ax1.set_ylabel('风电 (MW)')
        ax1.set_title('风电预测')
        ax1.grid(True, alpha=0.3)
        
        # 2. 气候预测 - 光伏
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.plot(hours, predictions['pv'], 'g-', linewidth=2)
        ax2.set_ylabel('光伏 (MW)')
        ax2.set_title('光伏预测')
        ax2.grid(True, alpha=0.3)
        
        # 3. 气候预测 - 负荷
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.plot(hours, predictions['load'], 'm-', linewidth=2)
        ax3.set_ylabel('负荷 (MW)')
        ax3.set_title('负荷预测')
        ax3.grid(True, alpha=0.3)
        
        # 4. 可再生能源总发电
        ax4 = fig.add_subplot(gs[1, :2])
        renewable = predictions['wt'] + predictions['pv']
        ax4.plot(hours, renewable, 'c-', linewidth=2, label='可再生能源')
        ax4.plot(hours, predictions['load'], 'r--', linewidth=2, label='负荷')
        ax4.fill_between(hours, renewable, predictions['load'], 
                        where=(renewable >= predictions['load']),
                        alpha=0.3, color='green', label='盈余')
        ax4.fill_between(hours, renewable, predictions['load'], 
                        where=(renewable < predictions['load']),
                        alpha=0.3, color='red', label='缺额')
        ax4.set_ylabel('功率 (MW)')
        ax4.set_title('可再生能源发电 vs 负荷')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. 柴油机调度
        ax5 = fig.add_subplot(gs[1, 2])
        ax5.plot(hist_hours, p_dg, 'r-', linewidth=2, marker='o')
        ax5.set_ylabel('功率 (MW)')
        ax5.set_title('柴油机调度')
        ax5.grid(True, alpha=0.3)
        
        # 6. SOC变化
        ax6 = fig.add_subplot(gs[2, :])
        ax6.plot(hist_hours, soc, 'g-', linewidth=2, marker='o')
        ax6.axhline(y=0.2, color='r', linestyle='--', alpha=0.5)
        ax6.axhline(y=0.8, color='r', linestyle='--', alpha=0.5)
        ax6.fill_between(hist_hours, 0.2, 0.8, alpha=0.1, color='green')
        ax6.set_xlabel('小时')
        ax6.set_ylabel('SOC')
        ax6.set_ylim(0, 1)
        ax6.set_title('电池SOC变化')
        ax6.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"系统总览图已保存: {save_path}")
        else:
            plt.savefig(os.path.join(self.output_dir, 'system_overview.png'), 
                       dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def plot_attention_weights(
        self,
        attention_weights: np.ndarray,
        save_path: Optional[str] = None
    ):
        """
        绘制注意力权重
        
        Args:
            attention_weights: 注意力权重 (batch, seq_len)
            save_path: 保存路径
        """
        fig, ax = plt.subplots(figsize=(12, 4))
        
        # 取第一个样本的注意力权重
        weights = attention_weights[0] if attention_weights.ndim > 1 else attention_weights
        
        hours = np.arange(len(weights))
        ax.bar(hours, weights, color='steelblue', alpha=0.7)
        ax.set_xlabel('历史时间步')
        ax.set_ylabel('注意力权重')
        ax.set_title('LSTM注意力权重分布')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"注意力权重图已保存: {save_path}")
        else:
            plt.savefig(os.path.join(self.output_dir, 'attention_weights.png'), 
                       dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def generate_report(
        self,
        predictions: Dict[str, np.ndarray],
        history: List[Dict],
        metrics: Optional[Dict] = None,
        save_dir: Optional[str] = None
    ):
        """
        生成综合报告
        
        Args:
            predictions: 预测结果
            history: 运行历史
            metrics: 评估指标
            save_dir: 保存目录
        """
        if save_dir is None:
            save_dir = self.output_dir
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_dir = os.path.join(save_dir, f'report_{timestamp}')
        os.makedirs(report_dir, exist_ok=True)
        
        print(f"\n生成可视化报告: {report_dir}")
        
        # 生成各个图表
        self.plot_climate_predictions(
            predictions,
            save_path=os.path.join(report_dir, 'climate_predictions.png')
        )
        
        self.plot_scheduling_decisions(
            history,
            save_path=os.path.join(report_dir, 'scheduling_decisions.png')
        )
        
        self.plot_system_overview(
            predictions,
            history,
            save_path=os.path.join(report_dir, 'system_overview.png')
        )
        
        # 生成统计摘要
        summary = {
            'timestamp': timestamp,
            'predictions_shape': {k: v.shape for k, v in predictions.items()},
            'history_length': len(history),
            'avg_dg_power': np.mean([h['p_dg'] for h in history]),
            'avg_soc': np.mean([h['soc'] for h in history]),
            'min_soc': min([h['soc'] for h in history]),
            'max_soc': max([h['soc'] for h in history]),
        }
        
        if metrics:
            summary['metrics'] = metrics
        
        # 保存摘要
        import json
        with open(os.path.join(report_dir, 'summary.json'), 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"报告生成完成: {report_dir}")
        
        return report_dir
