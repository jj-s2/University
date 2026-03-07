import matplotlib.pyplot as plt
import numpy as np
import matplotlib.font_manager as fm

# ========== 字体设置 ==========
# 尝试查找系统中的中文字体
chinese_fonts = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'WenQuanYi Micro Hei', 'Noto Sans CJK SC']
font_found = None

for font_name in chinese_fonts:
    try:
        plt.rcParams['font.sans-serif'] = [font_name] + plt.rcParams['font.sans-serif']
        plt.rcParams['axes.unicode_minus'] = False
        # 测试字体是否可用
        fig_test, ax_test = plt.subplots(figsize=(1, 1))
        ax_test.text(0.5, 0.5, '测试', fontsize=12)
        plt.close(fig_test)
        font_found = font_name
        break
    except:
        continue

if font_found:
    plt.rcParams['font.sans-serif'] = [font_found]
else:
    # 如果找不到中文字体，使用默认字体但英文显示
    print("警告：未找到中文字体，将使用英文标签")

plt.rcParams['axes.unicode_minus'] = False

# ========== 配色方案 ==========
COLORS = {
    'primary': '#1f77b4',      # 主色-蓝色
    'secondary': '#ff7f0e',    # 辅助色-橙色
    'accent1': '#2ca02c',      # 强调色-绿色
    'accent2': '#d62728',      # 强调色-红色
    'accent3': '#9467bd',      # 紫色
    'background': '#f8f9fa',   # 背景色
    'text': '#333333',         # 文字色
    'grid': '#e0e0e0',         # 网格色
    'price': '#3498db',        # 售价柱颜色
    'cost': '#e74c3c',         # 成本柱颜色
    'margin': '#f39c12',       # 毛利率标签颜色
    'profit': '#27ae60'        # 利润色
}

# ========== 数据准备 ==========
products = ['WE SOUND\n家庭款 (10㎡)', 'WE SOUND\n院线款 (100㎡)', 'ART SOUND\n壁画音响']
products_short = ['家庭款', '院线款', '壁画款']
prices = [1.5, 15, 0.12]
costs = [0.605, 5.2, 0.045]
margins = [p - c for p, c in zip(prices, costs)]
margin_rates = [(p-c)/p*100 for p, c in zip(prices, costs)]

# ========== 创建图形 ==========
fig, ax = plt.subplots(figsize=(14, 9), facecolor='white')
ax.set_facecolor('white')

# 设置柱状图位置
x = np.arange(len(products))
width = 0.35

# 绘制渐变效果的柱状图
bars1 = ax.bar(x - width/2, prices, width, label='售价 (ASP)', 
               color=COLORS['price'], alpha=0.85, edgecolor='white', linewidth=2)
bars2 = ax.bar(x + width/2, costs, width, label='单位成本 (COGS)', 
               color=COLORS['cost'], alpha=0.85, edgecolor='white', linewidth=2)

# 添加毛利区域填充（售价和成本之间的区域）
for i, (p, c) in enumerate(zip(prices, costs)):
    ax.fill_between([i - width/2 - 0.02, i + width/2 + 0.02], [c, c], [p, p], 
                    alpha=0.15, color=COLORS['profit'])

# ========== 添加标签和数值 ==========
for i, (p, c, m, mr) in enumerate(zip(prices, costs, margins, margin_rates)):
    # 毛利率标签（顶部带背景）
    y_pos = max(p, c) + 0.8
    ax.annotate(f'毛利率 {mr:.1f}%', 
                xy=(i, y_pos), xytext=(0, 5),
                textcoords='offset points',
                ha='center', va='bottom', 
                fontsize=11, fontweight='bold', color=COLORS['margin'],
                bbox=dict(boxstyle='round,pad=0.4', facecolor='#fff9e6', 
                         edgecolor=COLORS['margin'], alpha=0.95, linewidth=1.5))
    
    # 单客毛利标签（柱体之间）
    mid_y = (p + c) / 2
    ax.annotate(f'毛利\n{m:.2f}万', 
                xy=(i, mid_y),
                ha='center', va='center', 
                fontsize=10, color='white', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor=COLORS['profit'], 
                         edgecolor='white', alpha=0.9))
    
    # 利润率指示箭头
    if mr > 60:
        ax.annotate('', xy=(i, p), xytext=(i, c),
                   arrowprops=dict(arrowstyle='<->', color=COLORS['profit'], lw=2))

# 添加柱顶数值标签
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.15,
                f'{height:.2f}万', ha='center', va='bottom', 
                fontsize=10, fontweight='bold', color=COLORS['text'])

# ========== 图表样式设置 ==========
ax.set_ylabel('金额 (万元)', fontsize=13, fontweight='bold', color=COLORS['text'], labelpad=10)
ax.set_title('单元经济模型 (Unit Economics)\n基于文档6.1.4节成本预估', 
             fontsize=16, fontweight='bold', color=COLORS['text'], pad=20)

ax.set_xticks(x)
ax.set_xticklabels(products, fontsize=11, fontweight='medium')

# 图例美化 - 放置在图表下方中央
legend = ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.08), 
                   ncol=2, fontsize=11, framealpha=0.95, 
                   edgecolor=COLORS['grid'], fancybox=True, shadow=True)
legend.get_frame().set_facecolor('white')

# 网格线
ax.grid(axis='y', alpha=0.4, linestyle='--', color=COLORS['grid'], linewidth=0.8)
ax.set_axisbelow(True)

# Y轴范围
ax.set_ylim(0, 18)

# 边框美化
for spine in ax.spines.values():
    spine.set_color(COLORS['grid'])
    spine.set_linewidth(1.2)

# ========== 添加关键指标卡片（左上角） ==========
metrics_text = f"""关键指标摘要

家庭款:  毛利 {margins[0]:.2f}万 | 毛利率 {margin_rates[0]:.1f}%
院线款:  毛利 {margins[1]:.2f}万 | 毛利率 {margin_rates[1]:.1f}%
壁画款:  毛利 {margins[2]:.3f}万 | 毛利率 {margin_rates[2]:.1f}%

平均毛利率: {sum(margin_rates)/3:.1f}%"""

props = dict(boxstyle='round,pad=0.6', facecolor='#f0f7ff', 
             edgecolor='#3498db', alpha=0.95, linewidth=2)
ax.text(0.02, 0.98, metrics_text, transform=ax.transAxes, fontsize=10,
        verticalalignment='top', bbox=props)

# ========== 添加盈亏安全线 ==========
ax.axhline(y=1.0, color=COLORS['profit'], linestyle='--', alpha=0.6, linewidth=2)
ax.text(2.45, 1.15, '盈亏安全线', fontsize=10, color=COLORS['profit'], 
        fontweight='bold', alpha=0.8)

# ========== 添加装饰性元素 ==========
# 添加数据来源标注
ax.text(0.5, -0.12, '数据来源: 文档6.1.4节成本预估', 
        transform=ax.transAxes, ha='center', fontsize=9, 
        color='#888888', style='italic')

plt.tight_layout()
plt.subplots_adjust(bottom=0.12)

# ========== 保存图片 ==========
plt.savefig('unit_economics_model.png', dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.show()

print("✅ 单元经济模型图表已生成！")
print("\n📈 关键指标:")
print("-" * 60)
for p, pr, c, m, mr in zip(products_short, prices, costs, margins, margin_rates):
    print(f"  {p:6s} | 售价: {pr:6.2f}万 | 成本: {c:6.3f}万 | 毛利: {m:6.3f}万 | 毛利率: {mr:5.1f}%")
print("-" * 60)
print(f"  {'平均':6s} | {'':14s} | {'':14s} | {'':14s} | 毛利率: {sum(margin_rates)/3:5.1f}%")
