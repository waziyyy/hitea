#!/usr/bin/env python3
"""
将 TikZ 模型框架图转换为 SVG 矢量图
使用 matplotlib 和 svgwrite 生成
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, ConnectionPatch
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Liberation Sans']
plt.rcParams['axes.unicode_minus'] = False

# 创建图形
fig, ax = plt.subplots(1, 1, figsize=(16, 10))
ax.set_xlim(0, 16)
ax.set_ylim(0, 10)
ax.axis('off')

# 定义颜色
color_input = '#90EE90'  # 浅绿色
color_process = '#FFA500'  # 橙色
color_main = '#87CEEB'  # 天蓝色
color_output = '#FFB6C1'  # 浅粉色

# 定义节点位置
# 输入层（左侧）
x_left = 1
y_name = 7.5
y_graph = 6
y_time = 4.5

# 处理层（中间）
x_mid_left = 5
x_mid_right = 8.5
y_gat = 7.5
y_gau = 6.5
y_proj = 5.5
y_time2vec = 4.5
y_time_proj = 4.5

# 融合层和输出层（右侧）
x_fusion = 11.5
x_output = 14
y_fusion = 6
y_output = 6
y_loss = 4

# 绘制输入节点
def draw_box(ax, x, y, width, height, text, color, text_size=9):
    """绘制带文本的矩形框"""
    box = FancyBboxPatch((x-width/2, y-height/2), width, height,
                        boxstyle="round,pad=0.1", 
                        facecolor=color, edgecolor='black', linewidth=1.5)
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center', fontsize=text_size, 
            family='sans-serif', weight='normal')

# 输入层
draw_box(ax, x_left, y_name, 2.5, 1.2, 
         '名称嵌入\n(Name Embeddings)\n[N, 64]', color_input, 8)
draw_box(ax, x_left, y_graph, 2.5, 1.2, 
         '图结构\n(Graph Structure)\nedge_index, edge_attr', color_input, 8)
draw_box(ax, x_left, y_time, 2.5, 1.2, 
         '时间嵌入\n(Time Embeddings)\n[N, 352]', color_input, 8)

# 图注意力层
draw_box(ax, x_mid_left, y_gat, 2.5, 1.0, 
         '图注意力层\n(GAT/GATv2/\nTransformer)', color_process, 8)
draw_box(ax, x_mid_left, y_gau, 2.5, 0.8, 
         'GAU 门控\n(可选)', color_process, 8)
draw_box(ax, x_mid_left, y_proj, 2.5, 0.8, 
         '投影层\n(Projection)', color_process, 8)

# Time2Vec 处理
draw_box(ax, x_mid_left, y_time2vec, 2.5, 0.8, 
         'Time2Vec\n编码器', color_process, 8)
draw_box(ax, x_mid_right, y_time_proj, 2.5, 0.8, 
         '时间特征\n投影', color_process, 8)

# 融合层
draw_box(ax, x_fusion, y_fusion, 3.0, 1.5, 
         '加权融合\nWeighted Fusion\n$h_{final} = (1-\\alpha)h_{struct} + \\alpha h_{time}$', 
         color_main, 8)

# 输出层
draw_box(ax, x_output, y_output, 2.5, 1.0, 
         '输出嵌入\n(Output Embeddings)\n[N, 64]', color_output, 8)
draw_box(ax, x_output, y_loss, 2.5, 0.8, 
         'InfoNCE Loss', color_output, 8)

# 绘制箭头
def draw_arrow(ax, x1, y1, x2, y2, style='->'):
    """绘制箭头"""
    arrow = FancyArrowPatch((x1, y1), (x2, y2),
                           arrowstyle='->', mutation_scale=20,
                           linewidth=1.5, color='black')
    ax.add_patch(arrow)

# 连接线
# 输入到图注意力
draw_arrow(ax, x_left + 1.25, y_name, x_mid_left - 1.25, y_gat)
draw_arrow(ax, x_left + 1.25, y_graph, x_mid_left - 1.25, y_gat)

# 图注意力内部连接
draw_arrow(ax, x_mid_left, y_gat - 0.5, x_mid_left, y_gau + 0.4)
draw_arrow(ax, x_mid_left, y_gau - 0.4, x_mid_left, y_proj + 0.4)

# 时间处理
draw_arrow(ax, x_left + 1.25, y_time, x_mid_left - 1.25, y_time2vec)
draw_arrow(ax, x_mid_left + 1.25, y_time2vec, x_mid_right - 1.25, y_time_proj)

# 到融合层
draw_arrow(ax, x_mid_left + 1.25, y_proj, x_fusion - 1.5, y_fusion)
draw_arrow(ax, x_mid_right + 1.25, y_time_proj, x_fusion - 1.5, y_fusion - 0.3)

# 到输出
draw_arrow(ax, x_fusion + 1.5, y_fusion, x_output - 1.25, y_output)
draw_arrow(ax, x_output, y_output - 0.5, x_output, y_loss + 0.4)

# 标注
ax.text(x_mid_left, y_gat + 0.8, '多头注意力', ha='center', va='bottom', 
        fontsize=8, style='italic')
ax.text(x_mid_left, y_time2vec + 0.6, '周期性编码', ha='center', va='bottom', 
        fontsize=8, style='italic')

# 背景框
from matplotlib.patches import Rectangle
# GraphEncoder 背景框
rect1 = Rectangle((x_mid_left - 1.5, y_proj - 0.5), 2.5, 2.5, 
                 linewidth=1.5, edgecolor='blue', facecolor='none', 
                 linestyle='--', alpha=0.5)
ax.add_patch(rect1)
ax.text(x_mid_left, y_proj + 2.2, 'GraphEncoder', ha='center', va='bottom', 
        fontsize=8, color='blue', weight='bold')

# 时序处理背景框
rect2 = Rectangle((x_mid_left - 1.5, y_time2vec - 0.5), 4.0, 1.0, 
                 linewidth=1.5, edgecolor='orange', facecolor='none', 
                 linestyle='--', alpha=0.5)
ax.add_patch(rect2)
ax.text(x_mid_left + 1.0, y_time2vec + 0.6, '时序处理', ha='center', va='bottom', 
        fontsize=8, color='orange', weight='bold')

# 保存为 SVG
output_file = 'MODEL_FRAMEWORK.svg'
plt.savefig(output_file, format='svg', bbox_inches='tight', dpi=300)
print(f"✓ SVG 矢量图已保存到: {output_file}")

# 同时保存为 PDF（也是矢量格式）
output_file_pdf = 'MODEL_FRAMEWORK.pdf'
plt.savefig(output_file_pdf, format='pdf', bbox_inches='tight', dpi=300)
print(f"✓ PDF 矢量图已保存到: {output_file_pdf}")

plt.close()




