#!/usr/bin/env python3
"""
可视化训练过程中的相似度退化问题
绘制原始name embedding相似度 vs 训练后嵌入相似度的对比图
"""

import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Liberation Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
sns.set_palette("husl")

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_failed_cases(json_file):
    """加载失败案例数据"""
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data['failed_cases']


def plot_similarity_comparison(failed_cases, output_dir):
    """绘制相似度对比图"""
    
    # 筛选有原始name embedding相似度的案例
    cases_with_orig = [c for c in failed_cases if 'original_name_sim_to_true' in c]
    
    if len(cases_with_orig) == 0:
        print("没有找到原始name embedding相似度数据，跳过绘图")
        return
    
    orig_sims = np.array([c['original_name_sim_to_true'] for c in cases_with_orig])
    trained_sims = np.array([c['similarity_to_true'] for c in cases_with_orig])
    
    # 创建图表
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Training-induced Similarity Degradation in Entity Alignment', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    # 1. 散点图：原始 vs 训练后
    ax1 = axes[0, 0]
    scatter = ax1.scatter(orig_sims, trained_sims, alpha=0.6, s=30, 
                         c=trained_sims - orig_sims, cmap='RdBu_r', 
                         edgecolors='black', linewidths=0.5)
    ax1.axhline(y=0, color='r', linestyle='--', linewidth=1.5, label='Zero similarity')
    ax1.axvline(x=0, color='r', linestyle='--', linewidth=1.5)
    ax1.plot([-1, 1], [-1, 1], 'g--', alpha=0.5, linewidth=1, label='y=x (no change)')
    ax1.set_xlabel('Original Name Embedding Similarity', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Trained Embedding Similarity', fontsize=12, fontweight='bold')
    ax1.set_title('(a) Original vs Trained Similarity', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10)
    ax1.set_xlim([-0.3, 1.0])
    ax1.set_ylim([-1.5, 0.5])
    
    # 添加颜色条
    cbar = plt.colorbar(scatter, ax=ax1)
    cbar.set_label('Similarity Change (Trained - Original)', fontsize=10)
    
    # 2. 相似度变化分布
    ax2 = axes[0, 1]
    sim_changes = trained_sims - orig_sims
    ax2.hist(sim_changes, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    ax2.axvline(x=0, color='r', linestyle='--', linewidth=2, label='No change')
    ax2.axvline(x=np.mean(sim_changes), color='green', linestyle='-', 
                linewidth=2, label=f'Mean: {np.mean(sim_changes):.3f}')
    ax2.set_xlabel('Similarity Change (Trained - Original)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax2.set_title('(b) Distribution of Similarity Changes', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.legend(fontsize=10)
    
    # 添加统计信息
    improvement_count = np.sum(sim_changes > 0)
    degradation_count = np.sum(sim_changes < 0)
    ax2.text(0.02, 0.98, f'Improved: {improvement_count} ({improvement_count/len(sim_changes)*100:.1f}%)\n'
                         f'Degraded: {degradation_count} ({degradation_count/len(sim_changes)*100:.1f}%)',
             transform=ax2.transAxes, fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 3. 原始相似度分布（正/负值对比）
    ax3 = axes[1, 0]
    orig_positive = orig_sims[orig_sims > 0]
    orig_negative = orig_sims[orig_sims <= 0]
    trained_positive_cases = trained_sims[orig_sims > 0]
    trained_negative_cases = trained_sims[orig_sims <= 0]
    
    x_pos = np.arange(2)
    width = 0.35
    
    orig_means = [np.mean(orig_positive) if len(orig_positive) > 0 else 0,
                  np.mean(orig_negative) if len(orig_negative) > 0 else 0]
    trained_means = [np.mean(trained_positive_cases) if len(trained_positive_cases) > 0 else 0,
                     np.mean(trained_negative_cases) if len(trained_negative_cases) > 0 else 0]
    
    bars1 = ax3.bar(x_pos - width/2, orig_means, width, label='Original Name Embedding', 
                    color='lightblue', edgecolor='black', linewidth=1.5)
    bars2 = ax3.bar(x_pos + width/2, trained_means, width, label='Trained Embedding', 
                    color='lightcoral', edgecolor='black', linewidth=1.5)
    
    ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax3.set_xlabel('Case Category', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Average Similarity', fontsize=12, fontweight='bold')
    ax3.set_title('(c) Average Similarity by Category', fontsize=13, fontweight='bold')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f'Originally Positive\n(n={len(orig_positive)})', 
                         f'Originally Negative\n(n={len(orig_negative)})'])
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom' if height > 0 else 'top',
                    fontsize=9, fontweight='bold')
    
    # 4. 箱线图：相似度变化对比
    ax4 = axes[1, 1]
    data_for_box = [orig_sims, trained_sims]
    bp = ax4.boxplot(data_for_box, patch_artist=True, widths=0.6)
    ax4.set_xticklabels(['Original Name\nEmbedding', 'Trained\nEmbedding'])
    
    colors = ['lightblue', 'lightcoral']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_edgecolor('black')
        patch.set_linewidth(1.5)
    
    for element in ['whiskers', 'fliers', 'means', 'medians', 'caps']:
        if element in bp:
            plt.setp(bp[element], color='black', linewidth=1.5)
    
    ax4.axhline(y=0, color='r', linestyle='--', linewidth=1.5, label='Zero similarity')
    ax4.set_ylabel('Similarity Score', fontsize=12, fontweight='bold')
    ax4.set_title('(d) Similarity Distribution Comparison', fontsize=13, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.legend(fontsize=10)
    
    # 添加统计信息
    stats_text = (f'Original: μ={np.mean(orig_sims):.3f}, median={np.median(orig_sims):.3f}\n'
                  f'Trained: μ={np.mean(trained_sims):.3f}, median={np.median(trained_sims):.3f}\n'
                  f'Mean change: {np.mean(sim_changes):.3f}')
    ax4.text(0.02, 0.98, stats_text, transform=ax4.transAxes, fontsize=10,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    output_file = os.path.join(output_dir, 'similarity_degradation_analysis.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"图表已保存到: {output_file}")
    plt.close()


def plot_typical_cases(failed_cases, output_dir, top_n=10):
    """绘制典型案例的相似度变化"""
    
    cases_with_orig = [c for c in failed_cases if 'original_name_sim_to_true' in c]
    negative_cases = [c for c in cases_with_orig if c['similarity_to_true'] < 0]
    originally_positive = [c for c in negative_cases if c['original_name_sim_to_true'] > 0]
    
    # 按相似度变化排序（从恶化最严重的开始）
    originally_positive.sort(key=lambda x: x['similarity_to_true'] - x['original_name_sim_to_true'])
    top_cases = originally_positive[:top_n]
    
    if len(top_cases) == 0:
        print("没有找到典型案例，跳过绘图")
        return
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    y_pos = np.arange(len(top_cases))
    orig_vals = [c['original_name_sim_to_true'] for c in top_cases]
    trained_vals = [c['similarity_to_true'] for c in top_cases]
    
    width = 0.35
    bars1 = ax.barh(y_pos - width/2, orig_vals, width, label='Original Name Embedding Similarity',
                    color='lightblue', edgecolor='black', linewidth=1.5)
    bars2 = ax.barh(y_pos + width/2, trained_vals, width, label='Trained Embedding Similarity',
                    color='lightcoral', edgecolor='black', linewidth=1.5)
    
    ax.axvline(x=0, color='r', linestyle='--', linewidth=1.5, label='Zero similarity')
    
    # 设置y轴标签为实体名称（简化版）
    labels = []
    for c in top_cases:
        left_name = c.get('left_name', f"ID_{c['left_id']}")
        # 截断过长的名称
        if len(left_name) > 40:
            left_name = left_name[:37] + '...'
        labels.append(left_name)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel('Similarity Score', fontsize=12, fontweight='bold')
    ax.set_title(f'Top {top_n} Typical Cases: Similarity Degradation', 
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='lower right')
    ax.grid(True, alpha=0.3, axis='x')
    
    # 添加变化值标注
    for i, (orig, trained) in enumerate(zip(orig_vals, trained_vals)):
        change = trained - orig
        ax.text(max(orig, trained) + 0.05 if max(orig, trained) > 0 else min(orig, trained) - 0.15,
                i, f'Δ={change:.3f}', va='center', fontsize=8, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
    
    plt.tight_layout()
    output_file = os.path.join(output_dir, 'typical_cases_degradation.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"典型案例图已保存到: {output_file}")
    plt.close()


def plot_heatmap_correlation(failed_cases, output_dir):
    """绘制相似度相关性热力图"""
    
    cases_with_orig = [c for c in failed_cases if 'original_name_sim_to_true' in c]
    
    if len(cases_with_orig) < 10:
        print("数据点太少，跳过相关性热力图")
        return
    
    # 准备数据
    orig_sims = np.array([c['original_name_sim_to_true'] for c in cases_with_orig])
    trained_sims = np.array([c['similarity_to_true'] for c in cases_with_orig])
    sim_changes = trained_sims - orig_sims
    name_sims = np.array([c.get('name_sim_true', 0) for c in cases_with_orig])
    
    # 创建相关性矩阵
    data_matrix = np.array([orig_sims, trained_sims, sim_changes, name_sims]).T
    corr_matrix = np.corrcoef(data_matrix.T)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    labels = ['Original Name\nEmbedding Sim', 'Trained\nEmbedding Sim', 
              'Similarity\nChange', 'String Name\nSimilarity']
    
    im = ax.imshow(corr_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
    
    # 添加数值
    for i in range(len(labels)):
        for j in range(len(labels)):
            text = ax.text(j, i, f'{corr_matrix[i, j]:.3f}',
                          ha="center", va="center", color="black", fontsize=11, fontweight='bold')
    
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=11, fontweight='bold')
    ax.set_yticklabels(labels, fontsize=11, fontweight='bold')
    
    ax.set_title('Correlation Matrix: Similarity Metrics', fontsize=14, fontweight='bold', pad=20)
    
    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Correlation Coefficient', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    output_file = os.path.join(output_dir, 'similarity_correlation_heatmap.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"相关性热力图已保存到: {output_file}")
    plt.close()


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="可视化相似度退化问题")
    parser.add_argument("--data_file", type=str, 
                       default="result/icews_wiki_failed_cases.json",
                       help="失败案例JSON文件路径")
    parser.add_argument("--output_dir", type=str, default="result",
                       help="输出目录")
    args = parser.parse_args()
    
    # 加载数据
    if not os.path.exists(args.data_file):
        print(f"错误：未找到数据文件 {args.data_file}")
        print("请先运行 analyze_failed_cases.py 生成数据文件")
        return
    
    print(f"加载数据: {args.data_file}")
    failed_cases = load_failed_cases(args.data_file)
    print(f"加载了 {len(failed_cases)} 个失败案例")
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 绘制图表
    print("\n生成图表...")
    plot_similarity_comparison(failed_cases, args.output_dir)
    plot_typical_cases(failed_cases, args.output_dir, top_n=15)
    plot_heatmap_correlation(failed_cases, args.output_dir)
    
    print("\n所有图表生成完成！")


if __name__ == "__main__":
    main()

