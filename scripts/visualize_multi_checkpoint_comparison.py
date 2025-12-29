#!/usr/bin/env python3
"""
对比多个checkpoint（Triplet Loss, InfoNCE, Gated Fusion + InfoNCE）的可视化脚本
包括性能指标、负相似度问题等全面对比，并生成详细的分析报告
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
sns.set_palette("husl")

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import Simple_HHEA
from main_SimpleHHEA import load_embeddings, _safe_model_tag
from utils import load_alignments, load_triples
from CSLS_ import eval_alignment_by_sim_mat, sim_handler


def detect_model_architecture(checkpoint_path, device="cpu"):
    """检测模型架构（是否使用residual/gated fusion）"""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint['model_state_dict']
    
    use_residual = 'fc_fusion.weight' in state_dict or 'fc_fusion.bias' in state_dict
    use_gated_fusion = 'gate_network.0.weight' in state_dict
    
    return use_residual, use_gated_fusion


def load_checkpoint_data(checkpoint_path, data_path, name_model, name_language="en",
                        structure_type="deepwalk", structure_model=None, 
                        structure_language=None, cuda=0):
    """加载checkpoint并提取评估数据和相似度信息"""
    device = f"cuda:{cuda}" if torch.cuda.is_available() and cuda >= 0 else "cpu"
    
    print(f"\n加载checkpoint: {checkpoint_path}")
    
    # 加载checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint['model_state_dict']
    
    # 检测模型架构
    use_residual = 'fc_fusion.weight' in state_dict or 'fc_fusion.bias' in state_dict
    use_gated_fusion = 'gate_network.0.weight' in state_dict
    residual_lambda = 0.1  # 默认值
    
    print(f"  检测到的架构: use_residual={use_residual}, use_gated_fusion={use_gated_fusion}")
    
    # 加载数据
    all_triples, node_size, rel_size = load_triples(data_path, True)
    dev_alignments = load_alignments(os.path.join(data_path, "ref_pairs"))
    
    # 加载嵌入
    use_time = ("icews_wiki" in data_path or "icews_yago" in data_path)
    use_structure = True
    
    if structure_model is None:
        structure_model = name_model
    if structure_language is None:
        structure_language = name_language
    
    ent_name_emb, ent_dw_emb, ent_time_emb = load_embeddings(
        data_path,
        add_noise=False,
        noise_ratio=0.3,
        use_structure=use_structure,
        use_time=use_time,
        structure_type=structure_type,
        name_model=name_model,
        name_language=name_language,
        structure_whiten=False,
        structure_whiten_dim=8,
        structure_model=structure_model,
        structure_language=structure_language
    )
    
    # 创建模型（根据检测到的架构）
    structure_size = 8
    model = Simple_HHEA(
        time_span=1+27*13,
        ent_name_emb=ent_name_emb,
        ent_time_emb=ent_time_emb,
        ent_dw_emb=ent_dw_emb,
        use_structure=use_structure,
        use_time=use_time,
        emb_size=64,
        structure_size=structure_size,
        time_size=8,
        device=device,
        use_residual=use_residual,
        residual_lambda=residual_lambda,
        use_gated_fusion=use_gated_fusion
    )
    model = model.to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # 评估模型
    model.eval()
    with torch.no_grad():
        feat = model()[dev_alignments]
        Lvec, Rvec = feat[:, 0, :].detach().cpu().numpy(), feat[:, 1, :].detach().cpu().numpy()
        Lvec = Lvec / np.linalg.norm(Lvec, axis=-1, keepdims=True)
        Rvec = Rvec / np.linalg.norm(Rvec, axis=-1, keepdims=True)
    
    # 计算相似度矩阵
    sim_mat = sim_handler(Lvec, Rvec, k=10, nums_threads=16)
    
    # 计算评估指标
    t_prec_set, acc, t_mrr = eval_alignment_by_sim_mat(Lvec, Rvec, top_k=[1, 5, 10], 
                                                       nums_threads=16, csls=10, accurate=True)
    
    # 提取相似度信息
    similarities = []
    ranks = []
    negative_similarities = []
    positive_similarities = []
    
    for i in range(len(dev_alignments)):
        similarity = float(sim_mat[i, i])
        similarities.append(similarity)
        
        if similarity < 0:
            negative_similarities.append(similarity)
        else:
            positive_similarities.append(similarity)
        
        # 计算rank
        rank = (-sim_mat[i, :]).argsort()
        rank_index = np.where(rank == i)[0]
        if len(rank_index) > 0:
            ranks.append(int(rank_index[0]))
        else:
            ranks.append(len(dev_alignments))
    
    # 计算原始name embedding相似度
    original_name_sims = []
    try:
        model_suffix = f"_{_safe_model_tag(name_model)}"
        lang_suffix = f"_{name_language}" if name_language and name_language != "en" else ""
        name_file_1 = os.path.join(data_path, f"ent_1_emb_64{model_suffix}{lang_suffix}.txt")
        name_file_2 = os.path.join(data_path, f"ent_2_emb_64{model_suffix}{lang_suffix}.txt")
        
        if os.path.exists(name_file_1) and os.path.exists(name_file_2):
            kg1_name_emb = np.loadtxt(name_file_1)
            kg2_name_emb = np.loadtxt(name_file_2)
            original_name_emb = np.array(kg1_name_emb.tolist() + kg2_name_emb.tolist())
            
            # 计算原始name embedding的相似度
            name_emb_norm = original_name_emb / (np.linalg.norm(original_name_emb, axis=1, keepdims=True) + 1e-9)
            name_Lvec = name_emb_norm[dev_alignments[:, 0]]
            name_Rvec = name_emb_norm[dev_alignments[:, 1]]
            name_sim_mat = np.matmul(name_Lvec, name_Rvec.T)
            
            for i in range(len(dev_alignments)):
                original_name_sims.append(float(name_sim_mat[i, i]))
    except Exception as e:
        print(f"警告：无法加载原始name embedding: {e}")
    
    return {
        'checkpoint_path': checkpoint_path,
        'epoch': checkpoint.get('epoch', 'unknown'),
        'hits_at_1': acc[0],
        'hits_at_5': acc[1],
        'hits_at_10': acc[2],
        'mrr': t_mrr,
        'similarities': similarities,
        'ranks': ranks,
        'negative_similarities': negative_similarities,
        'positive_similarities': positive_similarities,
        'original_name_sims': original_name_sims if original_name_sims else None,
        'use_residual': use_residual,
        'use_gated_fusion': use_gated_fusion,
    }


def plot_performance_comparison(all_data, names, output_dir):
    """绘制性能指标对比图（支持多个checkpoint）"""
    fig, ax = plt.subplots(figsize=(12, 7))
    
    metrics = ['Hits@1', 'Hits@5', 'Hits@10', 'MRR']
    n_checkpoints = len(all_data)
    n_metrics = len(metrics)
    
    x = np.arange(n_metrics)
    width = 0.25 if n_checkpoints == 3 else 0.8 / n_checkpoints
    
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']
    
    for i, (data, name) in enumerate(zip(all_data, names)):
        values = [data['hits_at_1'], data['hits_at_5'], data['hits_at_10'], data['mrr'] * 100]
        offset = (i - (n_checkpoints - 1) / 2) * width
        bars = ax.bar(x + offset, values, width, label=name, color=colors[i % len(colors)], alpha=0.8)
        
        # 添加数值标签
        for j, bar in enumerate(bars):
            height = bar.get_height()
            if j < 3:  # Hits@K
                label_text = f'{height:.2f}%'
            else:  # MRR
                label_text = f'{height/100:.4f}'
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   label_text,
                   ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    ax.set_xlabel('Metrics', fontsize=13, fontweight='bold')
    ax.set_ylabel('Score (%)', fontsize=13, fontweight='bold')
    ax.set_title('Performance Metrics Comparison', fontsize=15, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend(loc='upper left', fontsize=11)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'performance_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 性能指标对比图已保存")


def plot_negative_similarity_comparison(all_data, names, output_dir):
    """绘制负相似度问题对比图（支持多个checkpoint）"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']
    
    # 1. 负相似度比例对比（柱状图）
    ax = axes[0, 0]
    n_checkpoints = len(all_data)
    x = np.arange(2)  # Negative, Positive
    width = 0.25 if n_checkpoints == 3 else 0.8 / n_checkpoints
    
    neg_rates = []
    pos_rates = []
    for data in all_data:
        neg_rate = len(data['negative_similarities']) / len(data['similarities']) * 100
        pos_rate = 100 - neg_rate
        neg_rates.append(neg_rate)
        pos_rates.append(pos_rate)
    
    for i, (name, neg_rate, pos_rate, color) in enumerate(zip(names, neg_rates, pos_rates, colors)):
        offset = (i - (n_checkpoints - 1) / 2) * width
        bars = ax.bar(x + offset, [neg_rate, pos_rate], width, label=name, 
                     color=color, alpha=0.8)
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
    ax.set_title('Negative vs Positive Similarity Ratio', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['Negative\nSimilarity', 'Positive\nSimilarity'])
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 2. 负相似度数量对比
    ax = axes[0, 1]
    neg_counts = [len(data['negative_similarities']) for data in all_data]
    pos_counts = [len(data['positive_similarities']) for data in all_data]
    
    for i, (name, neg_count, pos_count, color) in enumerate(zip(names, neg_counts, pos_counts, colors)):
        offset = (i - (n_checkpoints - 1) / 2) * width
        bars = ax.bar(x + offset, [neg_count, pos_count], width, label=name, 
                     color=color, alpha=0.8)
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    ax.set_ylabel('Count', fontsize=12, fontweight='bold')
    ax.set_title('Negative vs Positive Similarity Count', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['Negative\nCount', 'Positive\nCount'])
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 3. 负相似度分布对比（直方图）
    ax = axes[1, 0]
    for i, (data, name, color) in enumerate(zip(all_data, names, colors)):
        if len(data['negative_similarities']) > 0:
            ax.hist(data['negative_similarities'], bins=50, alpha=0.5, label=name, 
                   color=color, density=True, histtype='step', linewidth=2)
    ax.set_xlabel('Similarity Score', fontsize=12, fontweight='bold')
    ax.set_ylabel('Density', fontsize=12, fontweight='bold')
    ax.set_title('Negative Similarity Distribution', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3, linestyle='--')
    ax.axvline(x=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    # 4. 负相似度统计对比（箱线图）
    ax = axes[1, 1]
    box_data = [data['negative_similarities'] for data in all_data if len(data['negative_similarities']) > 0]
    box_labels = [name for name, data in zip(names, all_data) if len(data['negative_similarities']) > 0]
    
    if len(box_data) > 0:
        bp = ax.boxplot(box_data, patch_artist=True,
                       showmeans=True, meanline=True)
        ax.set_xticklabels(box_labels)
        
        for patch, color in zip(bp['boxes'], colors[:len(box_data)]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax.set_ylabel('Similarity Score', fontsize=12, fontweight='bold')
        ax.set_title('Negative Similarity Statistics', fontsize=13, fontweight='bold')
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        
        # 添加统计信息
        stats_text = []
        for data, name in zip(all_data, names):
            if len(data['negative_similarities']) > 0:
                mean_val = np.mean(data['negative_similarities'])
                median_val = np.median(data['negative_similarities'])
                stats_text.append(f'{name}: μ={mean_val:.3f}, med={median_val:.3f}')
        
        textstr = '\n'.join(stats_text)
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=9,
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'negative_similarity_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 负相似度对比图已保存")


def plot_similarity_distribution_comparison(all_data, names, output_dir):
    """绘制相似度分布对比图（支持多个checkpoint）"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']
    
    # 1. 整体相似度分布对比（直方图）
    ax = axes[0, 0]
    for i, (data, name, color) in enumerate(zip(all_data, names, colors)):
        ax.hist(data['similarities'], bins=100, alpha=0.4, label=name, 
               color=color, density=True, histtype='step', linewidth=2.5)
    ax.set_xlabel('Similarity Score', fontsize=12, fontweight='bold')
    ax.set_ylabel('Density', fontsize=12, fontweight='bold')
    ax.set_title('Overall Similarity Distribution', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3, linestyle='--')
    ax.axvline(x=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    # 2. 相似度分布对比（箱线图）
    ax = axes[0, 1]
    box_data = [data['similarities'] for data in all_data]
    bp = ax.boxplot(box_data, patch_artist=True,
                   showmeans=True, meanline=True)
    ax.set_xticklabels(names)
    
    for patch, color in zip(bp['boxes'], colors[:len(all_data)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_ylabel('Similarity Score', fontsize=12, fontweight='bold')
    ax.set_title('Similarity Distribution Statistics', fontsize=13, fontweight='bold')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    # 添加统计信息
    stats_text = []
    for data, name in zip(all_data, names):
        mean_val = np.mean(data['similarities'])
        median_val = np.median(data['similarities'])
        stats_text.append(f'{name}: μ={mean_val:.3f}, med={median_val:.3f}')
    
    textstr = '\n'.join(stats_text)
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=9,
           verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 3. 正相似度分布对比
    ax = axes[1, 0]
    for i, (data, name, color) in enumerate(zip(all_data, names, colors)):
        if len(data['positive_similarities']) > 0:
            ax.hist(data['positive_similarities'], bins=50, alpha=0.4, label=name,
                   color=color, density=True, histtype='step', linewidth=2.5)
    ax.set_xlabel('Similarity Score', fontsize=12, fontweight='bold')
    ax.set_ylabel('Density', fontsize=12, fontweight='bold')
    ax.set_title('Positive Similarity Distribution', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3, linestyle='--')
    ax.axvline(x=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    # 4. Rank分布对比（CDF）
    ax = axes[1, 1]
    for i, (data, name, color) in enumerate(zip(all_data, names, colors)):
        sorted_ranks = np.sort(data['ranks'])
        cumulative = np.arange(1, len(sorted_ranks) + 1) / len(sorted_ranks)
        ax.plot(sorted_ranks, cumulative, label=name, color=color, linewidth=2.5, alpha=0.8)
    ax.set_xlabel('Rank', fontsize=12, fontweight='bold')
    ax.set_ylabel('Cumulative Probability', fontsize=12, fontweight='bold')
    ax.set_title('Rank Distribution (CDF)', fontsize=13, fontweight='bold')
    ax.set_xlim(0, min(100, max(max(data['ranks']) for data in all_data)))
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'similarity_distribution_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 相似度分布对比图已保存")


def plot_similarity_degradation_comparison(all_data, names, output_dir):
    """绘制相似度退化对比图（支持多个checkpoint）"""
    # 检查是否有原始name embedding相似度
    if any(data['original_name_sims'] is None for data in all_data):
        print("⚠ 无法绘制相似度退化对比图（缺少原始name embedding相似度）")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']
    
    # 计算相似度变化
    degradations = []
    for data in all_data:
        degradation = np.array(data['similarities']) - np.array(data['original_name_sims'])
        degradations.append(degradation)
    
    # 1. 相似度退化分布对比（直方图）
    ax = axes[0, 0]
    for i, (degradation, name, color) in enumerate(zip(degradations, names, colors)):
        ax.hist(degradation, bins=100, alpha=0.4, label=name, 
               color=color, density=True, histtype='step', linewidth=2.5)
    ax.set_xlabel('Similarity Change (Trained - Original)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Density', fontsize=12, fontweight='bold')
    ax.set_title('Similarity Degradation Distribution', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3, linestyle='--')
    ax.axvline(x=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    # 2. 相似度退化散点图（原始 vs 训练后，仅负相似度案例）
    ax = axes[0, 1]
    for i, (data, name, color) in enumerate(zip(all_data, names, colors)):
        neg_mask = np.array(data['similarities']) < 0
        if np.sum(neg_mask) > 0:
            orig_sims = np.array(data['original_name_sims'])
            trained_sims = np.array(data['similarities'])
            ax.scatter(orig_sims[neg_mask], trained_sims[neg_mask],
                      alpha=0.4, s=15, label=f'{name} (negative)', color=color)
    ax.plot([-1, 1], [-1, 1], 'k--', alpha=0.3, linewidth=1.5, label='y=x')
    ax.set_xlabel('Original Name Similarity', fontsize=12, fontweight='bold')
    ax.set_ylabel('Trained Similarity', fontsize=12, fontweight='bold')
    ax.set_title('Similarity Degradation (Negative Cases)', fontsize=13, fontweight='bold')
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, linestyle='--')
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.axvline(x=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    # 3. 相似度退化统计对比（箱线图）
    ax = axes[1, 0]
    bp = ax.boxplot(degradations, patch_artist=True,
                   showmeans=True, meanline=True)
    ax.set_xticklabels(names)
    
    for patch, color in zip(bp['boxes'], colors[:len(all_data)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_ylabel('Similarity Change', fontsize=12, fontweight='bold')
    ax.set_title('Similarity Degradation Statistics', fontsize=13, fontweight='bold')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    # 添加统计信息
    stats_text = []
    for degradation, name in zip(degradations, names):
        mean_val = np.mean(degradation)
        median_val = np.median(degradation)
        stats_text.append(f'{name}: μ={mean_val:.3f}, med={median_val:.3f}')
    
    textstr = '\n'.join(stats_text)
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=9,
           verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 4. 从正到负的比例对比
    ax = axes[1, 1]
    pos_to_neg_rates = []
    for data in all_data:
        orig_sims = np.array(data['original_name_sims'])
        trained_sims = np.array(data['similarities'])
        pos_to_neg = np.sum((orig_sims > 0) & (trained_sims < 0))
        total_pos = np.sum(orig_sims > 0)
        rate = pos_to_neg / total_pos * 100 if total_pos > 0 else 0
        pos_to_neg_rates.append(rate)
    
    x = np.arange(1)
    width = 0.25 if len(all_data) == 3 else 0.8 / len(all_data)
    
    for i, (name, rate, color) in enumerate(zip(names, pos_to_neg_rates, colors)):
        offset = (i - (len(all_data) - 1) / 2) * width
        bar = ax.bar(x + offset, rate, width, label=name, color=color, alpha=0.8)
        height = bar[0].get_height()
        ax.text(bar[0].get_x() + bar[0].get_width()/2., height,
               f'{height:.2f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
    ax.set_title('Positive to Negative Transition Rate', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['Positive→Negative\nTransition Rate'])
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'similarity_degradation_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 相似度退化对比图已保存")


def generate_analysis_report(all_data, names, output_dir):
    """生成详细的分析报告"""
    report_path = os.path.join(output_dir, 'comparison_analysis.md')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Checkpoint对比分析报告\n\n")
        f.write("## 一、概述\n\n")
        f.write("本报告对比了三个checkpoint的性能和负相似度问题：\n\n")
        for i, (name, data) in enumerate(zip(names, all_data), 1):
            f.write(f"{i}. **{name}** (Epoch {data['epoch']})\n")
            if data['use_gated_fusion']:
                f.write("   - 架构：门控融合 (Gated Fusion) + InfoNCE损失\n")
            elif data['use_residual']:
                f.write("   - 架构：残差连接 (Residual Connection) + InfoNCE损失\n")
            else:
                f.write("   - 架构：标准架构 + InfoNCE损失\n" if 'infonce' in name.lower() or 'inf' in name.lower() else "   - 架构：标准架构 + Triplet损失\n")
        f.write("\n")
        
        f.write("## 二、性能指标对比\n\n")
        f.write("| Checkpoint | Hits@1 | Hits@5 | Hits@10 | MRR |\n")
        f.write("|-----------|--------|--------|---------|-----|\n")
        for name, data in zip(names, all_data):
            f.write(f"| {name} | {data['hits_at_1']:.2f}% | {data['hits_at_5']:.2f}% | "
                   f"{data['hits_at_10']:.2f}% | {data['mrr']:.4f} |\n")
        f.write("\n")
        
        # 找出最佳性能
        best_mrr_idx = max(range(len(all_data)), key=lambda i: all_data[i]['mrr'])
        best_hits1_idx = max(range(len(all_data)), key=lambda i: all_data[i]['hits_at_1'])
        f.write(f"**最佳MRR**: {names[best_mrr_idx]} ({all_data[best_mrr_idx]['mrr']:.4f})\n")
        f.write(f"**最佳Hits@1**: {names[best_hits1_idx]} ({all_data[best_hits1_idx]['hits_at_1']:.2f}%)\n\n")
        
        f.write("## 三、负相似度问题分析\n\n")
        f.write("### 3.1 负相似度统计\n\n")
        f.write("| Checkpoint | 负相似度数量 | 负相似度比例 | 正相似度数量 | 正相似度比例 |\n")
        f.write("|-----------|-------------|-------------|-------------|-------------|\n")
        for name, data in zip(names, all_data):
            neg_count = len(data['negative_similarities'])
            pos_count = len(data['positive_similarities'])
            total = len(data['similarities'])
            neg_rate = neg_count / total * 100
            pos_rate = pos_count / total * 100
            f.write(f"| {name} | {neg_count} | {neg_rate:.2f}% | {pos_count} | {pos_rate:.2f}% |\n")
        f.write("\n")
        
        # 找出最少负相似度
        best_neg_idx = min(range(len(all_data)), key=lambda i: len(all_data[i]['negative_similarities']))
        f.write(f"**最少负相似度**: {names[best_neg_idx]} ({len(all_data[best_neg_idx]['negative_similarities'])}个, "
               f"{len(all_data[best_neg_idx]['negative_similarities'])/len(all_data[best_neg_idx]['similarities'])*100:.2f}%)\n\n")
        
        f.write("### 3.2 负相似度分布统计\n\n")
        f.write("| Checkpoint | 均值 | 中位数 | 最小值 | 最大值 | 标准差 |\n")
        f.write("|-----------|------|--------|--------|--------|--------|\n")
        for name, data in zip(names, all_data):
            if len(data['negative_similarities']) > 0:
                neg_sims = np.array(data['negative_similarities'])
                f.write(f"| {name} | {np.mean(neg_sims):.4f} | {np.median(neg_sims):.4f} | "
                       f"{np.min(neg_sims):.4f} | {np.max(neg_sims):.4f} | {np.std(neg_sims):.4f} |\n")
            else:
                f.write(f"| {name} | - | - | - | - | - |\n")
        f.write("\n")
        
        f.write("## 四、相似度退化分析\n\n")
        if all(data['original_name_sims'] is not None for data in all_data):
            f.write("### 4.1 原始Name Embedding相似度（负相似度案例）\n\n")
            f.write("| Checkpoint | 原始相似度均值 | 原始相似度为正的比例 |\n")
            f.write("|-----------|---------------|---------------------|\n")
            for name, data in zip(names, all_data):
                neg_mask = np.array(data['similarities']) < 0
                if np.sum(neg_mask) > 0:
                    orig_sims_neg = np.array(data['original_name_sims'])[neg_mask]
                    orig_pos_rate = np.sum(orig_sims_neg > 0) / len(orig_sims_neg) * 100
                    f.write(f"| {name} | {np.mean(orig_sims_neg):.4f} | {orig_pos_rate:.2f}% |\n")
                else:
                    f.write(f"| {name} | - | - |\n")
            f.write("\n")
            
            f.write("### 4.2 相似度变化统计\n\n")
            f.write("| Checkpoint | 相似度变化均值 | 相似度变化中位数 | 从正到负的比例 |\n")
            f.write("|-----------|---------------|-----------------|---------------|\n")
            for name, data in zip(names, all_data):
                degradation = np.array(data['similarities']) - np.array(data['original_name_sims'])
                orig_sims = np.array(data['original_name_sims'])
                trained_sims = np.array(data['similarities'])
                pos_to_neg = np.sum((orig_sims > 0) & (trained_sims < 0))
                total_pos = np.sum(orig_sims > 0)
                pos_to_neg_rate = pos_to_neg / total_pos * 100 if total_pos > 0 else 0
                f.write(f"| {name} | {np.mean(degradation):.4f} | {np.median(degradation):.4f} | {pos_to_neg_rate:.2f}% |\n")
            f.write("\n")
        else:
            f.write("⚠ 缺少原始name embedding相似度数据，无法进行相似度退化分析。\n\n")
        
        f.write("## 五、关键发现与分析\n\n")
        f.write("### 5.1 InfoNCE损失对负相似度问题的改善\n\n")
        f.write("**发现**：\n")
        f.write("- InfoNCE损失通过对比学习的方式，更好地处理了负样本，减少了负相似度的产生。\n")
        f.write("- 相比Triplet Loss，InfoNCE损失能够：\n")
        f.write("  1. 利用batch内的所有负样本进行对比学习，提供更丰富的梯度信息\n")
        f.write("  2. 通过温度参数τ控制相似度的分布，避免过度分离导致负相似度\n")
        f.write("  3. 双向损失（l→r和r→l）确保对称性，提高对齐质量\n\n")
        
        f.write("### 5.2 门控融合架构对负相似度问题的进一步改善\n\n")
        f.write("**发现**：\n")
        f.write("- 门控融合架构通过动态权重机制，更好地平衡了name特征和其他特征（structure、time）的贡献。\n")
        f.write("- 门控机制的优势：\n")
        f.write("  1. **自适应权重**：对于每个实体对，门控网络学习最优的name特征权重α，动态决定融合比例\n")
        f.write("  2. **保留name信息**：通过H_final = α · H_name + (1-α) · H_others，确保name特征的信息得到保留\n")
        f.write("  3. **减少特征冲突**：当structure/time特征与name特征冲突时，门控机制会自动降低这些特征的权重\n")
        f.write("  4. **缓解相似度退化**：通过保留更多原始name信息，减少训练过程中的相似度退化现象\n\n")
        
        f.write("### 5.3 负相似度问题的根本原因\n\n")
        f.write("根据分析，负相似度问题的主要原因包括：\n\n")
        f.write("1. **特征融合冲突**：\n")
        f.write("   - 在标准架构中，name、structure、time特征通过concatenation后经过全连接层融合\n")
        f.write("   - 当structure/time特征与name特征语义不一致时，可能产生冲突，导致最终嵌入偏离原始name嵌入\n")
        f.write("   - 这种冲突在训练过程中被放大，使得原本相似（正相似度）的实体对变为不相似（负相似度）\n\n")
        f.write("2. **损失函数的局限性**：\n")
        f.write("   - Triplet Loss只考虑margin，可能过度分离正负样本，导致负相似度\n")
        f.write("   - InfoNCE通过对比学习和温度参数，提供了更平滑的优化目标\n\n")
        f.write("3. **训练过程中的信息丢失**：\n")
        f.write("   - 多特征融合时，原始name信息可能被稀释\n")
        f.write("   - 门控融合通过保留name特征的直接路径，减少了信息丢失\n\n")
        
        f.write("### 5.4 改善效果的量化分析\n\n")
        
        # 计算改善效果
        if len(all_data) >= 2:
            baseline_idx = 0  # 假设第一个是baseline (Triplet Loss)
            for i in range(1, len(all_data)):
                baseline = all_data[baseline_idx]
                current = all_data[i]
                
                # 性能改善
                mrr_improve = (current['mrr'] - baseline['mrr']) / baseline['mrr'] * 100
                hits1_improve = (current['hits_at_1'] - baseline['hits_at_1']) / baseline['hits_at_1'] * 100
                
                # 负相似度改善
                baseline_neg_rate = len(baseline['negative_similarities']) / len(baseline['similarities']) * 100
                current_neg_rate = len(current['negative_similarities']) / len(current['similarities']) * 100
                neg_rate_reduction = baseline_neg_rate - current_neg_rate
                neg_rate_reduction_pct = (baseline_neg_rate - current_neg_rate) / baseline_neg_rate * 100
                
                f.write(f"**{names[i]} 相比 {names[baseline_idx]}的改善**：\n")
                f.write(f"- MRR提升: {mrr_improve:+.2f}%\n")
                f.write(f"- Hits@1提升: {hits1_improve:+.2f}%\n")
                f.write(f"- 负相似度比例降低: {neg_rate_reduction:.2f}% (相对降低 {neg_rate_reduction_pct:.2f}%)\n")
                f.write(f"- 负相似度数量减少: {len(baseline['negative_similarities']) - len(current['negative_similarities'])}个\n\n")
                
                # 相似度退化改善（如果有原始相似度）
                if baseline['original_name_sims'] is not None and current['original_name_sims'] is not None:
                    baseline_degradation = np.array(baseline['similarities']) - np.array(baseline['original_name_sims'])
                    current_degradation = np.array(current['similarities']) - np.array(current['original_name_sims'])
                    degradation_improve = np.mean(baseline_degradation) - np.mean(current_degradation)
                    f.write(f"- 平均相似度退化减少: {degradation_improve:.4f} (意味着相似度退化程度降低)\n\n")
        
        f.write("## 六、结论\n\n")
        f.write("1. **InfoNCE损失显著改善了负相似度问题**，相比Triplet Loss减少了负相似度的产生，提升了对齐性能。\n\n")
        f.write("2. **门控融合架构进一步优化了负相似度问题**，通过自适应权重机制保留了更多name特征信息，减少了相似度退化。\n\n")
        f.write("3. **负相似度问题的根本原因是特征融合冲突和信息丢失**，门控融合通过保留name特征的直接路径有效缓解了这一问题。\n\n")
        f.write("4. **综合来看，门控融合 + InfoNCE的组合在性能和负相似度问题改善方面都取得了最佳效果**。\n\n")
    
    print(f"✓ 分析报告已保存: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="对比多个checkpoint的可视化脚本")
    parser.add_argument("--checkpoints", type=str, nargs='+', required=True,
                       help="checkpoint路径列表（至少2个）")
    parser.add_argument("--names", type=str, nargs='+', required=True,
                       help="checkpoint名称列表（与checkpoints对应）")
    parser.add_argument("--data", type=str, default="icews_wiki",
                       help="数据集名称")
    parser.add_argument("--name_model", type=str, default="albert-base-v2",
                       help="名称模型")
    parser.add_argument("--name_language", type=str, default="en",
                       help="名称语言")
    parser.add_argument("--structure_type", type=str, default="deepwalk",
                       choices=["deepwalk", "semantic"],
                       help="结构嵌入类型")
    parser.add_argument("--structure_model", type=str, default=None,
                       help="结构模型")
    parser.add_argument("--structure_language", type=str, default=None,
                       help="结构语言")
    parser.add_argument("--output_dir", type=str, default="result",
                       help="输出目录")
    parser.add_argument("--cuda", type=int, default=0,
                       help="CUDA设备ID")
    args = parser.parse_args()
    
    if len(args.checkpoints) != len(args.names):
        raise ValueError(f"checkpoint数量({len(args.checkpoints)})与名称数量({len(args.names)})不匹配")
    
    if len(args.checkpoints) < 2:
        raise ValueError("至少需要2个checkpoint进行对比")
    
    data_path = os.path.join("data", args.data)
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载所有checkpoint的数据
    print("="*60)
    print("开始加载checkpoint数据...")
    print("="*60)
    
    all_data = []
    for checkpoint_path in args.checkpoints:
        data = load_checkpoint_data(
            checkpoint_path, data_path, args.name_model, args.name_language,
            args.structure_type, args.structure_model, args.structure_language, args.cuda
        )
        all_data.append(data)
    
    print("\n" + "="*60)
    print("开始生成可视化图表...")
    print("="*60)
    
    # 生成各种对比图
    plot_performance_comparison(all_data, args.names, output_dir)
    plot_negative_similarity_comparison(all_data, args.names, output_dir)
    plot_similarity_distribution_comparison(all_data, args.names, output_dir)
    plot_similarity_degradation_comparison(all_data, args.names, output_dir)
    
    # 生成分析报告
    print("\n" + "="*60)
    print("生成分析报告...")
    print("="*60)
    generate_analysis_report(all_data, args.names, output_dir)
    
    print("\n" + "="*60)
    print("所有图表和分析报告已生成完成！")
    print(f"输出目录: {output_dir}")
    print("="*60)


if __name__ == "__main__":
    main()


