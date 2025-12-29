#!/usr/bin/env python3
"""
对比两个loss（InfoNCE vs Triplet）的可视化脚本
包括性能指标、负相似度问题等全面对比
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

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import Simple_HHEA
from main_SimpleHHEA import load_embeddings, _safe_model_tag
from utils import load_alignments, load_triples
from CSLS_ import eval_alignment_by_sim_mat, sim_handler


def load_checkpoint_data(checkpoint_path, data_path, name_model, name_language="en",
                        structure_type="deepwalk", structure_model=None, 
                        structure_language=None, cuda=0):
    """加载checkpoint并提取评估数据和相似度信息"""
    device = f"cuda:{cuda}" if torch.cuda.is_available() and cuda >= 0 else "cpu"
    
    print(f"\n加载checkpoint: {checkpoint_path}")
    
    # 加载checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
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
    
    # 创建模型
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
        device=device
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
    }


def plot_performance_comparison(data1, data2, name1, name2, output_dir):
    """绘制性能指标对比图"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    metrics = ['Hits@1', 'Hits@5', 'Hits@10', 'MRR']
    values1 = [data1['hits_at_1'], data1['hits_at_5'], data1['hits_at_10'], data1['mrr'] * 100]
    values2 = [data2['hits_at_1'], data2['hits_at_5'], data2['hits_at_10'], data2['mrr'] * 100]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, values1, width, label=name1, color='#3498db', alpha=0.8)
    bars2 = ax.bar(x + width/2, values2, width, label=name2, color='#e74c3c', alpha=0.8)
    
    # 添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}%' if bar != bars[-1] else f'{height/100:.4f}',
                   ha='center', va='bottom', fontsize=9)
    
    ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score (%)', fontsize=12, fontweight='bold')
    ax.set_title('Performance Metrics Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend(loc='upper left')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 调整MRR的y轴标签（显示为小数）
    ax2 = ax.twinx()
    ax2.set_ylabel('MRR (decimal)', fontsize=10)
    ax2.set_ylim(ax.get_ylim()[0] / 100, ax.get_ylim()[1] / 100)
    ax2.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'performance_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 性能指标对比图已保存")


def plot_negative_similarity_comparison(data1, data2, name1, name2, output_dir):
    """绘制负相似度问题对比图"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. 负相似度比例对比（柱状图）
    ax = axes[0, 0]
    neg_rate1 = len(data1['negative_similarities']) / len(data1['similarities']) * 100
    neg_rate2 = len(data2['negative_similarities']) / len(data2['similarities']) * 100
    pos_rate1 = 100 - neg_rate1
    pos_rate2 = 100 - neg_rate2
    
    categories = ['Negative\nSimilarity', 'Positive\nSimilarity']
    values1 = [neg_rate1, pos_rate1]
    values2 = [neg_rate2, pos_rate2]
    
    x = np.arange(len(categories))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, values1, width, label=name1, color='#3498db', alpha=0.8)
    bars2 = ax.bar(x + width/2, values2, width, label=name2, color='#e74c3c', alpha=0.8)
    
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}%', ha='center', va='bottom', fontsize=9)
    
    ax.set_ylabel('Percentage (%)', fontsize=11, fontweight='bold')
    ax.set_title('Negative vs Positive Similarity Ratio', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend()
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 2. 负相似度数量对比
    ax = axes[0, 1]
    neg_count1 = len(data1['negative_similarities'])
    neg_count2 = len(data2['negative_similarities'])
    pos_count1 = len(data1['positive_similarities'])
    pos_count2 = len(data2['positive_similarities'])
    
    categories = ['Negative\nCount', 'Positive\nCount']
    values1 = [neg_count1, pos_count1]
    values2 = [neg_count2, pos_count2]
    
    x = np.arange(len(categories))
    bars1 = ax.bar(x - width/2, values1, width, label=name1, color='#3498db', alpha=0.8)
    bars2 = ax.bar(x + width/2, values2, width, label=name2, color='#e74c3c', alpha=0.8)
    
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}', ha='center', va='bottom', fontsize=9)
    
    ax.set_ylabel('Count', fontsize=11, fontweight='bold')
    ax.set_title('Negative vs Positive Similarity Count', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend()
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 3. 负相似度分布对比（直方图）
    ax = axes[1, 0]
    if len(data1['negative_similarities']) > 0 and len(data2['negative_similarities']) > 0:
        ax.hist(data1['negative_similarities'], bins=50, alpha=0.6, label=name1, 
                color='#3498db', density=True)
        ax.hist(data2['negative_similarities'], bins=50, alpha=0.6, label=name2,
                color='#e74c3c', density=True)
        ax.set_xlabel('Similarity Score', fontsize=11, fontweight='bold')
        ax.set_ylabel('Density', fontsize=11, fontweight='bold')
        ax.set_title('Negative Similarity Distribution', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3, linestyle='--')
        ax.axvline(x=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    # 4. 负相似度统计对比（箱线图）
    ax = axes[1, 1]
    if len(data1['negative_similarities']) > 0 and len(data2['negative_similarities']) > 0:
        box_data = [data1['negative_similarities'], data2['negative_similarities']]
        bp = ax.boxplot(box_data, tick_labels=[name1, name2], patch_artist=True,
                       showmeans=True, meanline=True)
        
        colors = ['#3498db', '#e74c3c']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax.set_ylabel('Similarity Score', fontsize=11, fontweight='bold')
        ax.set_title('Negative Similarity Statistics', fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        
        # 添加统计信息
        mean1 = np.mean(data1['negative_similarities'])
        mean2 = np.mean(data2['negative_similarities'])
        median1 = np.median(data1['negative_similarities'])
        median2 = np.median(data2['negative_similarities'])
        
        textstr = f'{name1}: μ={mean1:.3f}, median={median1:.3f}\n{name2}: μ={mean2:.3f}, median={median2:.3f}'
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=9,
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'negative_similarity_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 负相似度对比图已保存")


def plot_similarity_distribution_comparison(data1, data2, name1, name2, output_dir):
    """绘制相似度分布对比图"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. 整体相似度分布对比（直方图）
    ax = axes[0, 0]
    ax.hist(data1['similarities'], bins=100, alpha=0.6, label=name1, 
            color='#3498db', density=True, histtype='step', linewidth=2)
    ax.hist(data2['similarities'], bins=100, alpha=0.6, label=name2,
            color='#e74c3c', density=True, histtype='step', linewidth=2)
    ax.set_xlabel('Similarity Score', fontsize=11, fontweight='bold')
    ax.set_ylabel('Density', fontsize=11, fontweight='bold')
    ax.set_title('Overall Similarity Distribution', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3, linestyle='--')
    ax.axvline(x=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    # 2. 相似度分布对比（箱线图）
    ax = axes[0, 1]
    box_data = [data1['similarities'], data2['similarities']]
    bp = ax.boxplot(box_data, labels=[name1, name2], patch_artist=True,
                   showmeans=True, meanline=True)
    
    colors = ['#3498db', '#e74c3c']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_ylabel('Similarity Score', fontsize=11, fontweight='bold')
    ax.set_title('Similarity Distribution Statistics', fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    # 添加统计信息
    mean1 = np.mean(data1['similarities'])
    mean2 = np.mean(data2['similarities'])
    median1 = np.median(data1['similarities'])
    median2 = np.median(data2['similarities'])
    
    textstr = f'{name1}: μ={mean1:.3f}, median={median1:.3f}\n{name2}: μ={mean2:.3f}, median={median2:.3f}'
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=9,
           verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 3. 正相似度分布对比
    ax = axes[1, 0]
    if len(data1['positive_similarities']) > 0 and len(data2['positive_similarities']) > 0:
        ax.hist(data1['positive_similarities'], bins=50, alpha=0.6, label=name1,
                color='#3498db', density=True)
        ax.hist(data2['positive_similarities'], bins=50, alpha=0.6, label=name2,
                color='#e74c3c', density=True)
        ax.set_xlabel('Similarity Score', fontsize=11, fontweight='bold')
        ax.set_ylabel('Density', fontsize=11, fontweight='bold')
        ax.set_title('Positive Similarity Distribution', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3, linestyle='--')
        ax.axvline(x=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    # 4. Rank分布对比
    ax = axes[1, 1]
    # 使用对数y轴以便更好地显示
    ax.hist(data1['ranks'], bins=50, alpha=0.6, label=name1, color='#3498db', density=True)
    ax.hist(data2['ranks'], bins=50, alpha=0.6, label=name2, color='#e74c3c', density=True)
    ax.set_xlabel('Rank', fontsize=11, fontweight='bold')
    ax.set_ylabel('Density', fontsize=11, fontweight='bold')
    ax.set_title('Rank Distribution', fontsize=12, fontweight='bold')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'similarity_distribution_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 相似度分布对比图已保存")


def plot_similarity_degradation_comparison(data1, data2, name1, name2, output_dir):
    """绘制相似度退化对比图（如果有原始name embedding相似度）"""
    if data1['original_name_sims'] is None or data2['original_name_sims'] is None:
        print("⚠ 无法绘制相似度退化对比图（缺少原始name embedding相似度）")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 计算相似度变化
    degradation1 = np.array(data1['similarities']) - np.array(data1['original_name_sims'])
    degradation2 = np.array(data2['similarities']) - np.array(data2['original_name_sims'])
    
    # 1. 相似度退化分布对比（直方图）
    ax = axes[0, 0]
    ax.hist(degradation1, bins=100, alpha=0.6, label=name1, color='#3498db', density=True)
    ax.hist(degradation2, bins=100, alpha=0.6, label=name2, color='#e74c3c', density=True)
    ax.set_xlabel('Similarity Change (Trained - Original)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Density', fontsize=11, fontweight='bold')
    ax.set_title('Similarity Degradation Distribution', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3, linestyle='--')
    ax.axvline(x=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    # 2. 相似度退化散点图（原始 vs 训练后）
    ax = axes[0, 1]
    # 只绘制负相似度的案例
    neg_mask1 = np.array(data1['similarities']) < 0
    neg_mask2 = np.array(data2['similarities']) < 0
    
    if np.sum(neg_mask1) > 0:
        ax.scatter(np.array(data1['original_name_sims'])[neg_mask1],
                  np.array(data1['similarities'])[neg_mask1],
                  alpha=0.5, s=20, label=f'{name1} (negative)', color='#3498db')
    
    if np.sum(neg_mask2) > 0:
        ax.scatter(np.array(data2['original_name_sims'])[neg_mask2],
                  np.array(data2['similarities'])[neg_mask2],
                  alpha=0.5, s=20, label=f'{name2} (negative)', color='#e74c3c')
    
    ax.plot([-1, 1], [-1, 1], 'k--', alpha=0.3, label='y=x')
    ax.set_xlabel('Original Name Similarity', fontsize=11, fontweight='bold')
    ax.set_ylabel('Trained Similarity', fontsize=11, fontweight='bold')
    ax.set_title('Similarity Degradation (Negative Cases)', fontsize=12, fontweight='bold')
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.legend()
    ax.grid(alpha=0.3, linestyle='--')
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.axvline(x=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    # 3. 相似度退化统计对比（箱线图）
    ax = axes[1, 0]
    box_data = [degradation1, degradation2]
    bp = ax.boxplot(box_data, labels=[name1, name2], patch_artist=True,
                   showmeans=True, meanline=True)
    
    colors = ['#3498db', '#e74c3c']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_ylabel('Similarity Change', fontsize=11, fontweight='bold')
    ax.set_title('Similarity Degradation Statistics', fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    # 添加统计信息
    mean1 = np.mean(degradation1)
    mean2 = np.mean(degradation2)
    median1 = np.median(degradation1)
    median2 = np.median(degradation2)
    
    textstr = f'{name1}: μ={mean1:.3f}, median={median1:.3f}\n{name2}: μ={mean2:.3f}, median={median2:.3f}'
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=9,
           verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 4. 从正到负的比例对比
    ax = axes[1, 1]
    # 计算原本为正但训练后为负的案例
    pos_to_neg1 = np.sum((np.array(data1['original_name_sims']) > 0) & 
                         (np.array(data1['similarities']) < 0))
    pos_to_neg2 = np.sum((np.array(data2['original_name_sims']) > 0) & 
                         (np.array(data2['similarities']) < 0))
    
    total_pos1 = np.sum(np.array(data1['original_name_sims']) > 0)
    total_pos2 = np.sum(np.array(data2['original_name_sims']) > 0)
    
    rate1 = pos_to_neg1 / total_pos1 * 100 if total_pos1 > 0 else 0
    rate2 = pos_to_neg2 / total_pos2 * 100 if total_pos2 > 0 else 0
    
    categories = ['Positive→Negative\nTransition Rate']
    values1 = [rate1]
    values2 = [rate2]
    
    x = np.arange(len(categories))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, values1, width, label=name1, color='#3498db', alpha=0.8)
    bars2 = ax.bar(x + width/2, values2, width, label=name2, color='#e74c3c', alpha=0.8)
    
    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.2f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    for bar in bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.2f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('Percentage (%)', fontsize=11, fontweight='bold')
    ax.set_title('Positive to Negative Transition Rate', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend()
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'similarity_degradation_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 相似度退化对比图已保存")


def main():
    parser = argparse.ArgumentParser(description="对比两个loss的可视化脚本")
    parser.add_argument("--checkpoint1", type=str, required=True,
                       help="第一个checkpoint路径（InfoNCE）")
    parser.add_argument("--checkpoint2", type=str, required=True,
                       help="第二个checkpoint路径（Triplet）")
    parser.add_argument("--name1", type=str, default="InfoNCE",
                       help="第一个checkpoint的名称（用于图例）")
    parser.add_argument("--name2", type=str, default="Triplet",
                       help="第二个checkpoint的名称（用于图例）")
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
    
    data_path = os.path.join("data", args.data)
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载两个checkpoint的数据
    print("="*60)
    print("开始加载checkpoint数据...")
    print("="*60)
    
    data1 = load_checkpoint_data(
        args.checkpoint1, data_path, args.name_model, args.name_language,
        args.structure_type, args.structure_model, args.structure_language, args.cuda
    )
    
    data2 = load_checkpoint_data(
        args.checkpoint2, data_path, args.name_model, args.name_language,
        args.structure_type, args.structure_model, args.structure_language, args.cuda
    )
    
    print("\n" + "="*60)
    print("开始生成可视化图表...")
    print("="*60)
    
    # 生成各种对比图
    plot_performance_comparison(data1, data2, args.name1, args.name2, output_dir)
    plot_negative_similarity_comparison(data1, data2, args.name1, args.name2, output_dir)
    plot_similarity_distribution_comparison(data1, data2, args.name1, args.name2, output_dir)
    plot_similarity_degradation_comparison(data1, data2, args.name1, args.name2, output_dir)
    
    print("\n" + "="*60)
    print("所有图表已生成完成！")
    print(f"输出目录: {output_dir}")
    print("="*60)


if __name__ == "__main__":
    main()
