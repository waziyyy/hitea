#!/usr/bin/env python3
"""
对比两个checkpoint的效果
分析评估指标、失败案例和相似度退化情况
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
from collections import defaultdict

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import Simple_HHEA
from main_SimpleHHEA import load_embeddings, _safe_model_tag
from utils import load_alignments, load_triples
from CSLS_ import eval_alignment_by_sim_mat


def evaluate_checkpoint(checkpoint_path, data_path, name_model, name_language="en",
                       structure_type="deepwalk", structure_model=None, structure_language=None,
                       cuda=0):
    """评估单个checkpoint"""
    device = f"cuda:{cuda}" if torch.cuda.is_available() and cuda >= 0 else "cpu"
    
    print(f"\n{'='*60}")
    print(f"评估checkpoint: {checkpoint_path}")
    print(f"{'='*60}\n")
    
    # 加载checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint['model_state_dict']
    
    # 检测模型架构：通过检查state_dict中的键来判断
    use_residual = 'fc_fusion.weight' in state_dict or 'fc_fusion.bias' in state_dict
    use_gated_fusion = 'gate_network.0.weight' in state_dict
    
    # 从checkpoint路径推断residual_lambda（如果可能）
    residual_lambda = 0.1  # 默认值
    checkpoint_dir = os.path.dirname(checkpoint_path)
    if 'residual' in checkpoint_dir.lower():
        # 可以尝试从目录名或其他信息推断，这里使用默认值
        residual_lambda = 0.1
    
    print(f"检测到的模型架构:")
    print(f"  use_residual: {use_residual}")
    print(f"  use_gated_fusion: {use_gated_fusion}")
    print(f"  residual_lambda: {residual_lambda}")
    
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
    
    print(f"Checkpoint信息:")
    print(f"  Epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"  Best MRR: {checkpoint.get('best_mrr', 'unknown')}")
    print(f"  Best Acc: {checkpoint.get('best_acc', 'unknown')}")
    
    # 评估模型
    model.eval()
    with torch.no_grad():
        feat = model()[dev_alignments]
        Lvec, Rvec = feat[:, 0, :].detach().cpu().numpy(), feat[:, 1, :].detach().cpu().numpy()
        Lvec = Lvec / np.linalg.norm(Lvec, axis=-1, keepdims=True)
        Rvec = Rvec / np.linalg.norm(Rvec, axis=-1, keepdims=True)
    
    # 计算相似度矩阵
    from CSLS_ import sim_handler
    sim_mat = sim_handler(Lvec, Rvec, k=10, nums_threads=16)
    
    # 计算评估指标
    t_prec_set, acc, t_mrr = eval_alignment_by_sim_mat(Lvec, Rvec, top_k=[1, 5, 10], 
                                                       nums_threads=16, csls=10, accurate=True)
    
    # 分析失败案例
    failed_cases = []
    ranks = []
    negative_sim_count = 0
    
    for i in range(len(dev_alignments)):
        left_id = dev_alignments[i, 0]
        right_id = dev_alignments[i, 1]
        
        rank = (-sim_mat[i, :]).argsort()
        rank_index = np.where(rank == i)[0]
        if len(rank_index) == 0:
            continue
        rank_index = rank_index[0]
        ranks.append(rank_index)
        
        if rank_index > 0:
            pred_idx = rank[0]
            pred_right_id = dev_alignments[pred_idx, 1]
            
            similarity = float(sim_mat[i, i])
            if similarity < 0:
                negative_sim_count += 1
            
            failed_cases.append({
                "left_id": int(left_id),
                "right_id": int(right_id),
                "predicted_id": int(pred_right_id),
                "rank": int(rank_index),
                "similarity": similarity,
            })
    
    # 计算原始name embedding相似度（如果可能）
    original_name_emb = None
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
            
            # 添加到失败案例中
            for i, case in enumerate(failed_cases):
                idx = i  # 这里需要找到对应的索引
                if case['similarity'] < 0:
                    case_idx = next((j for j, c in enumerate(failed_cases) if c['left_id'] == dev_alignments[i, 0]), None)
                    if case_idx is not None:
                        orig_idx = next((k for k in range(len(dev_alignments)) 
                                       if dev_alignments[k, 0] == case['left_id'] and 
                                       dev_alignments[k, 1] == case['right_id']), None)
                        if orig_idx is not None:
                            case['original_name_sim'] = float(name_sim_mat[orig_idx, orig_idx])
    except Exception as e:
        print(f"警告：无法加载原始name embedding: {e}")
    
    # 计算统计信息
    similarities = [c['similarity'] for c in failed_cases]
    negative_sim_cases = [c for c in failed_cases if c['similarity'] < 0]
    
    stats = {
        'checkpoint_path': checkpoint_path,
        'epoch': checkpoint.get('epoch', 'unknown'),
        'hits_at_1': acc[0],
        'hits_at_5': acc[1],
        'hits_at_10': acc[2],
        'mrr': t_mrr,
        'total_cases': len(dev_alignments),
        'failed_cases': len(failed_cases),
        'failed_rate': len(failed_cases) / len(dev_alignments) * 100,
        'negative_sim_count': negative_sim_count,
        'negative_sim_rate': negative_sim_count / len(failed_cases) * 100 if len(failed_cases) > 0 else 0,
        'avg_similarity': np.mean(similarities) if len(similarities) > 0 else 0,
        'median_similarity': np.median(similarities) if len(similarities) > 0 else 0,
        'min_similarity': np.min(similarities) if len(similarities) > 0 else 0,
        'max_similarity': np.max(similarities) if len(similarities) > 0 else 0,
        'avg_rank': np.mean(ranks) if len(ranks) > 0 else 0,
        'median_rank': np.median(ranks) if len(ranks) > 0 else 0,
    }
    
    # 如果有原始name embedding相似度
    if original_name_emb is not None and len(negative_sim_cases) > 0:
        neg_cases_with_orig = [c for c in negative_sim_cases if 'original_name_sim' in c]
        if len(neg_cases_with_orig) > 0:
            orig_sims = [c['original_name_sim'] for c in neg_cases_with_orig]
            stats['negative_cases_with_orig_sim'] = len(neg_cases_with_orig)
            stats['avg_orig_name_sim_for_neg'] = np.mean(orig_sims)
            stats['originally_positive_rate'] = sum(1 for s in orig_sims if s > 0) / len(orig_sims) * 100
            stats['avg_similarity_change'] = np.mean([c['similarity'] - c['original_name_sim'] 
                                                      for c in neg_cases_with_orig])
    
    return stats, failed_cases


def compare_checkpoints(checkpoint1_path, checkpoint2_path, data_path, name_model, 
                       name_language="en", structure_type="deepwalk", 
                       structure_model=None, structure_language=None, 
                       output_file=None, cuda=0):
    """对比两个checkpoint"""
    
    # 评估两个checkpoint
    stats1, failed_cases1 = evaluate_checkpoint(
        checkpoint1_path, data_path, name_model, name_language,
        structure_type, structure_model, structure_language, cuda
    )
    
    stats2, failed_cases2 = evaluate_checkpoint(
        checkpoint2_path, data_path, name_model, name_language,
        structure_type, structure_model, structure_language, cuda
    )
    
    # 生成对比报告
    print(f"\n{'='*60}")
    print("CHECKPOINT 对比报告")
    print(f"{'='*60}\n")
    
    # 获取checkpoint名称
    name1 = os.path.basename(os.path.dirname(checkpoint1_path))
    name2 = os.path.basename(os.path.dirname(checkpoint2_path))
    
    print(f"Checkpoint 1: {name1}")
    print(f"Checkpoint 2: {name2}\n")
    
    # 评估指标对比
    print("评估指标对比:")
    print(f"{'指标':<20} {'Checkpoint 1':<20} {'Checkpoint 2':<20} {'差异':<15} {'更好':<10}")
    print("-" * 85)
    
    metrics = [
        ('Hits@1 (%)', 'hits_at_1', 'higher'),
        ('Hits@5 (%)', 'hits_at_5', 'higher'),
        ('Hits@10 (%)', 'hits_at_10', 'higher'),
        ('MRR', 'mrr', 'higher'),
    ]
    
    better_count = {'1': 0, '2': 0}
    
    for metric_name, key, direction in metrics:
        val1 = stats1[key]
        val2 = stats2[key]
        diff = val2 - val1
        diff_pct = (diff / val1 * 100) if val1 != 0 else 0
        
        if direction == 'higher':
            better = 'Checkpoint 2' if val2 > val1 else 'Checkpoint 1'
            if val2 > val1:
                better_count['2'] += 1
            else:
                better_count['1'] += 1
        else:
            better = 'Checkpoint 2' if val2 < val1 else 'Checkpoint 1'
            if val2 < val1:
                better_count['2'] += 1
            else:
                better_count['1'] += 1
        
        diff_str = f"{diff:+.4f} ({diff_pct:+.2f}%)"
        print(f"{metric_name:<20} {val1:<20.4f} {val2:<20.4f} {diff_str:<15} {better:<10}")
    
    # 失败案例统计对比
    print(f"\n失败案例统计对比:")
    print(f"{'指标':<30} {'Checkpoint 1':<20} {'Checkpoint 2':<20} {'差异':<15}")
    print("-" * 85)
    
    fail_metrics = [
        ('失败案例数', 'failed_cases', 'int'),
        ('失败率 (%)', 'failed_rate', 'float'),
        ('负相似度案例数', 'negative_sim_count', 'int'),
        ('负相似度比例 (%)', 'negative_sim_rate', 'float'),
        ('平均相似度', 'avg_similarity', 'float'),
        ('中位数相似度', 'median_similarity', 'float'),
        ('平均Rank', 'avg_rank', 'float'),
    ]
    
    for metric_name, key, fmt in fail_metrics:
        val1 = stats1[key]
        val2 = stats2[key]
        diff = val2 - val1
        
        if fmt == 'int':
            print(f"{metric_name:<30} {val1:<20} {val2:<20} {diff:+d}")
        else:
            print(f"{metric_name:<30} {val1:<20.4f} {val2:<20.4f} {diff:+.4f}")
    
    # 如果有原始name embedding相似度信息
    if 'avg_orig_name_sim_for_neg' in stats1 or 'avg_orig_name_sim_for_neg' in stats2:
        print(f"\n原始Name Embedding相似度对比 (负相似度案例):")
        print(f"{'指标':<30} {'Checkpoint 1':<20} {'Checkpoint 2':<20} {'差异':<15}")
        print("-" * 85)
        
        orig_metrics = [
            ('原始name相似度平均值', 'avg_orig_name_sim_for_neg'),
            ('原始相似度为正的比例 (%)', 'originally_positive_rate'),
            ('相似度变化平均值', 'avg_similarity_change'),
        ]
        
        for metric_name, key in orig_metrics:
            val1 = stats1.get(key, 0)
            val2 = stats2.get(key, 0)
            diff = val2 - val1 if val1 != 0 and val2 != 0 else 0
            print(f"{metric_name:<30} {val1:<20.4f} {val2:<20.4f} {diff:+.4f}")
    
    # 总结
    print(f"\n{'='*60}")
    print("总结")
    print(f"{'='*60}\n")
    
    # 计算综合得分（简单加权平均）
    score1 = (stats1['hits_at_1'] + stats1['hits_at_5'] + stats1['hits_at_10'] + stats1['mrr'] * 100) / 4
    score2 = (stats2['hits_at_1'] + stats2['hits_at_5'] + stats2['hits_at_10'] + stats2['mrr'] * 100) / 4
    
    print(f"Checkpoint 1 ({name1}) 综合得分: {score1:.4f}")
    print(f"Checkpoint 2 ({name2}) 综合得分: {score2:.4f}\n")
    
    if score2 > score1:
        print(f"✓ Checkpoint 2 ({name2}) 表现更好")
        print(f"  提升: {score2 - score1:.4f} ({(score2/score1 - 1)*100:+.2f}%)")
    elif score1 > score2:
        print(f"✓ Checkpoint 1 ({name1}) 表现更好")
        print(f"  优势: {score1 - score2:.4f} ({(score1/score2 - 1)*100:+.2f}%)")
    else:
        print("两个checkpoint表现相当")
    
    # 保存结果
    comparison_result = {
        'checkpoint1': {
            'path': checkpoint1_path,
            'name': name1,
            'stats': stats1,
        },
        'checkpoint2': {
            'path': checkpoint2_path,
            'name': name2,
            'stats': stats2,
        },
        'comparison': {
            'score1': float(score1),
            'score2': float(score2),
            'better': name2 if score2 > score1 else name1,
            'improvement': float(abs(score2 - score1)),
            'improvement_pct': float((score2/score1 - 1)*100) if score1 > 0 else 0,
        }
    }
    
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(comparison_result, f, ensure_ascii=False, indent=2)
        print(f"\n对比结果已保存到: {output_file}")
    
    return comparison_result


def main():
    parser = argparse.ArgumentParser(description="对比两个checkpoint的效果")
    parser.add_argument("--checkpoint1", type=str, required=True,
                       help="第一个checkpoint路径")
    parser.add_argument("--checkpoint2", type=str, required=True,
                       help="第二个checkpoint路径")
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
    parser.add_argument("--output", type=str, default=None,
                       help="输出JSON文件路径")
    parser.add_argument("--cuda", type=int, default=0,
                       help="CUDA设备ID")
    args = parser.parse_args()
    
    data_path = os.path.join("data", args.data)
    
    comparison_result = compare_checkpoints(
        args.checkpoint1, args.checkpoint2, data_path,
        args.name_model, args.name_language,
        args.structure_type, args.structure_model, args.structure_language,
        args.output, args.cuda
    )


if __name__ == "__main__":
    main()

