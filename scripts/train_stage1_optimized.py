#!/usr/bin/env python3
"""
阶段一优化训练脚本
改进点：
1. 增加训练轮数：默认20 epochs（可调整）
2. 调整温度参数：默认0.12（可调整，范围0.1-0.15）
3. 使用学习率调度：warmup + cosine annealing
"""

import os
import sys
import random
import argparse
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from CSLS_ import eval_alignment_by_sim_mat
from model import Simple_HHEA
from utils import *
from main_SimpleHHEA import load_embeddings, infonce_loss, dcl_loss, l1, load_name_embeddings_for_language, evaluate


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, num_cycles=0.5, last_epoch=-1):
    """
    创建带warmup的cosine annealing学习率调度器
    
    Args:
        optimizer: 优化器
        num_warmup_steps: warmup步数（epoch数）
        num_training_steps: 总训练步数（epoch数）
        num_cycles: cosine周期数
        last_epoch: 上一个epoch
    """
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            # Warmup阶段：线性增长
            return float(current_step) / float(max(1, num_warmup_steps))
        # Cosine annealing阶段
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * float(num_cycles) * 2.0 * progress)))
    
    return LambdaLR(optimizer, lr_lambda, last_epoch)


def train_stage1_optimized(model: nn.Module, alignment_pairs, dev_alignments, 
                          epochs=20, learning_rate=0.01, weight_decay=0.001, 
                          gamma=1.0, hit_k=[1, 5, 10], loss_type="infonce", 
                          tau=0.12, warmup_epochs=2, 
                          eval_languages=None, data_path=None, name_model=None, 
                          eval_name_model=None, add_noise=False, noise_ratio=0.3, 
                          save_checkpoint=False, checkpoint_dir="checkpoints", 
                          data_name="icews_wiki", use_mochi=False, mochi_k=5, 
                          mochi_alpha=0.5, hard_negative_mode="mix", distractor_emb=None,
                          gradient_accumulation_steps=1):
    """
    阶段一优化训练函数
    
    改进点：
    1. 使用warmup + cosine annealing学习率调度
    2. 更长的训练轮数（默认20 epochs）
    3. 可调整的温度参数（默认0.12）
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    # 创建学习率调度器：warmup + cosine annealing
    num_warmup_steps = warmup_epochs
    num_training_steps = epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, 
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps
    )
    
    print(f"参数数量: {get_n_params(model)}")
    print(f"训练设置:")
    print(f"  总轮数: {epochs}")
    print(f"  Warmup轮数: {warmup_epochs}")
    print(f"  初始学习率: {learning_rate}")
    print(f"  温度参数: {tau}")
    print(f"  损失函数: {loss_type}")
    print(f"  学习率调度: Warmup + Cosine Annealing")

    losses = []
    t_prec = []
    accs = []
    t_mrrs = []
    best_acc = [0] * len(hit_k)
    best_mrr = 0
    batch_size = len(alignment_pairs)
    
    # 梯度累积设置
    if gradient_accumulation_steps > 1:
        sub_batch_size = batch_size // gradient_accumulation_steps
        remainder = batch_size % gradient_accumulation_steps
        print(f"梯度累积: {gradient_accumulation_steps} 步, 子batch大小={sub_batch_size}, 余数={remainder}")
    else:
        sub_batch_size = batch_size
        print(f"梯度累积: 禁用")
    
    for i in tqdm(range(epochs), desc="Training"):
        ### forward
        model.train()
        optimizer.zero_grad()
        
        total_loss = 0.0
        num_processed = 0
        
        # 梯度累积
        if gradient_accumulation_steps > 1:
            for step in range(gradient_accumulation_steps):
                start_idx = step * sub_batch_size
                if step == gradient_accumulation_steps - 1:
                    end_idx = batch_size
                else:
                    end_idx = start_idx + sub_batch_size
                
                sub_batch = alignment_pairs[start_idx:end_idx]
                if len(sub_batch) == 0:
                    continue
                
                # 前向传播
                feat = model()[sub_batch]
                l, r, fl, fr = feat[:, 0, :], feat[:, 1, :], feat[:, 2, :], feat[:, 3, :]
                sub_batch_len = len(sub_batch)
                
                if loss_type == "infonce":
                    loss = infonce_loss(l, r, tau, use_mochi=use_mochi, mochi_k=mochi_k, 
                                      mochi_alpha=mochi_alpha, hard_negative_mode=hard_negative_mode, 
                                      distractor_emb=distractor_emb)
                elif loss_type == "dcl":
                    loss = dcl_loss(l, r, tau)
                else:
                    loss = torch.sum(nn.ReLU()(gamma + l1(l, r) - l1(l, fr)) + 
                                   nn.ReLU()(gamma + l1(l, r) - l1(fl, r))) / sub_batch_len
                
                loss = loss / gradient_accumulation_steps
                total_loss += loss.item() * gradient_accumulation_steps
                num_processed += sub_batch_len
                
                loss.backward(retain_graph=(step < gradient_accumulation_steps - 1))
            
            optimizer.step()
            scheduler.step()  # 更新学习率
            avg_loss = total_loss / num_processed if num_processed > 0 else 0.0
            losses.append(avg_loss)
        else:
            # 不使用梯度累积
            feat = model()[alignment_pairs]
            l, r, fl, fr = feat[:, 0, :], feat[:, 1, :], feat[:, 2, :], feat[:, 3, :]
            
            if loss_type == "infonce":
                loss = infonce_loss(l, r, tau, use_mochi=use_mochi, mochi_k=mochi_k, 
                                  mochi_alpha=mochi_alpha, hard_negative_mode=hard_negative_mode, 
                                  distractor_emb=distractor_emb)
            elif loss_type == "dcl":
                loss = dcl_loss(l, r, tau)
            else:
                loss = torch.sum(nn.ReLU()(gamma + l1(l, r) - l1(l, fr)) + 
                               nn.ReLU()(gamma + l1(l, r) - l1(fl, r))) / batch_size
            
            losses.append(loss.item())
            loss.backward(retain_graph=True)
            optimizer.step()
            scheduler.step()  # 更新学习率
        
        # 打印当前学习率（每10个epoch或前几个epoch）
        if (i + 1) % 5 == 0 or i < warmup_epochs:
            current_lr = scheduler.get_last_lr()[0]
            print(f"\n[Epoch {i+1}/{epochs}] Loss: {losses[-1]:.4f}, LR: {current_lr:.6f}")
        
        ### evaluate
        if (i + 1) % 5 == 0:  # 每5个epoch评估一次（更频繁的评估）
            t_prec_set, acc, t_mrr = evaluate(model, dev_alignments, hit_k, 
                                             eval_languages=eval_languages, 
                                             data_path=data_path, 
                                             eval_name_model=eval_name_model,
                                             add_noise=add_noise,
                                             noise_ratio=noise_ratio)

            # 更新最佳指标
            improved = False
            for j in range(len(hit_k)):
                if best_acc[j] < acc[j]:
                    best_acc[j] = acc[j]
                    improved = True
            if best_mrr < t_mrr:
                best_mrr = t_mrr
                improved = True
                
                # 保存最佳模型
                if save_checkpoint:
                    os.makedirs(checkpoint_dir, exist_ok=True)
                    checkpoint_path = os.path.join(checkpoint_dir, f"{data_name}_best_epoch_{i+1}.pt")
                    torch.save({
                        'epoch': i + 1,
                        'model_state_dict': model.state_dict(),
                        'best_acc': best_acc,
                        'best_mrr': best_mrr,
                        'acc': acc,
                        'mrr': t_mrr,
                        'tau': tau,
                        'loss_type': loss_type,
                    }, checkpoint_path)
                    print(f"[checkpoint] 保存最佳模型: {checkpoint_path} (epoch {i+1}, MRR={t_mrr:.3f}, tau={tau})")
            
            print(f"//best results: hits@{hit_k} = {best_acc}, mrr = {best_mrr:.3f}//")
            accs.append(acc)
            t_mrrs.append(t_mrr)
            t_prec.append(t_prec_set)
            
            # 定期保存checkpoint（每5个epoch）
            if save_checkpoint and (i + 1) % 5 == 0:
                os.makedirs(checkpoint_dir, exist_ok=True)
                checkpoint_path = os.path.join(checkpoint_dir, f"{data_name}_epoch_{i+1}.pt")
                torch.save({
                    'epoch': i + 1,
                    'model_state_dict': model.state_dict(),
                    'best_acc': best_acc,
                    'best_mrr': best_mrr,
                    'acc': acc,
                    'mrr': t_mrr,
                    'tau': tau,
                    'loss_type': loss_type,
                }, checkpoint_path)
    
    return losses, t_prec, accs, t_mrrs, best_acc, best_mrr


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="阶段一优化训练：增加轮数、调整tau、学习率调度")
    parser.add_argument("--data", type=str, default="icews_wiki")
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--random_seed", type=int, default=12306)
    
    # 阶段一优化参数
    parser.add_argument("--epochs", type=int, default=20,
                       help="训练轮数（阶段一建议：10-20，默认20）")
    parser.add_argument("--tau", type=float, default=0.12,
                       help="温度参数（阶段一建议：0.1-0.15，默认0.12）")
    parser.add_argument("--warmup_epochs", type=int, default=2,
                       help="Warmup轮数（默认2）")
    parser.add_argument("--lr", type=float, default=0.01,
                       help="初始学习率（默认0.01）")
    
    # 其他训练参数
    parser.add_argument("--wd", type=float, default=0.001)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--loss_type", type=str, default="infonce", choices=["triplet", "infonce", "dcl"],
                       help="损失函数类型（默认infonce）")
    parser.add_argument("--use_mochi", action="store_true")
    parser.add_argument("--mochi_k", type=int, default=5)
    parser.add_argument("--mochi_alpha", type=float, default=0.5)
    parser.add_argument("--hard_negative_mode", type=str, default="mix", choices=["mix", "topk", "extracted"])
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    
    # 数据设置
    parser.add_argument("--add_noise", action="store_true")
    parser.add_argument("--noise_ratio", type=float, default=0.3)
    parser.add_argument("--no_structure", action="store_true")
    parser.add_argument("--no_time", action="store_true")
    parser.add_argument("--structure_type", type=str, default="deepwalk", choices=["deepwalk", "semantic"])
    parser.add_argument("--structure_model", type=str, default=None)
    parser.add_argument("--structure_language", type=str, default=None)
    parser.add_argument("--structure_whiten", action="store_true")
    parser.add_argument("--structure_whiten_dim", type=int, default=8)
    
    # 名称嵌入设置
    parser.add_argument("--name_model", type=str, default="albert-base-v2",
                       help="名称模型（必须指定）")
    parser.add_argument("--name_language", type=str, default="en")
    parser.add_argument("--eval_languages", type=str, default="en")
    parser.add_argument("--eval_name_model", type=str, default=None)
    
    # Checkpoint设置
    parser.add_argument("--save_checkpoint", action="store_true",
                       help="保存checkpoint")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/stage1_optimized",
                       help="checkpoint保存目录")
    
    args = parser.parse_args()
    
    # 基本设置
    data = args.data
    device = f"cuda:{args.cuda}" if torch.cuda.is_available() and args.cuda >= 0 else "cpu"
    use_time = ("icews_wiki" in data or "icews_yago" in data) and not args.no_time
    use_structure = not args.no_structure
    
    print(f"{'='*60}")
    print(f"阶段一优化训练")
    print(f"{'='*60}")
    print(f"数据集: {data}")
    print(f"设备: {device}")
    print(f"训练轮数: {args.epochs}")
    print(f"温度参数: {args.tau}")
    print(f"Warmup轮数: {args.warmup_epochs}")
    print(f"损失函数: {args.loss_type}")
    print(f"使用结构特征: {use_structure}")
    print(f"使用时间特征: {use_time}")
    print(f"{'='*60}\n")
    
    # 随机种子设置
    fixed(args.random_seed)
    
    # 加载数据
    data_path = os.path.join("data", data)
    all_triples, node_size, rel_size = load_triples(data_path, True)
    print(f"节点数: {node_size}, 关系数: {rel_size}")
    
    train_alignments = load_alignments(os.path.join(data_path, "sup_pairs"))
    dev_alignments = load_alignments(os.path.join(data_path, "ref_pairs"))
    print(f"训练/验证对齐对: {len(train_alignments)}/{len(dev_alignments)}")
    
    # 加载嵌入
    structure_model = args.structure_model if args.structure_model else args.name_model
    structure_language = args.structure_language if args.structure_language else args.name_language
    
    ent_name_emb, ent_dw_emb, ent_time_emb = load_embeddings(
        data_path,
        args.add_noise,
        args.noise_ratio,
        use_structure,
        use_time,
        structure_type=args.structure_type,
        name_model=args.name_model,
        name_language=args.name_language,
        structure_whiten=args.structure_whiten,
        structure_whiten_dim=args.structure_whiten_dim,
        structure_model=structure_model,
        structure_language=structure_language
    )
    
    # 创建模型
    structure_size = args.structure_whiten_dim if (use_structure and args.structure_whiten) else 8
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
    
    # 解析评估语言
    if args.eval_languages.lower() == "all":
        eval_languages = ["en", "zh", "ko"]
    else:
        eval_languages = [lang.strip() for lang in args.eval_languages.split(",")]
    
    eval_name_model = args.eval_name_model if args.eval_name_model else args.name_model
    
    # 加载干扰项嵌入（如果使用）
    distractor_emb = None
    if args.use_mochi and args.hard_negative_mode == "extracted":
        # 这里可以添加加载干扰项嵌入的代码
        pass
    
    # 准备训练数据
    alignment_pairs = get_train_set(train_alignments, node_size, node_size)
    
    # 创建checkpoint目录
    if args.save_checkpoint:
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        print(f"Checkpoint将保存到: {args.checkpoint_dir}\n")
    
    # 开始训练
    losses, t_prec, accs, t_mrrs, best_acc, best_mrr = train_stage1_optimized(
        model, alignment_pairs, dev_alignments, 
        epochs=args.epochs, 
        learning_rate=args.lr, 
        weight_decay=args.wd, 
        gamma=args.gamma, 
        hit_k=[1, 5, 10], 
        loss_type=args.loss_type, 
        tau=args.tau,
        warmup_epochs=args.warmup_epochs,
        eval_languages=eval_languages,
        data_path=data_path,
        name_model=args.name_model,
        eval_name_model=eval_name_model,
        add_noise=args.add_noise,
        noise_ratio=args.noise_ratio,
        save_checkpoint=args.save_checkpoint,
        checkpoint_dir=args.checkpoint_dir,
        data_name=data,
        use_mochi=args.use_mochi,
        mochi_k=args.mochi_k,
        mochi_alpha=args.mochi_alpha,
        hard_negative_mode=args.hard_negative_mode,
        distractor_emb=distractor_emb,
        gradient_accumulation_steps=args.gradient_accumulation_steps
    )
    
    # 保存结果
    result_dir = "result"
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)
    
    with open(os.path.join(result_dir, f"{data}_stage1_optimized_result.txt"), "a+", encoding="utf-8") as fw:
        loss_info = f"loss_type: {args.loss_type}, tau: {args.tau}, epochs: {args.epochs}, warmup: {args.warmup_epochs}"
        if use_structure:
            loss_info += f", structure_type: {args.structure_type}"
        fw.write(f"settings: {loss_info}, noise_ratio: {args.noise_ratio}, use_time: {use_time}, use_structure: {use_structure}\n")
        fw.write(f"\tbest results: hits@[1, 5, 10] = {best_acc}, mrr = {best_mrr:.3f}\n\n")
    
    print(f"\n{'='*60}")
    print(f"训练完成！")
    print(f"最佳结果: hits@[1, 5, 10] = {best_acc}, MRR = {best_mrr:.3f}")
    print(f"结果已保存到: result/{data}_stage1_optimized_result.txt")
    print(f"{'='*60}")

