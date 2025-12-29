import os
import random
import argparse
import numpy as np
from tqdm import tqdm
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
import re
from collections import Counter

from CSLS_ import eval_alignment_by_sim_mat
from model import Simple_HHEA
from utils import *

'''
python main_SimpleHHEA.py     --data icews_wiki     --name_model albert-base-v2     --loss_type soft_infon
ce     --tau 0.07     --epochs 1500     --warmup_epoch
s 20     --gradient_accumulation_steps 8     --save_ch
eckpoint     --checkpoint_dir checkpoints/gated_inf_so
ft --use_gated_fusion 
'''
### load embeddings
def noise_name_emb(name_emb, noise_ratio, emb_size=64):
    sample_list = [i for i in range(emb_size)]
    mask_id = random.sample(sample_list, int(emb_size * noise_ratio))
    name_emb[:, mask_id] = 0
    return name_emb

def compute_kernel_bias(vecs, n_components=8):
    """简易 PCA+whitening，参照名称向量处理流程。"""
    mu = vecs.mean(axis=0, keepdims=True)
    cov = np.cov(vecs.T)
    u, s, vh = np.linalg.svd(cov)
    W = np.dot(u, np.diag(1 / np.sqrt(s)))
    return W[:, :n_components], -mu

def transform_and_normalize(vecs, kernel=None, bias=None):
    if kernel is not None and bias is not None:
        vecs = (vecs + bias).dot(kernel)
    norm = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    return vecs / norm

def _safe_model_tag(model_name: str) -> str:
    return model_name.replace("/", "-").replace(":", "-")


def load_embeddings(data_path, add_noise, noise_ratio, use_structure=True, use_time=True, structure_type="deepwalk", name_model=None, name_language="en", structure_whiten=False, structure_whiten_dim=8, structure_model=None, structure_language=None, structure_config_tag=None):
    ent_name_emb, ent_dw_emb, ent_time_emb = None, None, None
    ### load name embeddings
    # 必须指定name_model，避免误加载默认文件
    if name_model is None:
        raise ValueError("必须指定 --name_model 参数，以避免误加载错误的名称嵌入文件。请使用与 process_name_embedding.py 的 --model 一致的模型名称。")
    
    model_suffix = f"_{_safe_model_tag(name_model)}"
    lang_suffix = f"_{name_language}" if name_language and name_language != "en" else ""
    name_file_1 = os.path.join(data_path, f"ent_1_emb_64{model_suffix}{lang_suffix}.txt")
    name_file_2 = os.path.join(data_path, f"ent_2_emb_64{model_suffix}{lang_suffix}.txt")
    
    # 打印查找的文件名，便于调试
    print(f"[加载名称嵌入] 查找文件:")
    print(f"  KG1: {os.path.basename(name_file_1)}")
    print(f"  KG2: {os.path.basename(name_file_2)}")
    
    if not os.path.exists(name_file_1) or not os.path.exists(name_file_2):
        raise FileNotFoundError(
            f"未找到名称向量文件: {name_file_1} 或 {name_file_2}。\n"
            f"请确认:\n"
            f"  1. 已用 process_name_embedding.py 生成对应模型({name_model})与语言({name_language})的名称向量\n"
            f"  2. --name_model 参数与生成时使用的 --model 参数一致\n"
            f"  3. --name_language 参数与生成时使用的 --language 参数一致"
        )
    
    kg1_name_emb = np.loadtxt(name_file_1)
    kg2_name_emb = np.loadtxt(name_file_2)
    ent_name_emb = np.array(kg1_name_emb.tolist() + kg2_name_emb.tolist())
    print(f"[加载名称嵌入] ✓ 成功加载，形状: {ent_name_emb.shape} (模型: {name_model}, 语言: {name_language})")
    # 清理中间变量，释放内存
    del kg1_name_emb, kg2_name_emb
    if add_noise:
        ent_name_emb = noise_name_emb(ent_name_emb, noise_ratio)
    ### load structure embeddings
    if use_structure:
        if structure_type == "semantic":
            # 使用独立的structure_model参数，如果不指定则使用name_model（在主函数中已处理，这里应该不会是None）
            if structure_model is None:
                # 这不应该发生，因为主函数已经设置了默认值，但为了安全还是检查
                structure_model = name_model
                if structure_model is None:
                    raise ValueError("使用 --structure_type semantic 时，必须指定 --structure_model 或 --name_model 参数，"
                                   "用于指定语义结构特征使用的模型（与 train_semantic_gat.py 的 --name_model 一致）。")
            
            structure_lang = structure_language if structure_language else (name_language if name_language else "en")
            structure_model_tag = _safe_model_tag(structure_model)
            structure_lang_suffix = f"_{structure_lang}" if structure_lang != "en" else ""
            
            # 文件查找策略（按优先级）：
            # 1. 如果指定了 structure_config_tag，尝试加载带完整配置的文件（新格式）
            # 2. 否则，尝试加载只带模型和语言的文件（旧格式，向后兼容）
            # 3. 最后，尝试默认文件名（向后兼容）
            semantic_path = None
            if structure_config_tag:
                # 新格式：semantic_struct_emb_{model}_{lang}_{config_tag}.txt
                semantic_path = os.path.join(data_path, f"semantic_struct_emb_{structure_model_tag}{structure_lang_suffix}_{structure_config_tag}.txt")
                print(f"[加载语义结构特征] 查找文件（新格式）: {os.path.basename(semantic_path)} (模型: {structure_model}, 语言: {structure_lang}, 配置: {structure_config_tag})")
                if not os.path.exists(semantic_path):
                    print(f"[警告] 未找到指定配置的语义结构文件 {semantic_path}，尝试旧格式...")
                    semantic_path = None
            
            if semantic_path is None:
                # 旧格式：semantic_struct_emb_{model}_{lang}.txt
                semantic_path = os.path.join(data_path, f"semantic_struct_emb_{structure_model_tag}{structure_lang_suffix}.txt")
                print(f"[加载语义结构特征] 查找文件（旧格式）: {os.path.basename(semantic_path)} (模型: {structure_model}, 语言: {structure_lang})")
                if not os.path.exists(semantic_path):
                    # 向后兼容：尝试默认文件名
                    fallback_path = os.path.join(data_path, "semantic_struct_emb.txt")
                    if os.path.exists(fallback_path):
                        print(f"[警告] 未找到带模型标识的语义结构文件 {semantic_path}，使用默认文件 {fallback_path}")
                        semantic_path = fallback_path
                    else:
                        error_msg = f"语义结构特征文件未找到。\n"
                        if structure_config_tag:
                            error_msg += f"  尝试的文件:\n"
                            error_msg += f"    1. semantic_struct_emb_{structure_model_tag}{structure_lang_suffix}_{structure_config_tag}.txt (新格式，指定配置)\n"
                            error_msg += f"    2. semantic_struct_emb_{structure_model_tag}{structure_lang_suffix}.txt (旧格式，仅模型+语言)\n"
                            error_msg += f"    3. semantic_struct_emb.txt (默认文件)\n"
                        else:
                            error_msg += f"  尝试的文件:\n"
                            error_msg += f"    1. semantic_struct_emb_{structure_model_tag}{structure_lang_suffix}.txt (仅模型+语言)\n"
                            error_msg += f"    2. semantic_struct_emb.txt (默认文件)\n"
                        error_msg += f"  请确认:\n"
                        error_msg += f"    1. 已用 train_semantic_gat.py 生成相应模型({structure_model})与语言({structure_lang})的语义结构特征\n"
                        if structure_config_tag:
                            error_msg += f"    2. 训练时使用的配置与 --structure_config_tag 指定的配置一致\n"
                        error_msg += f"    3. --structure_model 参数与生成时使用的 --name_model 参数一致"
                        raise FileNotFoundError(error_msg)
            ent_dw_emb = np.loadtxt(semantic_path)
            print(f"[加载语义结构特征] ✓ 成功加载，形状: {ent_dw_emb.shape} (模型: {structure_model}, 语言: {structure_lang})")
        else:
            ent_dw_emb = np.loadtxt(os.path.join(data_path, "deep_emb.txt"))
            print(f"read entity deepwalk emb shape: {ent_dw_emb.shape}")
        if structure_whiten:
            target_dim = min(structure_whiten_dim, ent_dw_emb.shape[1])
            kernel, bias = compute_kernel_bias(ent_dw_emb, n_components=target_dim)
            ent_dw_emb = transform_and_normalize(ent_dw_emb, kernel, bias)
            print(f"structure whitening enabled: target_dim={target_dim}, new shape={ent_dw_emb.shape}")
    ### load time embeddings
    if use_time:
        ent_time_emb = np.array(load_ent_time_matrix(data_path))
        print(f"read entity time embedding shape: {ent_time_emb.shape}")
    return ent_name_emb, ent_dw_emb, ent_time_emb


### training
def l1(ll, rr):
    return torch.sum(torch.abs(ll - rr), axis=-1)

def infonce_loss(l, r, tau=0.07, use_mochi=False, mochi_k=5, mochi_alpha=0.5, 
                 hard_negative_mode="mix", distractor_emb=None):
    """
    计算双向InfoNCE损失
    
    Args:
        l: 左实体特征 [batch_size, emb_dim]
        r: 右实体特征 [batch_size, emb_dim]
        tau: 温度参数
        use_mochi: 是否使用MoCHi增强（困难负样本合成）
        mochi_k: MoCHi中选取Top-K困难负样本的数量
        mochi_alpha: Mixup插值参数，范围[0,1]，alpha越大，合成样本越接近锚点
        hard_negative_mode: 困难负样本模式
            - "mix": 使用Mixup合成（默认）
            - "topk": 直接使用Top-K困难负样本（不使用Mixup）
            - "extracted": 使用提取的干扰项作为负样本（需要提供distractor_emb）
        distractor_emb: 提取的干扰项嵌入 [num_distractors, emb_dim]，仅在hard_negative_mode="extracted"时使用
    Returns:
        loss: InfoNCE损失值
    """
    batch_size = l.size(0)
    
    # L2归一化（与评估时保持一致）
    l_norm = F.normalize(l, p=2, dim=1)
    r_norm = F.normalize(r, p=2, dim=1)
    
    if use_mochi and batch_size > mochi_k:
        # MoCHi增强：困难负样本处理
        # 1. 计算相似度矩阵（一次性计算，避免重复）
        sim_matrix = torch.mm(l_norm, r_norm.t())  # [batch_size, batch_size]
        
        # 2. 为l->r方向找出Top-K困难负样本
        mask = torch.eye(batch_size, device=l.device, dtype=torch.bool)
        sim_matrix_l2r_masked = sim_matrix.clone()
        sim_matrix_l2r_masked[mask] = -float('inf')  # 排除正样本对
        _, topk_indices_l2r = torch.topk(sim_matrix_l2r_masked, k=min(mochi_k, batch_size-1), dim=1)  # [batch_size, k]
        
        # 3. 为r->l方向找出Top-K困难负样本（使用转置，避免重复计算）
        sim_matrix_r2l = sim_matrix.t()  # [batch_size, batch_size] - O(1)操作
        sim_matrix_r2l_masked = sim_matrix_r2l.clone()
        sim_matrix_r2l_masked[mask] = -float('inf')  # 排除正样本对
        _, topk_indices_r2l = torch.topk(sim_matrix_r2l_masked, k=min(mochi_k, batch_size-1), dim=1)  # [batch_size, k]
        
        # 4. 根据模式生成困难负样本
        if hard_negative_mode == "extracted" and distractor_emb is not None:
            # 使用提取的干扰项作为负样本
            distractor_norm = F.normalize(distractor_emb, p=2, dim=1)  # [num_distractors, emb_dim]
            # 为每个query从干扰项中选取Top-K最相似的
            sim_l2distractor = torch.mm(l_norm, distractor_norm.t())  # [batch_size, num_distractors]
            _, distractor_topk_l2r = torch.topk(sim_l2distractor, k=min(mochi_k, distractor_emb.size(0)), dim=1)
            r_hard = distractor_norm[distractor_topk_l2r].reshape(batch_size * mochi_k, -1)  # [batch_size * k, emb_dim]
            
            sim_r2distractor = torch.mm(r_norm, distractor_norm.t())  # [batch_size, num_distractors]
            _, distractor_topk_r2l = torch.topk(sim_r2distractor, k=min(mochi_k, distractor_emb.size(0)), dim=1)
            l_hard = distractor_norm[distractor_topk_r2l].reshape(batch_size * mochi_k, -1)  # [batch_size * k, emb_dim]
            
        elif hard_negative_mode == "topk":
            # 直接使用Top-K困难负样本（不使用Mixup）
            hard_r_samples_all = r_norm[topk_indices_l2r]  # [batch_size, k, emb_dim]
            r_hard = hard_r_samples_all.reshape(batch_size * mochi_k, -1)  # [batch_size * k, emb_dim]
            
            hard_l_samples_all = l_norm[topk_indices_r2l]  # [batch_size, k, emb_dim]
            l_hard = hard_l_samples_all.reshape(batch_size * mochi_k, -1)  # [batch_size * k, emb_dim]
            
        else:  # hard_negative_mode == "mix" (默认)
            # 使用Mixup合成困难负样本
            hard_r_samples_all = r_norm[topk_indices_l2r]  # [batch_size, k, emb_dim]
            l_norm_expanded = l_norm.unsqueeze(1)  # [batch_size, 1, emb_dim]
            mixed_r_all = mochi_alpha * l_norm_expanded + (1 - mochi_alpha) * hard_r_samples_all  # [batch_size, k, emb_dim]
            r_hard = mixed_r_all.reshape(batch_size * mochi_k, -1)  # [batch_size * k, emb_dim]
            
            hard_l_samples_all = l_norm[topk_indices_r2l]  # [batch_size, k, emb_dim]
            r_norm_expanded = r_norm.unsqueeze(1)  # [batch_size, 1, emb_dim]
            mixed_l_all = mochi_alpha * r_norm_expanded + (1 - mochi_alpha) * hard_l_samples_all  # [batch_size, k, emb_dim]
            l_hard = mixed_l_all.reshape(batch_size * mochi_k, -1)  # [batch_size * k, emb_dim]
        
        # 5. 将困难负样本加入到负样本队列中
        r_augmented = torch.cat([r_norm, r_hard], dim=0)  # [batch_size + batch_size*k, emb_dim]
        l_augmented = torch.cat([l_norm, l_hard], dim=0)  # [batch_size + batch_size*k, emb_dim]
        
        # 6. 使用扩充后的负样本计算InfoNCE loss
        # l->r方向
        sim_matrix_l2r = torch.mm(l_norm, r_augmented.t()) / tau  # [batch_size, batch_size + batch_size*k]
        labels_l2r = torch.arange(batch_size, device=l.device)
        loss_l2r = F.cross_entropy(sim_matrix_l2r, labels_l2r)
        
        # r->l方向
        sim_matrix_r2l = torch.mm(r_norm, l_augmented.t()) / tau  # [batch_size, batch_size + batch_size*k]
        labels_r2l = torch.arange(batch_size, device=l.device)
        loss_r2l = F.cross_entropy(sim_matrix_r2l, labels_r2l)
        
        return (loss_l2r + loss_r2l) / 2
    else:
        # 原始InfoNCE loss（不使用MoCHi）
        # 计算相似度矩阵 [batch_size, batch_size]
        sim_matrix = torch.mm(l_norm, r_norm.t()) / tau
        
        # 对角线是正样本对
        labels = torch.arange(batch_size, device=l.device)
        
        # l->r方向：将l作为query，r作为key
        loss_l2r = F.cross_entropy(sim_matrix, labels)
        
        # r->l方向：将r作为query，l作为key
        loss_r2l = F.cross_entropy(sim_matrix.t(), labels)
        
        # 双向平均
        return (loss_l2r + loss_r2l) / 2

def dcl_loss(l, r, tau=0.07):
    """
    计算双向DCL (Decoupled Contrastive Learning) 损失
    DCL核心思想：从分母中移除正样本项，只使用负样本计算分母
    
    公式：L_DCL = -log(exp(sim(q, k+) / τ) / Σ_{k- in Neg} exp(sim(q, k-) / τ))
    等价于：L_DCL = -sim(q, k+) / τ + log(Σ_{k- in Neg} exp(sim(q, k-) / τ))
    
    Args:
        l: 左实体特征 [batch_size, emb_dim]
        r: 右实体特征 [batch_size, emb_dim]
        tau: 温度参数
    Returns:
        loss: DCL损失值
    """
    batch_size = l.size(0)
    
    # L2归一化（与评估时保持一致）
    l_norm = F.normalize(l, p=2, dim=1)
    r_norm = F.normalize(r, p=2, dim=1)
    
    # 计算相似度矩阵 [batch_size, batch_size]
    sim_matrix = torch.mm(l_norm, r_norm.t()) / tau
    
    # 创建mask：排除正样本对（对角线）
    # mask[i, j] = 1 表示 (i, j) 是负样本对，mask[i, i] = 0 表示正样本对
    mask = 1.0 - torch.eye(batch_size, device=l.device)
    
    # l->r方向：l作为query，r作为key
    # 分子：正样本对的相似度（对角线）
    pos_sim_l2r = torch.diag(sim_matrix)  # [batch_size]
    
    # 分母：只对负样本求和（排除正样本对）
    # exp_sim = exp(sim_matrix)，然后应用mask排除正样本
    exp_sim_l2r = torch.exp(sim_matrix) * mask  # [batch_size, batch_size]
    neg_sum_l2r = torch.sum(exp_sim_l2r, dim=1)  # [batch_size]
    
    # 避免数值不稳定：如果某个query没有负样本（理论上不应该发生），添加小的epsilon
    neg_sum_l2r = neg_sum_l2r + 1e-8
    
    # DCL loss: -sim(q, k+) / τ + log(Σ_{k-} exp(sim(q, k-) / τ))
    loss_l2r = -pos_sim_l2r + torch.log(neg_sum_l2r)
    loss_l2r = torch.mean(loss_l2r)
    
    # r->l方向：r作为query，l作为key
    pos_sim_r2l = torch.diag(sim_matrix.t())  # 等价于 torch.diag(sim_matrix)
    exp_sim_r2l = torch.exp(sim_matrix.t()) * mask
    neg_sum_r2l = torch.sum(exp_sim_r2l, dim=1)
    neg_sum_r2l = neg_sum_r2l + 1e-8
    
    loss_r2l = -pos_sim_r2l + torch.log(neg_sum_r2l)
    loss_r2l = torch.mean(loss_r2l)
    
    # 双向平均
    return (loss_l2r + loss_r2l) / 2

def load_entity_names(data_path, language="en"):
    """
    加载实体名称文本（用于BM25计算）
    
    Args:
        data_path: 数据路径
        language: 语言后缀（默认en）
    
    Returns:
        names: 实体名称列表 [num_entities]
    """
    ent1_path = os.path.join(data_path, "ent_ids_1")
    ent2_file = f"ent_ids_2_{language}" if language != "en" else "ent_ids_2"
    ent2_path = os.path.join(data_path, ent2_file)
    if not os.path.exists(ent2_path):
        ent2_path = os.path.join(data_path, "ent_ids_2")
    
    names = []
    if os.path.exists(ent1_path):
        with open(ent1_path, "r", encoding="utf-8") as fr:
            for line in fr:
                if line.strip():
                    parts = line.rstrip("\n").split("\t", 1)
                    if len(parts) >= 2:
                        names.append(parts[1])
                    else:
                        names.append("")
    if os.path.exists(ent2_path):
        with open(ent2_path, "r", encoding="utf-8") as fr:
            for line in fr:
                if line.strip():
                    parts = line.rstrip("\n").split("\t", 1)
                    if len(parts) >= 2:
                        names.append(parts[1])
                    else:
                        names.append("")
    
    return names


def tokenize(text):
    """简单的文本分词（用于BM25）"""
    # 转换为小写，按空格和标点符号分词
    text = text.lower()
    # 使用正则表达式分词
    tokens = re.findall(r'\b\w+\b', text)
    return tokens


def compute_bm25_similarity(query_text, doc_text, k1=1.5, b=0.75):
    """
    计算BM25相似度分数
    
    Args:
        query_text: 查询文本
        doc_text: 文档文本
        k1: BM25参数k1（默认1.5）
        b: BM25参数b（默认0.75）
    
    Returns:
        bm25_score: BM25分数
    """
    query_tokens = tokenize(query_text)
    doc_tokens = tokenize(doc_text)
    
    if len(query_tokens) == 0 or len(doc_tokens) == 0:
        return 0.0
    
    # 计算文档中每个词的词频
    doc_term_freq = Counter(doc_tokens)
    doc_len = len(doc_tokens)
    
    # 计算平均文档长度（这里简化为当前文档长度）
    avg_doc_len = doc_len
    
    # 计算BM25分数
    score = 0.0
    for term in query_tokens:
        if term in doc_term_freq:
            tf = doc_term_freq[term]
            # BM25公式：IDF * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (doc_len / avg_doc_len)))
            # 简化版：假设IDF=1（因为没有整个语料库的统计）
            idf = 1.0  # 简化：使用固定IDF
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * (doc_len / max(avg_doc_len, 1)))
            score += idf * (numerator / max(denominator, 1e-8))
    
    return score


def compute_name_quality_factor(name_emb, alignment_pairs, threshold=0.5, device=None):
    """
    计算名称信息质量因子 Q_n（量化名称信息的可靠性）
    
    计算方式：基于名称嵌入的相似度是否高于阈值
    - 对每个查询-负样本对，计算名称相似度
    - 如果最大名称相似度高于阈值，说明名称信息可靠（Q_n 接近 1）
    - 否则说明名称信息失效（Q_n 接近 0）
    
    Args:
        name_emb: 名称嵌入 [num_entities, emb_dim]
        alignment_pairs: 对齐对 [batch_size, 4]
        threshold: 相似度阈值（默认0.5）
        device: 设备
    
    Returns:
        Q_n: 名称信息质量因子 [batch_size]，取值[0,1]
    """
    batch_size = alignment_pairs.shape[0]
    
    # 提取对齐对对应的名称嵌入
    name_emb_detached = name_emb.detach() if name_emb.requires_grad else name_emb
    l_emb = name_emb_detached[alignment_pairs[:, 0]]  # [batch_size, emb_dim]
    r_emb = name_emb_detached[alignment_pairs[:, 1]]  # [batch_size, emb_dim]
    
    # L2归一化
    l_emb_norm = F.normalize(l_emb, p=2, dim=1)
    r_emb_norm = F.normalize(r_emb, p=2, dim=1)
    
    # 计算名称相似度矩阵
    name_sim_matrix = torch.mm(l_emb_norm, r_emb_norm.t())  # [batch_size, batch_size]
    
    # 对每个查询，找到与所有候选的最大名称相似度（排除正样本对）
    mask = torch.eye(batch_size, device=device, dtype=torch.bool)
    name_sim_masked = name_sim_matrix.clone()
    name_sim_masked[mask] = -float('inf')  # 排除对角线
    
    # 计算每行的最大值（每个查询与所有负例的最大相似度）
    max_sim, _ = torch.max(name_sim_masked, dim=1)  # [batch_size]
    
    # 计算Q_n：基于最大相似度与阈值的关系
    # 使用sigmoid将相似度映射到[0,1]，温度参数控制陡峭程度
    Q_n = torch.sigmoid(10.0 * (max_sim - threshold))  # [batch_size]
    
    return Q_n.detach()


def compute_structure_noise_factor(struct_emb, alignment_pairs, device=None):
    """
    计算结构信息噪声因子 Q_s（量化结构信息的有效性）
    
    计算方式：基于对齐实体的邻居结构相似度
    - 计算对齐对的结构相似度
    - 如果结构相似度高，说明结构信息噪声少（Q_s 接近 1）
    - 否则说明结构信息为噪声（Q_s 接近 0）
    
    Args:
        struct_emb: 结构嵌入 [num_entities, emb_dim]
        alignment_pairs: 对齐对 [batch_size, 4]
        device: 设备
    
    Returns:
        Q_s: 结构信息噪声因子 [batch_size]，取值[0,1]
    """
    batch_size = alignment_pairs.shape[0]
    
    if struct_emb is None:
        # 如果没有结构嵌入，返回全零（表示结构信息不可用）
        return torch.zeros(batch_size, device=device)
    
    # 提取对齐对对应的结构嵌入
    struct_emb_detached = struct_emb.detach() if struct_emb.requires_grad else struct_emb
    l_struct = struct_emb_detached[alignment_pairs[:, 0]]  # [batch_size, emb_dim]
    r_struct = struct_emb_detached[alignment_pairs[:, 1]]  # [batch_size, emb_dim]
    
    # L2归一化
    l_struct_norm = F.normalize(l_struct, p=2, dim=1)
    r_struct_norm = F.normalize(r_struct, p=2, dim=1)
    
    # 计算正样本对的结构相似度（对角线）
    pos_struct_sim = torch.sum(l_struct_norm * r_struct_norm, dim=1)  # [batch_size]
    
    # 计算结构相似度矩阵
    struct_sim_matrix = torch.mm(l_struct_norm, r_struct_norm.t())  # [batch_size, batch_size]
    
    # 对每个查询，找到与所有候选的最大结构相似度（排除正样本对）
    mask = torch.eye(batch_size, device=device, dtype=torch.bool)
    struct_sim_masked = struct_sim_matrix.clone()
    struct_sim_masked[mask] = -float('inf')  # 排除对角线
    
    # 计算每行的最大值（每个查询与所有负例的最大结构相似度）
    max_struct_sim, _ = torch.max(struct_sim_masked, dim=1)  # [batch_size]
    
    # 计算Q_s：基于正样本对的结构相似度与最大负例相似度的差异
    # 如果正样本对的结构相似度明显高于最大负例相似度，说明结构信息有效
    sim_diff = pos_struct_sim - max_struct_sim  # [batch_size]
    Q_s = torch.sigmoid(5.0 * sim_diff)  # [batch_size]，使用sigmoid映射到[0,1]
    
    return Q_s.detach()


def compute_dual_similarity_matrix(alignment_pairs, name_emb, struct_emb=None, device=None):
    """
    计算双相似度矩阵（名称相似度和结构相似度）
    
    Args:
        alignment_pairs: 对齐对 [batch_size, 4]
        name_emb: 名称嵌入 [num_entities, emb_dim]
        struct_emb: 结构嵌入 [num_entities, emb_dim]（可选）
        device: 设备
    
    Returns:
        sim_name: 名称相似度矩阵 [batch_size, batch_size]
        sim_struct: 结构相似度矩阵 [batch_size, batch_size]（如果struct_emb为None则全零）
    """
    batch_size = alignment_pairs.shape[0]
    
    # 计算名称相似度矩阵
    name_emb_detached = name_emb.detach() if name_emb.requires_grad else name_emb
    l_name = name_emb_detached[alignment_pairs[:, 0]]  # [batch_size, emb_dim]
    r_name = name_emb_detached[alignment_pairs[:, 1]]  # [batch_size, emb_dim]
    
    l_name_norm = F.normalize(l_name, p=2, dim=1)
    r_name_norm = F.normalize(r_name, p=2, dim=1)
    sim_name = torch.mm(l_name_norm, r_name_norm.t())  # [batch_size, batch_size]
    sim_name = sim_name.detach()
    
    # 计算结构相似度矩阵
    if struct_emb is not None:
        struct_emb_detached = struct_emb.detach() if struct_emb.requires_grad else struct_emb
        l_struct = struct_emb_detached[alignment_pairs[:, 0]]  # [batch_size, emb_dim]
        r_struct = struct_emb_detached[alignment_pairs[:, 1]]  # [batch_size, emb_dim]
        
        l_struct_norm = F.normalize(l_struct, p=2, dim=1)
        r_struct_norm = F.normalize(r_struct, p=2, dim=1)
        sim_struct = torch.mm(l_struct_norm, r_struct_norm.t())  # [batch_size, batch_size]
        sim_struct = sim_struct.detach()
    else:
        # 如果没有结构嵌入，返回全零矩阵
        sim_struct = torch.zeros(batch_size, batch_size, device=device)
    
    return sim_name, sim_struct


def compute_name_confidence_gate(name_emb, alignment_pairs, tau=10.0, delta=0.5, device=None):
    """
    计算名称置信度门控因子 λ_i（用于动态门控相似度）
    
    核心思路：判断当前实体的名称信息是否"可靠"
    - 对于源实体 e_i，其名称置信度 λ_i 定义为它与目标空间中最近邻居的名称相似度分布的"尖锐程度"或最大值
    - λ_i ≈ 1：名称信息很强，应忽略结构噪声
    - λ_i ≈ 0：名称信息很弱，需要依赖结构信息
    
    公式：λ_i = σ(τ · (max_{j ∈ N} Sim_name(e_i, e_j) - δ))
    其中：
    - Sim_name：名称嵌入的余弦相似度
    - σ：Sigmoid函数，将值映射到(0, 1)
    - τ：温度参数，控制sigmoid的陡峭程度（默认10.0）
    - δ：阈值，如果最大相似度低于阈值，说明名称匹配很模糊，此时λ_i趋向于0（默认0.5）
    
    Args:
        name_emb: 名称嵌入 [num_entities, emb_dim]
        alignment_pairs: 对齐对 [batch_size, 4]
        tau: 温度参数（默认10.0）
        delta: 相似度阈值（默认0.5）
        device: 设备
    
    Returns:
        lambda_i: 名称置信度门控因子 [batch_size]，取值[0,1]
    """
    batch_size = alignment_pairs.shape[0]
    
    # 提取对齐对对应的名称嵌入（断开梯度连接）
    name_emb_detached = name_emb.detach() if name_emb.requires_grad else name_emb
    l_emb = name_emb_detached[alignment_pairs[:, 0]]  # [batch_size, emb_dim]
    r_emb = name_emb_detached[alignment_pairs[:, 1]]  # [batch_size, emb_dim]
    
    # L2归一化
    l_emb_norm = F.normalize(l_emb, p=2, dim=1)
    r_emb_norm = F.normalize(r_emb, p=2, dim=1)
    
    # 计算名称相似度矩阵
    name_sim_matrix = torch.mm(l_emb_norm, r_emb_norm.t())  # [batch_size, batch_size]
    
    # 对每个查询，找到与所有候选的最大名称相似度（排除正样本对）
    mask = torch.eye(batch_size, device=device, dtype=torch.bool)
    name_sim_masked = name_sim_matrix.clone()
    name_sim_masked[mask] = -float('inf')  # 排除对角线
    
    # 计算每行的最大值（每个查询与所有负例的最大相似度）
    max_sim, _ = torch.max(name_sim_masked, dim=1)  # [batch_size]
    
    # 计算λ_i：λ_i = σ(τ · (max_sim - δ))
    lambda_i = torch.sigmoid(tau * (max_sim - delta))  # [batch_size]
    
    return lambda_i.detach()


def compute_prior_similarity_matrix(alignment_pairs, similarity_type="pretrained", 
                                     name_emb=None, entity_names=None, device=None):
    """
    计算先验相似度矩阵（用于Soft-InfoNCE）
    
    Args:
        alignment_pairs: 对齐对 [batch_size, 4]，其中[:, 0]是左实体，[:, 1]是右实体
        similarity_type: "pretrained" 或 "bm25"
        name_emb: 预训练名称嵌入 [num_entities, emb_dim]（用于pretrained模式）
        entity_names: 实体名称列表 [num_entities]（用于bm25模式）
        device: 设备
    
    Returns:
        prior_sim: 先验相似度矩阵 [batch_size, batch_size]
    """
    batch_size = alignment_pairs.shape[0]
    
    if similarity_type == "pretrained":
        if name_emb is None:
            raise ValueError("使用 pretrained 模式时必须提供 name_emb")
        
        # 提取对齐对对应的名称嵌入（断开梯度连接，避免计算图冲突）
        # 先验相似度应该基于固定的预训练嵌入，不需要梯度
        name_emb_detached = name_emb.detach() if name_emb.requires_grad else name_emb
        l_emb = name_emb_detached[alignment_pairs[:, 0]]  # [batch_size, emb_dim]
        r_emb = name_emb_detached[alignment_pairs[:, 1]]  # [batch_size, emb_dim]
        
        # L2归一化
        l_emb_norm = F.normalize(l_emb, p=2, dim=1)
        r_emb_norm = F.normalize(r_emb, p=2, dim=1)
        
        # 计算余弦相似度矩阵（确保结果不需要梯度）
        prior_sim = torch.mm(l_emb_norm, r_emb_norm.t())  # [batch_size, batch_size]
        prior_sim = prior_sim.detach()  # 断开梯度连接
        
    elif similarity_type == "bm25":
        if entity_names is None:
            raise ValueError("使用 bm25 模式时必须提供 entity_names")
        
        # 提取对齐对对应的实体名称
        l_names = [entity_names[idx] for idx in alignment_pairs[:, 0]]
        r_names = [entity_names[idx] for idx in alignment_pairs[:, 1]]
        
        # 计算BM25相似度矩阵
        prior_sim = torch.zeros(batch_size, batch_size, device=device)
        for i in range(batch_size):
            for j in range(batch_size):
                bm25_score = compute_bm25_similarity(l_names[i], r_names[j])
                prior_sim[i, j] = bm25_score
        
        # 归一化到[-1, 1]范围（BM25分数通常是正数，这里做简单归一化）
        # 使用sigmoid将BM25分数映射到[0, 1]，然后缩放到[-1, 1]
        prior_sim_max = prior_sim.max()
        if prior_sim_max > 0:
            prior_sim = prior_sim / prior_sim_max  # 归一化到[0, 1]
            prior_sim = 2 * prior_sim - 1  # 缩放到[-1, 1]
        else:
            prior_sim = torch.zeros_like(prior_sim)
    
    else:
        raise ValueError(f"不支持的相似度类型: {similarity_type}，可选: pretrained, bm25")
    
    return prior_sim


def soft_infonce_loss(l, r, tau=0.07, prior_sim=None, soft_weight_alpha=1.3, soft_weight_beta=0.7, 
                      soft_weight_mode="standard", name_emb=None, struct_emb=None, alignment_pairs=None, device=None):
    """
    计算双向Soft-InfoNCE损失
    
    公式：L_Soft = -log(exp(s(x, x+)) / (exp(s(x, x+)) + Σ_k w_k * exp(s(x, x_k))))
    其中 w_k 是基于先验相似度的权重系数
    
    权重计算方式：
    - "standard": 使用论文标准公式 w_{ij} = (β - α * sim_{ij}) / (β - (α/(N-1)) * Σ_{j≠i} sim_{ij})
    - "quality_aware": 使用质量感知权重公式，引入 Q_n 和 Q_s 因子
    - "gated": 使用动态门控相似度，通过名称置信度门控因子 λ_i 动态混合名称和结构相似度
    
    Args:
        l: 左实体特征 [batch_size, emb_dim]
        r: 右实体特征 [batch_size, emb_dim]
        tau: 温度参数
        prior_sim: 先验相似度矩阵 [batch_size, batch_size]，如果为None则退化为标准InfoNCE
        soft_weight_alpha: 权重计算超参数α（默认1.3，论文最优设置）
        soft_weight_beta: 权重计算超参数β（默认0.7，论文最优设置）
        soft_weight_mode: 权重计算方式，"standard"、"quality_aware" 或 "gated"（默认"standard"）
        name_emb: 名称嵌入 [num_entities, emb_dim]（用于quality_aware和gated模式）
        struct_emb: 结构嵌入 [num_entities, emb_dim]（用于quality_aware和gated模式）
        alignment_pairs: 对齐对 [batch_size, 4]（用于quality_aware和gated模式）
        device: 设备（用于quality_aware和gated模式）
    
    Returns:
        loss: Soft-InfoNCE损失值
    """
    batch_size = l.size(0)
    
    # L2归一化
    l_norm = F.normalize(l, p=2, dim=1)
    r_norm = F.normalize(r, p=2, dim=1)
    
    # 计算相似度矩阵 [batch_size, batch_size]
    sim_matrix = torch.mm(l_norm, r_norm.t()) / tau
    
    # 对角线是正样本对
    labels = torch.arange(batch_size, device=l.device)
    
    if prior_sim is not None:
        # Soft-InfoNCE: 使用先验相似度作为权重
        mask = torch.eye(batch_size, device=l.device, dtype=torch.bool)
        alpha = soft_weight_alpha
        beta = soft_weight_beta
        N = batch_size
        
        if soft_weight_mode == "quality_aware":
            # 质量感知权重计算方式
            # 公式：w_{ij} = (β - α · [Q_n · sim_{name,ij} + (1-Q_n) · Q_s · sim_{struct,ij}]) / 
            #              (β - (α/(N-1)) · Σ_{j≠i} [Q_n · sim_{name,ij} + (1-Q_n) · Q_s · sim_{struct,ij}])
            
            if name_emb is None or alignment_pairs is None:
                raise ValueError("使用 quality_aware 模式时必须提供 name_emb 和 alignment_pairs")
            
            # 1. 计算 Q_n（名称信息质量因子）和 Q_s（结构信息噪声因子）
            with torch.no_grad():
                Q_n = compute_name_quality_factor(name_emb, alignment_pairs, threshold=0.5, device=device)  # [batch_size]
                Q_s = compute_structure_noise_factor(struct_emb, alignment_pairs, device=device)  # [batch_size]
                
                # 2. 计算双相似度矩阵
                sim_name, sim_struct = compute_dual_similarity_matrix(
                    alignment_pairs, name_emb, struct_emb, device=device
                )  # [batch_size, batch_size], [batch_size, batch_size]
                
                # 3. 计算混合相似度：Q_n · sim_name + (1-Q_n) · Q_s · sim_struct
                Q_n_expanded = Q_n.unsqueeze(1)  # [batch_size, 1] 用于广播
                Q_s_expanded = Q_s.unsqueeze(1)  # [batch_size, 1] 用于广播
                mixed_sim = Q_n_expanded * sim_name + (1 - Q_n_expanded) * Q_s_expanded * sim_struct  # [batch_size, batch_size]
            
            # 4. 将混合相似度归一化到[0,1]范围
            mixed_sim_min = mixed_sim.min(dim=1, keepdim=True)[0]  # [batch_size, 1]
            mixed_sim_max = mixed_sim.max(dim=1, keepdim=True)[0]  # [batch_size, 1]
            mixed_sim_range = mixed_sim_max - mixed_sim_min
            mixed_sim_range = torch.clamp(mixed_sim_range, min=1e-8)
            mixed_sim_normalized = (mixed_sim - mixed_sim_min) / mixed_sim_range  # [batch_size, batch_size]
            
            # 5. 对每个查询，归一化负例相似度使其和为1
            mixed_sim_neg = mixed_sim_normalized.clone()
            mixed_sim_neg[mask] = 0  # 将对角线设为0
            neg_sum = mixed_sim_neg.sum(dim=1, keepdim=True)  # [batch_size, 1]
            neg_sum = torch.clamp(neg_sum, min=1e-8)
            mixed_sim_neg_normalized = mixed_sim_neg / neg_sum  # [batch_size, batch_size]
            
            # 6. 计算权重：w_{ij} = (β - α · mixed_sim_{ij}) / (β - α/(N-1))
            numerator = beta - alpha * mixed_sim_neg_normalized  # [batch_size, batch_size]
            denominator = beta - alpha / (N - 1)  # 标量
            weights = numerator / denominator  # [batch_size, batch_size]
            
            # 确保正样本对的权重为1（对角线）
            weights = weights * (~mask).float() + mask.float()
            
        elif soft_weight_mode == "gated":
            # 动态门控相似度权重计算方式
            # 核心思路：通过名称置信度门控因子 λ_i 动态混合名称和结构相似度
            # 公式：Sim_mixed(e_i, e_j) = λ_i · Sim_name(e_i, e_j) + (1 - λ_i) · Sim_struct(e_i, e_j)
            # 然后代入：w_{ij} = (β - α · Sim_mixed(e_i, e_j)) / (β - (α/(N-1)) · Σ_{k≠i} Sim_mixed(e_i, e_k))
            
            if name_emb is None or alignment_pairs is None:
                raise ValueError("使用 gated 模式时必须提供 name_emb 和 alignment_pairs")
            
            # 1. 计算名称置信度门控因子 λ_i
            with torch.no_grad():
                lambda_i = compute_name_confidence_gate(name_emb, alignment_pairs, tau=10.0, delta=0.5, device=device)  # [batch_size]
                
                # 2. 计算双相似度矩阵
                sim_name, sim_struct = compute_dual_similarity_matrix(
                    alignment_pairs, name_emb, struct_emb, device=device
                )  # [batch_size, batch_size], [batch_size, batch_size]
                
                # 3. 计算混合相似度：Sim_mixed = λ_i · Sim_name + (1 - λ_i) · Sim_struct
                lambda_i_expanded = lambda_i.unsqueeze(1)  # [batch_size, 1] 用于广播
                mixed_sim = lambda_i_expanded * sim_name + (1 - lambda_i_expanded) * sim_struct  # [batch_size, batch_size]
            
            # 4. 将混合相似度归一化到[0,1]范围
            mixed_sim_min = mixed_sim.min(dim=1, keepdim=True)[0]  # [batch_size, 1]
            mixed_sim_max = mixed_sim.max(dim=1, keepdim=True)[0]  # [batch_size, 1]
            mixed_sim_range = mixed_sim_max - mixed_sim_min
            mixed_sim_range = torch.clamp(mixed_sim_range, min=1e-8)
            mixed_sim_normalized = (mixed_sim - mixed_sim_min) / mixed_sim_range  # [batch_size, batch_size]
            
            # 5. 对每个查询，归一化负例相似度使其和为1
            mixed_sim_neg = mixed_sim_normalized.clone()
            mixed_sim_neg[mask] = 0  # 将对角线设为0
            neg_sum = mixed_sim_neg.sum(dim=1, keepdim=True)  # [batch_size, 1]
            neg_sum = torch.clamp(neg_sum, min=1e-8)
            mixed_sim_neg_normalized = mixed_sim_neg / neg_sum  # [batch_size, batch_size]
            
            # 6. 计算权重：w_{ij} = (β - α · Sim_mixed_{ij}) / (β - (α/(N-1)) · Σ_{k≠i} Sim_mixed_{i,k})
            numerator = beta - alpha * mixed_sim_neg_normalized  # [batch_size, batch_size]
            denominator = beta - alpha / (N - 1)  # 标量
            weights = numerator / denominator  # [batch_size, batch_size]
            
            # 确保正样本对的权重为1（对角线）
            weights = weights * (~mask).float() + mask.float()
            
        else:
            # 标准权重计算方式（原有逻辑）
            # 论文公式：w_{ij} = (β - α * sim_{ij}) / (β - (α/(N-1)) * Σ_{j≠i} sim_{ij})
            # 其中 sim_{ij} ∈ [0,1] 且 Σ_{j≠i} sim_{ij} = 1
            
            # 1. 将先验相似度归一化到[0,1]范围
            prior_sim_min = prior_sim.min(dim=1, keepdim=True)[0]  # [batch_size, 1]
            prior_sim_max = prior_sim.max(dim=1, keepdim=True)[0]  # [batch_size, 1]
            prior_sim_range = prior_sim_max - prior_sim_min
            prior_sim_range = torch.clamp(prior_sim_range, min=1e-8)
            prior_sim_normalized = (prior_sim - prior_sim_min) / prior_sim_range  # [batch_size, batch_size]
            
            # 2. 对每个查询，归一化负例相似度使其和为1
            prior_sim_neg = prior_sim_normalized.clone()
            prior_sim_neg[mask] = 0  # 将对角线设为0
            neg_sum = prior_sim_neg.sum(dim=1, keepdim=True)  # [batch_size, 1]
            neg_sum = torch.clamp(neg_sum, min=1e-8)
            prior_sim_neg_normalized = prior_sim_neg / neg_sum  # [batch_size, batch_size]
            
            # 3. 计算权重
            numerator = beta - alpha * prior_sim_neg_normalized  # [batch_size, batch_size]
            denominator = beta - alpha / (N - 1)  # 标量
            weights = numerator / denominator  # [batch_size, batch_size]
            
            # 确保正样本对的权重为1（对角线）
            weights = weights * (~mask).float() + mask.float()
        
        # l->r方向
        # 分子：正样本对的相似度
        pos_sim_l2r = torch.diag(sim_matrix)  # [batch_size]
        
        # 分母：exp(正样本) + Σ_k w_k * exp(负样本_k)
        exp_sim_l2r = torch.exp(sim_matrix)  # [batch_size, batch_size]
        # 创建mask排除正样本对（对角线）
        mask = torch.eye(batch_size, device=l.device)
        # 对负样本应用权重
        weighted_exp_sim_l2r = weights * exp_sim_l2r  # [batch_size, batch_size]
        # 正样本项（对角线）直接使用exp，负样本项使用加权后的exp
        pos_exp_l2r = torch.diag(exp_sim_l2r)  # [batch_size]
        neg_weighted_sum_l2r = torch.sum(weighted_exp_sim_l2r * (1 - mask), dim=1)  # [batch_size]，排除对角线
        denominator_l2r = pos_exp_l2r + neg_weighted_sum_l2r
        loss_l2r = -pos_sim_l2r + torch.log(denominator_l2r + 1e-8)
        loss_l2r = torch.mean(loss_l2r)
        
        # r->l方向
        pos_sim_r2l = torch.diag(sim_matrix.t())
        exp_sim_r2l = torch.exp(sim_matrix.t())
        pos_exp_r2l = torch.diag(exp_sim_r2l)
        weighted_exp_sim_r2l = weights.t() * exp_sim_r2l
        neg_weighted_sum_r2l = torch.sum(weighted_exp_sim_r2l * (1 - mask), dim=1)
        denominator_r2l = pos_exp_r2l + neg_weighted_sum_r2l
        loss_r2l = -pos_sim_r2l + torch.log(denominator_r2l + 1e-8)
        loss_r2l = torch.mean(loss_r2l)
        
        return (loss_l2r + loss_r2l) / 2
    else:
        # 如果没有提供先验相似度，退化为标准InfoNCE
        loss_l2r = F.cross_entropy(sim_matrix, labels)
        loss_r2l = F.cross_entropy(sim_matrix.t(), labels)
        return (loss_l2r + loss_r2l) / 2


def consistency_loss(final_emb, name_emb, alignment_pairs, loss_type="mse", tau=0.07):
    """
    计算一致性正则化损失，惩罚训练后相似度与原始Name相似度的差异
    
    Args:
        final_emb: 训练后的最终嵌入 [num_entities, emb_dim]
        name_emb: 原始name嵌入 [num_entities, emb_dim] (已归一化)
        alignment_pairs: 对齐对 [batch_size, 4]，其中[:, 0]是左实体，[:, 1]是右实体
        loss_type: "mse" 或 "ranking"
        tau: 温度参数（用于ranking loss）
    
    Returns:
        loss: 一致性损失值
    """
    batch_size = alignment_pairs.shape[0]
    
    # 提取对齐对的特征
    l_final = final_emb[alignment_pairs[:, 0]]  # [batch_size, emb_dim]
    r_final = final_emb[alignment_pairs[:, 1]]  # [batch_size, emb_dim]
    l_name = name_emb[alignment_pairs[:, 0]]     # [batch_size, emb_dim]
    r_name = name_emb[alignment_pairs[:, 1]]     # [batch_size, emb_dim]
    
    # L2归一化（确保一致性）
    l_final_norm = F.normalize(l_final, p=2, dim=1)
    r_final_norm = F.normalize(r_final, p=2, dim=1)
    # name_emb应该已经是归一化的，但为了安全再次归一化
    l_name_norm = F.normalize(l_name, p=2, dim=1)
    r_name_norm = F.normalize(r_name, p=2, dim=1)
    
    if loss_type == "mse":
        # MSE Loss: ||S(final) - S(name)||^2
        # 计算余弦相似度
        sim_final = torch.sum(l_final_norm * r_final_norm, dim=1)  # [batch_size]
        sim_name = torch.sum(l_name_norm * r_name_norm, dim=1)    # [batch_size]
        # 计算MSE
        loss = torch.mean((sim_final - sim_name) ** 2)
        return loss
    else:  # ranking
        # Ranking Loss: 保持排序一致性
        # 对于每个正样本对，确保final的相似度排序与name的相似度排序一致
        # 使用batch内的负样本进行对比
        
        # 计算正样本对的相似度
        pos_sim_final = torch.sum(l_final_norm * r_final_norm, dim=1)  # [batch_size]
        pos_sim_name = torch.sum(l_name_norm * r_name_norm, dim=1)    # [batch_size]
        
        # 计算与batch内其他样本的相似度（作为负样本）
        # l_final 与所有 r_final 的相似度矩阵
        sim_matrix_final = torch.mm(l_final_norm, r_final_norm.t()) / tau  # [batch_size, batch_size]
        sim_matrix_name = torch.mm(l_name_norm, r_name_norm.t()) / tau   # [batch_size, batch_size]
        
        # 创建mask排除正样本对（对角线）
        mask = 1.0 - torch.eye(batch_size, device=l_final.device)
        
        # 对于每个query，计算与负样本的相似度差异
        # 我们希望：如果name相似度排序是 i > j，则final相似度排序也应该是 i > j
        # 简化实现：使用margin ranking loss
        # 对于每个正样本对，我们希望 final 的相似度至少比负样本高一个margin
        # 但为了保持与name的一致性，我们要求 final 的排序与 name 的排序一致
        
        # 更简单的实现：使用对比学习的方式
        # 计算正样本对与负样本对的相似度差异
        pos_sim_final_expanded = pos_sim_final.unsqueeze(1)  # [batch_size, 1]
        neg_sim_final = sim_matrix_final * mask  # [batch_size, batch_size]
        
        pos_sim_name_expanded = pos_sim_name.unsqueeze(1)  # [batch_size, 1]
        neg_sim_name = sim_matrix_name * mask  # [batch_size, batch_size]
        
        # 计算ranking loss：确保final的排序与name的排序一致
        # 对于每个负样本，如果name中正样本>负样本，则final中也应该正样本>负样本
        # 使用margin ranking loss
        margin = 0.1
        # 计算正样本与负样本的相似度差异
        diff_final = pos_sim_final_expanded - neg_sim_final  # [batch_size, batch_size]
        diff_name = pos_sim_name_expanded - neg_sim_name     # [batch_size, batch_size]
        
        # 如果name中正样本>负样本（diff_name > 0），则final中也应该正样本>负样本（diff_final > 0）
        # 损失：如果name中正样本>负样本但final中正样本<负样本，则惩罚
        name_positive_mask = (diff_name > 0).float()  # [batch_size, batch_size]
        final_negative_mask = (diff_final < margin).float()  # [batch_size, batch_size]
        
        # 只对name中正样本>负样本但final中正样本<负样本的情况计算损失
        loss = torch.mean(name_positive_mask * final_negative_mask * (margin - diff_final) ** 2)
        
        return loss

def load_name_embeddings_for_language(data_path, language, eval_name_model=None, add_noise=False, noise_ratio=0.3):
    """加载指定语言的名称嵌入（增量更新用）"""
    # 必须指定eval_name_model，避免误加载
    if eval_name_model is None:
        raise ValueError("评估时必须指定 eval_name_model 参数，用于加载对应模型的名称嵌入。")
    
    model_suffix = f"_{_safe_model_tag(eval_name_model)}"
    lang_suffix = f"_{language}" if language and language != "en" else ""
    name_file_1 = os.path.join(data_path, f"ent_1_emb_64{model_suffix}{lang_suffix}.txt")
    name_file_2 = os.path.join(data_path, f"ent_2_emb_64{model_suffix}{lang_suffix}.txt")
    
    # 如果指定语言的文件不存在，回退到英文
    if not os.path.exists(name_file_1) or not os.path.exists(name_file_2):
        if language != "en":
            print(f"[评估警告] 未找到{language}语言的名称嵌入文件（模型: {eval_name_model}），回退到英文嵌入进行评估")
            name_file_1 = os.path.join(data_path, f"ent_1_emb_64{model_suffix}.txt")
            name_file_2 = os.path.join(data_path, f"ent_2_emb_64{model_suffix}.txt")
        if not os.path.exists(name_file_1) or not os.path.exists(name_file_2):
            raise FileNotFoundError(
                f"未找到名称向量文件: {name_file_1} 或 {name_file_2}。\n"
                f"请确认已用 process_name_embedding.py 生成模型({eval_name_model})与语言({language})的名称向量。"
            )
    
    kg1_name_emb = np.loadtxt(name_file_1)
    kg2_name_emb = np.loadtxt(name_file_2)
    ent_name_emb = np.array(kg1_name_emb.tolist() + kg2_name_emb.tolist())
    
    if add_noise:
        ent_name_emb = noise_name_emb(ent_name_emb, noise_ratio)
    
    return ent_name_emb

def evaluate(model, dev_alignments, hit_k=[1, 5, 10], num_threads=16, csls=10, 
             eval_languages=None, data_path=None, eval_name_model=None, add_noise=False, noise_ratio=0.3,
             print_negative_sim_stats=True, candidate_mode="restricted", num_ent_kg1=None):
    """
    评估函数，支持多语言评估
    
    Args:
        model: 训练好的模型
        dev_alignments: 验证对齐对
        hit_k: Hits@k 列表
        num_threads: 线程数
        csls: CSLS参数
        eval_languages: 评估语言列表，如["en"], ["zh"], ["ko"], 或["en","zh","ko"]表示all
                        注意：all模式会对同一批对齐对用不同语言分别评估，测试不同语言的效果
        data_path: 数据路径（用于加载多语言嵌入）
        eval_name_model: 评估时使用的名称模型标签（与process_name_embedding.py一致），默认与训练时的name_model一致
        add_noise: 是否添加噪声
        noise_ratio: 噪声比例
        print_negative_sim_stats: 是否打印负相似度统计信息（默认：True）
        candidate_mode: 候选集模式
            - "restricted": 受限候选集（默认，与论文一致，只在对齐对中的实体中评估）
            - "full": 完整候选集（在所有 KG2 实体中评估，更严格）
        num_ent_kg1: KG1 实体数量（仅在 candidate_mode="full" 时需要）
    """
    if eval_languages is None:
        eval_languages = ["en"]
    
    # 保存原始名称嵌入（用于评估后恢复）
    original_name_emb = model.ent_name_emb.clone().detach().cpu().numpy()
    
    # 如果只有一种语言或all模式且只有一种语言，直接评估
    if len(eval_languages) == 1:
        language = eval_languages[0]
        # 增量更新名称嵌入
        if data_path is not None and language:
            try:
                new_name_emb = load_name_embeddings_for_language(
                    data_path, language, eval_name_model, add_noise, noise_ratio
                )
                model.update_name_emb(new_name_emb)
                print(f"[评估] 已加载{language}语言嵌入（模型: {eval_name_model}），开始评估...")
            except Exception as e:
                print(f"[评估警告] 加载{language}语言嵌入失败（模型: {eval_name_model}）: {e}，使用训练时的原始嵌入进行评估")
        
        model.eval()
        with torch.no_grad():
            if candidate_mode == "restricted":
                # 受限候选集评估（与论文一致）
                feat = model()[dev_alignments]
                Lvec, Rvec = feat[:, 0, :].detach().cpu().numpy(), feat[:, 1, :].detach().cpu().numpy()
                Lvec = Lvec / np.linalg.norm(Lvec, axis=-1, keepdims=True)
                Rvec = Rvec / np.linalg.norm(Rvec, axis=-1, keepdims=True)
                print(f"[评估] 候选集模式: restricted (受限候选集，{len(Rvec)} 个 KG2 实体)")
                t_prec_set, acc, t_mrr = eval_alignment_by_sim_mat(Lvec, Rvec, hit_k, num_threads, csls, accurate=True)
                acc = [round(n, 3) for n in acc]
            elif candidate_mode == "full":
                # 完整候选集评估（在所有 KG2 实体中评估）
                if num_ent_kg1 is None:
                    raise ValueError("使用 candidate_mode='full' 时必须提供 num_ent_kg1 参数")
                
                # 生成所有实体的嵌入
                all_embeddings = model().detach().cpu().numpy()
                all_embeddings = all_embeddings / np.linalg.norm(all_embeddings, axis=-1, keepdims=True)
                
                # 提取 KG1 测试实体嵌入
                Lvec = all_embeddings[dev_alignments[:, 0]]  # [N, dim]
                
                # 提取所有 KG2 实体嵌入
                Rvec = all_embeddings[num_ent_kg1:]  # [M, dim]，M 是所有 KG2 实体数量
                
                # 调整 dev_alignments 中的 KG2 索引为相对于 KG2 的索引
                adjusted_ref_indices = dev_alignments[:, 1] - num_ent_kg1  # [N]
                
                print(f"[评估] 候选集模式: full (完整候选集，{len(Rvec)} 个 KG2 实体)")
                
                # 计算相似度矩阵
                from CSLS_ import sim_handler
                sim_mat = sim_handler(Lvec, Rvec, k=csls, nums_threads=num_threads)
                
                # 手动计算排名（因为需要调整 ref 索引）
                ref_num = len(dev_alignments)
                t_num = [0 for k in hit_k]
                t_mean = 0
                t_mrr = 0
                t_prec_set = set()
                
                for i in range(ref_num):
                    ref = adjusted_ref_indices[i]  # 参考实体在 KG2 中的相对索引
                    rank = (-sim_mat[i, :]).argsort()
                    rank_index = np.where(rank == ref)[0][0]
                    t_mean += (rank_index + 1)
                    t_mrr += 1 / (rank_index + 1)
                    t_prec_set.add((ref, rank[0]))
                    for j in range(len(hit_k)):
                        if rank_index < hit_k[j]:
                            t_num[j] += 1
                
                acc = np.array(t_num) / ref_num * 100
                acc = [round(n, 2) for n in acc]
                t_mean /= ref_num
                t_mrr = t_mrr / ref_num if ref_num > 0 else 0.0
                
                print(f"accurate results: hits@{hit_k} = {acc}, mr = {t_mean:.3f}, mrr = {t_mrr:.3f}")
            else:
                raise ValueError(f"不支持的 candidate_mode: {candidate_mode}，可选: restricted, full")
            
            # 计算负相似度指标
            if print_negative_sim_stats:
                # 计算相似度矩阵（用于获取真实对齐对的相似度）
                from CSLS_ import sim_handler
                if candidate_mode == "restricted":
                    sim_mat = sim_handler(Lvec, Rvec, k=csls, nums_threads=num_threads)
                    # 提取真实对齐对的相似度（对角线元素）
                    true_similarities = np.diag(sim_mat)
                else:
                    # 完整候选集模式下，sim_mat 已经在上面计算过了
                    # 从 sim_mat 中提取真实对齐对的相似度
                    true_similarities = sim_mat[np.arange(len(dev_alignments)), adjusted_ref_indices]
                
                # 统计负相似度
                negative_sim_mask = true_similarities < 0
                negative_count = np.sum(negative_sim_mask)
                negative_rate = negative_count / len(true_similarities) * 100
                
                negative_sims = true_similarities[negative_sim_mask]
                positive_sims = true_similarities[~negative_sim_mask]
                
                # 打印负相似度统计信息
                print(f"\n{'='*60}")
                print(f"[负相似度统计]")
                print(f"{'='*60}")
                print(f"总对齐对数: {len(true_similarities)}")
                print(f"负相似度数量: {negative_count} ({negative_rate:.2f}%)")
                print(f"正相似度数量: {len(positive_sims)} ({100-negative_rate:.2f}%)")
                if len(negative_sims) > 0:
                    print(f"\n负相似度统计:")
                    print(f"  均值: {np.mean(negative_sims):.4f}")
                    print(f"  中位数: {np.median(negative_sims):.4f}")
                    print(f"  最小值: {np.min(negative_sims):.4f}")
                    print(f"  最大值: {np.max(negative_sims):.4f}")
                    print(f"  标准差: {np.std(negative_sims):.4f}")
                if len(positive_sims) > 0:
                    print(f"\n正相似度统计:")
                    print(f"  均值: {np.mean(positive_sims):.4f}")
                    print(f"  中位数: {np.median(positive_sims):.4f}")
                    print(f"  最小值: {np.min(positive_sims):.4f}")
                    print(f"  最大值: {np.max(positive_sims):.4f}")
                print(f"\n整体相似度统计:")
                print(f"  均值: {np.mean(true_similarities):.4f}")
                print(f"  中位数: {np.median(true_similarities):.4f}")
                print(f"  最小值: {np.min(true_similarities):.4f}")
                print(f"  最大值: {np.max(true_similarities):.4f}")
                print(f"  标准差: {np.std(true_similarities):.4f}")
                print(f"{'='*60}\n")
        
        # 恢复原始名称嵌入
        model.update_name_emb(original_name_emb)
        return t_prec_set, acc, t_mrr
    else:
        # all模式：对每个对齐对用三种语言分别评估，测试不同语言嵌入的效果
        # 注意：这是为了测试不同语言的效果，不是重复评估
        results = {}
        all_acc = []
        all_mrr = []
        
        for language in eval_languages:
            # 增量更新名称嵌入
            if data_path is not None:
                try:
                    new_name_emb = load_name_embeddings_for_language(
                        data_path, language, eval_name_model, add_noise, noise_ratio
                    )
                    model.update_name_emb(new_name_emb)
                    print(f"[评估-{language}] 已加载{language}语言嵌入（模型: {eval_name_model}）")
                except Exception as e:
                    print(f"[评估-{language}警告] 加载{language}语言嵌入失败（模型: {eval_name_model}）: {e}，跳过该语言")
                    continue
            
            model.eval()
            with torch.no_grad():
                if candidate_mode == "restricted":
                    # 受限候选集评估（与论文一致）
                    feat = model()[dev_alignments]
                    Lvec, Rvec = feat[:, 0, :].detach().cpu().numpy(), feat[:, 1, :].detach().cpu().numpy()
                    Lvec = Lvec / np.linalg.norm(Lvec, axis=-1, keepdims=True)
                    Rvec = Rvec / np.linalg.norm(Rvec, axis=-1, keepdims=True)
                    print(f"[评估-{language}] 候选集模式: restricted (受限候选集，{len(Rvec)} 个 KG2 实体)")
                    t_prec_set, acc, t_mrr = eval_alignment_by_sim_mat(Lvec, Rvec, hit_k, num_threads, csls, accurate=True)
                    acc = [round(n, 3) for n in acc]
                    
                    # 计算负相似度指标（多语言模式）
                    if print_negative_sim_stats:
                        from CSLS_ import sim_handler
                        sim_mat = sim_handler(Lvec, Rvec, k=csls, nums_threads=num_threads)
                        true_similarities = np.diag(sim_mat)
                        negative_count = np.sum(true_similarities < 0)
                        negative_rate = negative_count / len(true_similarities) * 100
                        print(f"[评估-{language}] hits@{hit_k} = {acc}, mrr = {t_mrr:.3f}, 负相似度: {negative_count}/{len(true_similarities)} ({negative_rate:.2f}%)")
                    else:
                        print(f"[评估-{language}] hits@{hit_k} = {acc}, mrr = {t_mrr:.3f}")
                elif candidate_mode == "full":
                    # 完整候选集评估（在所有 KG2 实体中评估）
                    if num_ent_kg1 is None:
                        raise ValueError("使用 candidate_mode='full' 时必须提供 num_ent_kg1 参数")
                    
                    # 生成所有实体的嵌入
                    all_embeddings = model().detach().cpu().numpy()
                    all_embeddings = all_embeddings / np.linalg.norm(all_embeddings, axis=-1, keepdims=True)
                    
                    # 提取 KG1 测试实体嵌入
                    Lvec = all_embeddings[dev_alignments[:, 0]]  # [N, dim]
                    
                    # 提取所有 KG2 实体嵌入
                    Rvec = all_embeddings[num_ent_kg1:]  # [M, dim]
                    
                    # 调整 dev_alignments 中的 KG2 索引为相对于 KG2 的索引
                    adjusted_ref_indices = dev_alignments[:, 1] - num_ent_kg1  # [N]
                    
                    print(f"[评估-{language}] 候选集模式: full (完整候选集，{len(Rvec)} 个 KG2 实体)")
                    
                    # 计算相似度矩阵并手动计算排名
                    from CSLS_ import sim_handler
                    sim_mat = sim_handler(Lvec, Rvec, k=csls, nums_threads=num_threads)
                    
                    ref_num = len(dev_alignments)
                    t_num = [0 for k in hit_k]
                    t_mean = 0
                    t_mrr = 0
                    t_prec_set = set()
                    
                    for i in range(ref_num):
                        ref = adjusted_ref_indices[i]
                        rank = (-sim_mat[i, :]).argsort()
                        rank_index = np.where(rank == ref)[0][0]
                        t_mean += (rank_index + 1)
                        t_mrr += 1 / (rank_index + 1)
                        t_prec_set.add((ref, rank[0]))
                        for j in range(len(hit_k)):
                            if rank_index < hit_k[j]:
                                t_num[j] += 1
                    
                    acc = np.array(t_num) / ref_num * 100
                    acc = [round(n, 2) for n in acc]
                    t_mean /= ref_num
                    t_mrr = t_mrr / ref_num if ref_num > 0 else 0.0
                    
                    print(f"[评估-{language}] accurate results: hits@{hit_k} = {acc}, mr = {t_mean:.3f}, mrr = {t_mrr:.3f}")
                    
                    # 计算负相似度指标（多语言模式）
                    if print_negative_sim_stats:
                        true_similarities = sim_mat[np.arange(ref_num), adjusted_ref_indices]
                        negative_count = np.sum(true_similarities < 0)
                        negative_rate = negative_count / len(true_similarities) * 100
                        print(f"[评估-{language}] 负相似度: {negative_count}/{len(true_similarities)} ({negative_rate:.2f}%)")
                else:
                    raise ValueError(f"不支持的 candidate_mode: {candidate_mode}，可选: restricted, full")
                
                results[language] = {"acc": acc, "mrr": t_mrr, "prec_set": t_prec_set}
                all_acc.append(acc)
                all_mrr.append(t_mrr)
        
        # 恢复原始名称嵌入
        model.update_name_emb(original_name_emb)
        
        # 计算平均结果（所有语言的准确率平均值）
        if len(all_acc) > 0:
            avg_acc = [round(sum(acc[i] for acc in all_acc) / len(all_acc), 3) for i in range(len(hit_k))]
            avg_mrr = round(sum(all_mrr) / len(all_mrr), 3)
            print(f"[评估-平均] hits@{hit_k} = {avg_acc}, mrr = {avg_mrr:.3f} (基于{len(all_acc)}种语言的平均值)")
            return results.get(eval_languages[0], {}).get("prec_set", set()), avg_acc, avg_mrr
        else:
            # 如果所有语言都加载失败，使用原始嵌入评估
            model.eval()
            with torch.no_grad():
                feat = model()[dev_alignments]
                Lvec, Rvec = feat[:, 0, :].detach().cpu().numpy(), feat[:, 1, :].detach().cpu().numpy()
                Lvec = Lvec / np.linalg.norm(Lvec, axis=-1, keepdims=True)
                Rvec = Rvec / np.linalg.norm(Rvec, axis=-1, keepdims=True)
                t_prec_set, acc, t_mrr = eval_alignment_by_sim_mat(Lvec, Rvec, hit_k, num_threads, csls, accurate=True)
                acc = [round(n, 3) for n in acc]
            return t_prec_set, acc, t_mrr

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

def train(model:nn.Module, alignment_pairs, dev_alignments, epochs=1500, learning_rate=0.01, weight_decay=0.001, gamma=1.0, hit_k=[1, 5, 10], loss_type="triplet", tau=0.07, gradient_accumulation_steps=1, eval_languages=None, data_path=None, name_model=None, eval_name_model=None, add_noise=False, noise_ratio=0.3, save_checkpoint=False, checkpoint_dir="checkpoints", data_name="icews_wiki", use_mochi=False, mochi_k=5, mochi_alpha=0.5, hard_negative_mode="mix", distractor_emb=None, warmup_epochs=0, use_consistency=False, consistency_beta=0.1, consistency_type="mse", soft_similarity_type="pretrained", soft_weight_alpha=1.3, soft_weight_beta=0.7, soft_weight_mode="standard", entity_names=None, candidate_mode="restricted", num_ent_kg1=None):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    # 创建学习率调度器（如果warmup_epochs > 0）
    scheduler = None
    if warmup_epochs > 0:
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_epochs,
            num_training_steps=epochs
        )
        print(f"学习率调度: Warmup ({warmup_epochs} epochs) + Cosine Annealing")
    else:
        print(f"学习率调度: 无（固定学习率 {learning_rate}）")
    
    print(f"parameters: {get_n_params(model)}")
    
    # 为Soft-InfoNCE准备先验相似度数据
    name_emb_for_prior = None
    if loss_type == "soft_infonce":
        if soft_similarity_type == "pretrained":
            # 使用预训练名称嵌入（断开梯度连接，避免计算图冲突）
            with torch.no_grad():
                name_emb_for_prior = model.get_name_feature().detach()  # [num_entities, emb_dim]
            print(f"[Soft-InfoNCE] 使用预训练名称嵌入计算先验相似度，形状: {name_emb_for_prior.shape}")
        elif soft_similarity_type == "bm25":
            if entity_names is None:
                # 尝试从data_path加载实体名称
                if data_path is not None:
                    try:
                        entity_names = load_entity_names(data_path, language=name_model if name_model else "en")
                        print(f"[Soft-InfoNCE] 已加载实体名称用于BM25计算，共 {len(entity_names)} 个实体")
                    except Exception as e:
                        print(f"[Soft-InfoNCE警告] 无法加载实体名称: {e}，将使用预训练相似度")
                        soft_similarity_type = "pretrained"
                        with torch.no_grad():
                            name_emb_for_prior = model.get_name_feature().detach()
                else:
                    print(f"[Soft-InfoNCE警告] 未提供entity_names且无法从data_path加载，将使用预训练相似度")
                    soft_similarity_type = "pretrained"
                    with torch.no_grad():
                        name_emb_for_prior = model.get_name_feature().detach()
            else:
                print(f"[Soft-InfoNCE] 使用提供的实体名称进行BM25计算，共 {len(entity_names)} 个实体")
        print(f"[Soft-InfoNCE] 先验相似度类型: {soft_similarity_type}, 权重计算方式: {soft_weight_mode}, 权重系数alpha: {soft_weight_alpha}, beta: {soft_weight_beta}")
        
        # 如果使用quality_aware或gated模式，需要准备结构嵌入
        struct_emb_for_prior = None
        if soft_weight_mode == "quality_aware" or soft_weight_mode == "gated":
            with torch.no_grad():
                struct_emb_for_prior = model.get_structure_feature()  # [num_entities, emb_dim] 或 None
                if struct_emb_for_prior is not None:
                    struct_emb_for_prior = struct_emb_for_prior.detach()
                    if soft_weight_mode == "quality_aware":
                        print(f"[Soft-InfoNCE] 已准备结构嵌入用于质量感知权重计算，形状: {struct_emb_for_prior.shape}")
                    else:
                        print(f"[Soft-InfoNCE] 已准备结构嵌入用于动态门控相似度计算，形状: {struct_emb_for_prior.shape}")
                else:
                    if soft_weight_mode == "quality_aware":
                        print(f"[Soft-InfoNCE警告] 模型未使用结构特征，quality_aware模式将只使用名称相似度")
                    else:
                        print(f"[Soft-InfoNCE警告] 模型未使用结构特征，gated模式将只使用名称相似度")

    losses = []
    t_prec = []
    accs = []
    t_mrrs = []
    best_acc = [0] * len(hit_k)
    best_mrr = 0
    batch_size = len(alignment_pairs)
    
    # 梯度累积：计算每个子batch的大小
    if gradient_accumulation_steps > 1:
        sub_batch_size = batch_size // gradient_accumulation_steps
        remainder = batch_size % gradient_accumulation_steps
        print(f"Gradient accumulation enabled: {gradient_accumulation_steps} steps, sub_batch_size={sub_batch_size}, remainder={remainder}")
    else:
        sub_batch_size = batch_size
        print(f"Gradient accumulation disabled (gradient_accumulation_steps=1)")
    
    for i in tqdm(range(epochs)):
        ### forward
        model.train()
        optimizer.zero_grad()
        
        total_loss = 0.0
        num_processed = 0
        
        # 梯度累积：将batch分成多个子batch
        if gradient_accumulation_steps > 1:
            for step in range(gradient_accumulation_steps):
                # 计算当前子batch的范围
                start_idx = step * sub_batch_size
                if step == gradient_accumulation_steps - 1:
                    # 最后一个子batch包含余数
                    end_idx = batch_size
                else:
                    end_idx = start_idx + sub_batch_size
                
                sub_batch = alignment_pairs[start_idx:end_idx]
                if len(sub_batch) == 0:
                    continue
                
                # 前向传播
                feat = model()[sub_batch]
                ### loss
                l, r, fl, fr = feat[:, 0, :], feat[:, 1, :], feat[:, 2, :], feat[:, 3, :]
                sub_batch_len = len(sub_batch)
                
                if loss_type == "infonce":
                    # InfoNCE loss: 使用in-batch negatives
                    # 可选MoCHi增强：合成困难负样本
                    loss = infonce_loss(l, r, tau, use_mochi=use_mochi, mochi_k=mochi_k, mochi_alpha=mochi_alpha,
                                      hard_negative_mode=hard_negative_mode, distractor_emb=distractor_emb)
                elif loss_type == "dcl":
                    # DCL loss: 从分母中移除正样本项，只使用负样本
                    loss = dcl_loss(l, r, tau)
                elif loss_type == "soft_infonce":
                    # Soft-InfoNCE loss: 使用先验相似度加权负样本
                    # 计算当前batch的先验相似度矩阵（在no_grad上下文中计算，避免计算图冲突）
                    device = l.device
                    with torch.no_grad():
                        prior_sim = compute_prior_similarity_matrix(
                            sub_batch, 
                            similarity_type=soft_similarity_type,
                            name_emb=name_emb_for_prior.to(device) if name_emb_for_prior is not None else None,
                            entity_names=entity_names,
                            device=device
                        )
                    # 确保prior_sim不需要梯度
                    prior_sim = prior_sim.detach().requires_grad_(False)
                    # 根据权重计算方式决定是否需要传递额外参数
                    if soft_weight_mode == "quality_aware" or soft_weight_mode == "gated":
                        loss = soft_infonce_loss(
                            l, r, tau, prior_sim=prior_sim, 
                            soft_weight_alpha=soft_weight_alpha, 
                            soft_weight_beta=soft_weight_beta,
                            soft_weight_mode=soft_weight_mode,
                            name_emb=name_emb_for_prior.to(device) if name_emb_for_prior is not None else None,
                            struct_emb=struct_emb_for_prior.to(device) if struct_emb_for_prior is not None else None,
                            alignment_pairs=sub_batch,
                            device=device
                        )
                    else:
                        loss = soft_infonce_loss(
                            l, r, tau, prior_sim=prior_sim, 
                            soft_weight_alpha=soft_weight_alpha, 
                            soft_weight_beta=soft_weight_beta,
                            soft_weight_mode=soft_weight_mode
                        )
                else:
                    # 原有triplet loss
                    loss = torch.sum(nn.ReLU()(gamma + l1(l, r) - l1(l, fr)) + nn.ReLU()(gamma + l1(l, r) - l1(fl, r))) / sub_batch_len
                
                # 一致性正则化损失
                if use_consistency:
                    # 获取最终嵌入和原始name嵌入
                    final_emb = model()  # [num_entities, emb_dim]
                    name_emb = model.get_name_feature()  # [num_entities, emb_dim]
                    # 计算一致性损失
                    loss_consistency = consistency_loss(final_emb, name_emb, sub_batch, loss_type=consistency_type, tau=tau)
                    # 总损失 = 主损失 + 一致性正则化
                    loss = loss + consistency_beta * loss_consistency
                
                # 梯度累积：将loss除以accumulation_steps
                loss = loss / gradient_accumulation_steps
                total_loss += loss.item() * gradient_accumulation_steps
                num_processed += sub_batch_len
                
                ### backward
                loss.backward(retain_graph=(step < gradient_accumulation_steps - 1))
            
            # 所有子batch累积完成后，执行一次optimizer.step()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()  # 更新学习率
            avg_loss = total_loss / num_processed if num_processed > 0 else 0.0
            losses.append(avg_loss)
        else:
            # 原有逻辑：不使用梯度累积
            feat = model()[alignment_pairs]
            ### loss
            l, r, fl, fr = feat[:, 0, :], feat[:, 1, :], feat[:, 2, :], feat[:, 3, :]
            if loss_type == "infonce":
                # InfoNCE loss: 使用in-batch negatives
                # 可选MoCHi增强：合成困难负样本
                loss = infonce_loss(l, r, tau, use_mochi=use_mochi, mochi_k=mochi_k, mochi_alpha=mochi_alpha,
                                  hard_negative_mode=hard_negative_mode, distractor_emb=distractor_emb)
            elif loss_type == "dcl":
                # DCL loss: 从分母中移除正样本项，只使用负样本
                loss = dcl_loss(l, r, tau)
            elif loss_type == "soft_infonce":
                # Soft-InfoNCE loss: 使用先验相似度加权负样本
                # 计算当前batch的先验相似度矩阵（在no_grad上下文中计算，避免计算图冲突）
                device = l.device
                with torch.no_grad():
                    prior_sim = compute_prior_similarity_matrix(
                        alignment_pairs, 
                        similarity_type=soft_similarity_type,
                        name_emb=name_emb_for_prior.to(device) if name_emb_for_prior is not None else None,
                        entity_names=entity_names,
                        device=device
                    )
                # 确保prior_sim不需要梯度
                prior_sim = prior_sim.detach().requires_grad_(False)
                # 根据权重计算方式决定是否需要传递额外参数
                if soft_weight_mode == "quality_aware" or soft_weight_mode == "gated":
                    loss = soft_infonce_loss(
                        l, r, tau, prior_sim=prior_sim, 
                        soft_weight_alpha=soft_weight_alpha, 
                        soft_weight_beta=soft_weight_beta,
                        soft_weight_mode=soft_weight_mode,
                        name_emb=name_emb_for_prior.to(device) if name_emb_for_prior is not None else None,
                        struct_emb=struct_emb_for_prior.to(device) if struct_emb_for_prior is not None else None,
                        alignment_pairs=alignment_pairs,
                        device=device
                    )
                else:
                    loss = soft_infonce_loss(
                        l, r, tau, prior_sim=prior_sim, 
                        soft_weight_alpha=soft_weight_alpha, 
                        soft_weight_beta=soft_weight_beta,
                        soft_weight_mode=soft_weight_mode
                    )
            else:
                # 原有triplet loss
                loss = torch.sum(nn.ReLU()(gamma + l1(l, r) - l1(l, fr)) + nn.ReLU()(gamma + l1(l, r) - l1(fl, r))) / batch_size
            
            # 一致性正则化损失
            if use_consistency:
                # 获取最终嵌入和原始name嵌入
                final_emb = model()  # [num_entities, emb_dim]
                name_emb = model.get_name_feature()  # [num_entities, emb_dim]
                # 计算一致性损失
                loss_consistency = consistency_loss(final_emb, name_emb, alignment_pairs, loss_type=consistency_type, tau=tau)
                # 总损失 = 主损失 + 一致性正则化
                loss = loss + consistency_beta * loss_consistency
            
            ### backward
            losses.append(loss.item())
            loss.backward(retain_graph=True)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()  # 更新学习率
        # 打印当前学习率（如果有调度器，在前几个epoch或每10个epoch打印）
        # 注意：需要在scheduler.step()之后调用get_last_lr()
        if scheduler is not None and ((i + 1) % 10 == 0 or i < warmup_epochs):
            current_lr = scheduler.get_last_lr()[0]
            print(f"[Epoch {i+1}/{epochs}] Current LR: {current_lr:.6f}")
        
        ### evaluate
        if (i + 1) % 10 == 0:
            t_prec_set, acc, t_mrr = evaluate(model, dev_alignments, hit_k, 
                                             eval_languages=eval_languages, 
                                             data_path=data_path, 
                                             eval_name_model=eval_name_model,
                                             add_noise=add_noise,
                                             noise_ratio=noise_ratio,
                                             print_negative_sim_stats=True,
                                             candidate_mode=candidate_mode,
                                             num_ent_kg1=num_ent_kg1)

            # 更新最佳指标（修复变量名冲突：使用 j 而不是 i）
            for j in range(len(hit_k)):
                if best_acc[j] < acc[j]:
                    best_acc[j] = acc[j]
            if best_mrr < t_mrr:
                best_mrr = t_mrr
                # 如果达到最佳MRR，保存checkpoint（使用外层的 epoch 索引 i）
                if save_checkpoint:
                    checkpoint_path = os.path.join(checkpoint_dir, f"{data_name}_best_epoch_{i+1}.pt")
                    torch.save({
                        'epoch': i + 1,
                        'model_state_dict': model.state_dict(),
                        'best_acc': best_acc,
                        'best_mrr': best_mrr,
                        'acc': acc,
                        'mrr': t_mrr,
                    }, checkpoint_path)
                    print(f"[checkpoint] 保存最佳模型到: {checkpoint_path} (epoch {i+1}, MRR={t_mrr:.3f})")
            
            print(f"//best results: hits@{hit_k} = {best_acc}, mrr = {best_mrr:.3f}//")
            accs.append(acc)
            t_mrrs.append(t_mrr)
            t_prec.append(t_prec_set)
            
            # 定期保存checkpoint（每10个epoch）
            if save_checkpoint and (i + 1) % 10 == 0:
                checkpoint_path = os.path.join(checkpoint_dir, f"{data_name}_epoch_{i+1}.pt")
                torch.save({
                    'epoch': i + 1,
                    'model_state_dict': model.state_dict(),
                    'best_acc': best_acc,
                    'best_mrr': best_mrr,
                    'acc': acc,
                    'mrr': t_mrr,
                }, checkpoint_path)
    return losses, t_prec, accs, t_mrrs, best_acc, best_mrr




if __name__ == "__main__":
    ### hyper parmeters
    parser = argparse.ArgumentParser(description="Simple-HHEA Experiment")
    parser.add_argument("--data", type=str, default="icews_wiki")
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--random_seed", type=int, default=12306)
    ###### ablation settings
    parser.add_argument("--add_noise", action="store_true")
    parser.add_argument("--noise_ratio", type=float, default=0.3)
    parser.add_argument("--no_structure", action="store_true")
    parser.add_argument("--no_time", action="store_true")
    ###### training settings
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--wd", type=float, default=0.001)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--loss_type", type=str, default="triplet", choices=["triplet", "infonce", "dcl", "soft_infonce"],
                        help="Loss type: 'triplet' for margin-based triplet loss, 'infonce' for InfoNCE loss, 'dcl' for Decoupled Contrastive Learning loss, 'soft_infonce' for Soft-InfoNCE loss")
    parser.add_argument("--tau", type=float, default=0.07,
                        help="Temperature parameter for InfoNCE/DCL loss (used when loss_type=infonce or dcl)")
    parser.add_argument("--use_mochi", action="store_true",
                        help="Enable MoCHi (Mixing of Contrastive Hard Negatives) enhancement for InfoNCE loss. "
                             "Synthesizes hard negative samples by mixing anchor with top-K similar negatives.")
    parser.add_argument("--mochi_k", type=int, default=5,
                        help="Number of top-K hard negatives to select for MoCHi (default: 5). "
                             "Only used when --use_mochi is enabled.")
    parser.add_argument("--mochi_alpha", type=float, default=0.5,
                        help="Mixup interpolation parameter for MoCHi (default: 0.5). "
                             "Range [0,1]. Higher alpha means synthesized samples are closer to anchor. "
                             "Only used when --use_mochi is enabled and --hard_negative_mode=mix.")
    parser.add_argument("--hard_negative_mode", type=str, default="mix", 
                        choices=["mix", "topk", "extracted"],
                        help="Hard negative sample mode (default: mix). "
                             "Only used when --use_mochi is enabled. "
                             "Options: 'mix' (Mixup synthesis), 'topk' (direct Top-K), 'extracted' (use extracted distractors)")
    parser.add_argument("--load_distractor_emb", action="store_true",
                        help="Load distractor entity embeddings for use as hard negatives. "
                             "Requires --distractor_tag to identify distractor files. "
                             "Only used when --hard_negative_mode=extracted.")
    parser.add_argument("--distractor_emb_file", type=str, default=None,
                        help="Path to distractor embeddings file (e.g., 'ent_2_distractor_distract_train_emb_64_albert-base-v2.txt'). "
                             "If not specified, will try to load from distractor_tag. "
                             "Only used when --hard_negative_mode=extracted and --load_distractor_emb is enabled.")
    parser.add_argument("--exclude_distractors", action="store_true",
                        help="Exclude distractor entities from training alignments. "
                             "Requires distractor_info_{tag}.json file to identify distractor ID range. "
                             "Useful when distractors are merged into KG2 but you want to train without them.")
    parser.add_argument("--distractor_tag", type=str, default=None,
                        help="Tag to identify distractor files (e.g., 'distract_train'). "
                             "Used for: 1) --exclude_distractors (to load distractor_info), "
                             "2) --load_distractor_emb (to auto-construct embedding file path)")
    parser.add_argument("--structure_type", type=str, default="deepwalk", choices=["deepwalk", "semantic"],
                        help="Structure embedding type: deepwalk (default) or semantic (neighbor name aggregation)")
    parser.add_argument("--structure_model", type=str, default="albert-base-v2",
                        help="【当使用 --structure_type semantic 时必须指定】语义结构特征使用的模型标签，"
                             "与 train_semantic_gat.py 的 --name_model 一致。例如: albert-base-v2, BAAI/bge-m3。"
                             "默认与 --name_model 相同（如果需要独立控制，请显式指定）。")
    parser.add_argument("--structure_language", type=str, default=None,
                        help="语义结构特征使用的语言（与 train_semantic_gat.py 的 --name_language 一致）。"
                             "默认与 --name_language 相同。")
    parser.add_argument("--structure_config_tag", type=str, default=None,
                        help="语义结构特征的训练配置标识（可选）。如果指定，将加载带完整配置标识的文件（新格式）。"
                             "格式示例: 'convtransformer_hop1_heads2_hdim64_do0p1_selfloop_directed'。"
                             "如果不指定，将尝试加载只带模型和语言的文件（旧格式，向后兼容）。"
                             "配置标识应与 train_semantic_gat.py 生成的文件名中的配置部分一致。")
    parser.add_argument("--structure_whiten", action="store_true",
                        help="Apply PCA+whitening to structure embeddings before training (similar to name embeddings).")
    parser.add_argument("--structure_whiten_dim", type=int, default=8,
                        help="Target dim when applying structure whitening (default: 8). Ignored if --structure_whiten not set.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1,
                        help="Number of gradient accumulation steps. Set to 1 to disable (default). Larger values reduce memory usage but increase training time.")
    parser.add_argument("--warmup_epochs", type=int, default=0,
                        help="Number of warmup epochs for learning rate scheduling. 0 means no warmup (default). When > 0, uses warmup + cosine annealing.")
    parser.add_argument("--name_model", type=str, default="albert-base-v2",
                        help="【必须指定】名称向量生成所用模型标签，用于加载对应的名称向量文件（与 process_name_embedding.py 的 --model 一致）。"
                             "例如: albert-base-v2, BAAI/bge-m3。不指定将报错，避免误加载错误的文件。")
    parser.add_argument("--name_language", type=str, default="en",
                        help="名称向量语言后缀（与 process_name_embedding.py 的 --language 一致），默认 en")
    parser.add_argument("--remove_url_prefix", action="store_true",
                        help="使用去除URL前缀的名称嵌入（与 process_name_embedding.py 的 --remove_url_prefix 一致）")
    parser.add_argument("--eval_languages", type=str, default="en",
                        help="评估语言，可选: en, zh, ko, 或 all（三种都评估）。多个语言用逗号分隔，如 'en,zh,ko'。默认 en")
    parser.add_argument("--eval_name_model", type=str, default=None,
                        help="评估时使用的名称模型标签（与 process_name_embedding.py 的 --model 一致）。"
                             "默认与 --name_model 相同。如果评估时想使用不同的模型，可以显式指定。")
    parser.add_argument("--eval_only", action="store_true",
                        help="只评估不训练，需要配合 --checkpoint 使用")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="模型checkpoint路径（用于加载已训练的模型进行评估）")
    parser.add_argument("--save_checkpoint", action="store_true",
                        help="训练时保存checkpoint（每10个epoch保存一次）")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints",
                        help="checkpoint保存目录（默认: checkpoints）")
    parser.add_argument("--candidate_mode", type=str, default="full", choices=["restricted", "full"],
                        help="候选集模式（默认: full）。"
                             "restricted: 受限候选集（与论文一致，只在对齐对中的实体中评估，候选集大小 = 对齐对数量）。"
                             "full: 完整候选集（在所有 KG2 实体中评估，更严格，候选集大小 = 所有 KG2 实体数量）。")
    ###### 相似度退化问题解决方案
    parser.add_argument("--use_residual", action="store_true",
                        help="启用残差连接架构：H_final = H_name + λ · f_fusion(H_struct, H_time)")
    parser.add_argument("--residual_lambda", type=float, default=0.1,
                        help="残差连接权重λ（默认: 0.1）。控制其他特征对最终嵌入的影响程度。")
    parser.add_argument("--use_gated_fusion", action="store_true",
                        help="启用门控自适应融合：使用门控机制动态决定name和其他特征的权重")
    parser.add_argument("--use_consistency", action="store_true",
                        help="启用一致性正则化：在损失中加入正则项，惩罚训练后相似度与原始Name相似度的差异")
    parser.add_argument("--consistency_beta", type=float, default=0.1,
                        help="一致性正则化权重β（默认: 0.1）。控制一致性损失在总损失中的权重。")
    parser.add_argument("--consistency_type", type=str, default="mse", choices=["mse", "ranking"],
                        help="一致性损失类型（默认: mse）。'mse'使用MSE损失，'ranking'使用排序损失。")
    ###### Soft-InfoNCE settings
    parser.add_argument("--soft_similarity_type", type=str, default="pretrained", choices=["pretrained", "bm25"],
                        help="Soft-InfoNCE先验相似度类型（默认: pretrained）。'pretrained'使用预训练名称嵌入的余弦相似度，'bm25'使用BM25分数。仅在loss_type=soft_infonce时使用。")
    parser.add_argument("--soft_weight_alpha", type=float, default=1.3,
                        help="Soft-InfoNCE权重计算超参数α（默认: 1.3，论文最优设置）。控制先验相似度对负样本权重的影响程度。仅在loss_type=soft_infonce时使用。")
    parser.add_argument("--soft_weight_beta", type=float, default=0.7,
                        help="Soft-InfoNCE权重计算超参数β（默认: 0.7，论文最优设置）。控制权重计算的归一化。仅在loss_type=soft_infonce时使用。")
    parser.add_argument("--soft_weight_mode", type=str, default="standard", choices=["standard", "quality_aware", "gated"],
                        help="Soft-InfoNCE权重计算方式（默认: standard）。'standard'使用论文标准公式，'quality_aware'使用质量感知权重（引入Q_n和Q_s因子），'gated'使用动态门控相似度（通过名称置信度门控因子λ_i动态混合名称和结构相似度）。仅在loss_type=soft_infonce时使用。")
    args = parser.parse_args()
    
    ### basic settings
    data = args.data
    device = f"cuda:{args.cuda}" if torch.cuda.is_available() and args.cuda >= 0 else "cpu"
    use_time = ("icews_wiki" in data or "icews_yago" in data) and not args.no_time
    use_structure = not args.no_structure
    print(f"start exp: loss_type={args.loss_type}, structure_type={args.structure_type}, structure_whiten={args.structure_whiten}, noise_ratio={args.noise_ratio}, data=\"{args.data}\", use_structure={use_structure}, use_time={use_time}, gradient_accumulation_steps={args.gradient_accumulation_steps}")
    ### random settings
    fixed(args.random_seed)

    ### load datas
    data_path = os.path.join("data", data)
    all_triples, node_size, rel_size = load_triples(data_path, True)
    print(f"node_size={node_size} , rel_size={rel_size}")

    train_alignments = load_alignments(os.path.join(data_path, "sup_pairs"))
    dev_alignments = load_alignments(os.path.join(data_path, "ref_pairs"))
    
    # 如果指定排除干扰项，过滤掉干扰项实体
    if args.exclude_distractors:
        if args.distractor_tag is None:
            print("[warning] --exclude_distractors 已指定但未提供 --distractor_tag，跳过干扰项过滤")
        else:
            distractor_info_path = os.path.join(data_path, f"distractor_info_{args.distractor_tag}.json")
            if os.path.exists(distractor_info_path):
                with open(distractor_info_path, "r", encoding="utf-8") as f:
                    distractor_info = json.load(f)
                distractor_start = distractor_info.get("distractor_id_start")
                distractor_end = distractor_info.get("distractor_id_end")
                
                if distractor_start and distractor_end:
                    # 过滤训练对齐对：排除包含干扰项实体的对齐对
                    original_train_len = len(train_alignments)
                    train_alignments = train_alignments[
                        ~((train_alignments[:, 1] >= distractor_start) & (train_alignments[:, 1] <= distractor_end))
                    ]
                    filtered_train_len = len(train_alignments)
                    
                    # 过滤验证对齐对：排除包含干扰项实体的对齐对
                    original_dev_len = len(dev_alignments)
                    dev_alignments = dev_alignments[
                        ~((dev_alignments[:, 1] >= distractor_start) & (dev_alignments[:, 1] <= distractor_end))
                    ]
                    filtered_dev_len = len(dev_alignments)
                    
                    print(f"[info] 已排除干扰项实体（ID范围: {distractor_start}-{distractor_end}）")
                    print(f"[info] 训练对齐对: {original_train_len} -> {filtered_train_len} (排除 {original_train_len - filtered_train_len} 对)")
                    print(f"[info] 验证对齐对: {original_dev_len} -> {filtered_dev_len} (排除 {original_dev_len - filtered_dev_len} 对)")
                else:
                    print(f"[warning] 干扰项信息文件格式错误，跳过过滤")
            else:
                print(f"[warning] 未找到干扰项信息文件 {distractor_info_path}，跳过过滤")
    
    print(f"Train/Val: {len(train_alignments)}/{len(dev_alignments)}")

    ### load name embeddings
    # 如果没有指定structure_model，默认使用name_model（向后兼容）
    structure_model = args.structure_model if args.structure_model is not None else args.name_model
    structure_language = args.structure_language if args.structure_language is not None else args.name_language
    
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
        structure_language=structure_language,
        structure_config_tag=getattr(args, 'structure_config_tag', None)
    )
    
    # 清理GPU缓存和内存，为模型初始化腾出空间
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        # 注意：不调用synchronize()，避免在显存不足时触发OOM

    ### model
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
        device=device,
        use_residual=args.use_residual,
        residual_lambda=args.residual_lambda,
        use_gated_fusion=args.use_gated_fusion
    )
    model = model.to(device)
    
    # 加载干扰项嵌入（如果使用extracted模式）
    distractor_emb = None
    if args.use_mochi and args.hard_negative_mode == "extracted":
        if args.distractor_tag is None and args.distractor_emb_file is None:
            print("[error] --hard_negative_mode=extracted 需要指定 --distractor_tag 或 --distractor_emb_file")
            import sys
            sys.exit(1)
        if args.load_distractor_emb:
            # 确定干扰项嵌入文件路径
            if args.distractor_emb_file:
                # 直接指定文件路径
                if os.path.isabs(args.distractor_emb_file):
                    distractor_emb_path = args.distractor_emb_file
                else:
                    distractor_emb_path = os.path.join(data_path, args.distractor_emb_file)
            else:
                # 从distractor_tag自动构造文件路径
                model_tag = _safe_model_tag(args.name_model)
                distractor_emb_file = f"ent_2_distractor_{args.distractor_tag}_emb_64_{model_tag}.txt"
                distractor_emb_path = os.path.join(data_path, distractor_emb_file)
            
            # 加载干扰项嵌入
            if os.path.exists(distractor_emb_path):
                print(f"[info] 加载干扰项嵌入: {distractor_emb_path}")
                distractor_emb_np = np.loadtxt(distractor_emb_path)
                distractor_emb = torch.tensor(distractor_emb_np, dtype=torch.float32).to(device)
                print(f"[info] ✓ 成功加载干扰项嵌入，形状: {distractor_emb.shape} ({distractor_emb_np.shape[0]} 个干扰项实体)")
            else:
                print(f"[error] 未找到干扰项嵌入文件: {distractor_emb_path}")
                print(f"[info] 请运行以下命令生成干扰项嵌入：")
                print(f"  python scripts/generate_distractor_embeddings.py --data {args.data} --distractor_tag {args.distractor_tag} --model {args.name_model} --dim 64")
                import sys
                sys.exit(1)
        else:
            print("[warning] --hard_negative_mode=extracted 但未启用 --load_distractor_emb，将使用batch内负样本")

    # 解析评估语言参数
    if args.eval_languages.lower() == "all":
        eval_languages = ["en", "zh", "ko"]
    else:
        eval_languages = [lang.strip() for lang in args.eval_languages.split(",")]
    
    # 设置评估时使用的名称模型（默认与训练时一致）
    eval_name_model = args.eval_name_model if args.eval_name_model is not None else args.name_model
    if eval_name_model is None:
        raise ValueError("必须指定 --name_model 或 --eval_name_model 参数。")
    
    # 如果只评估不训练
    if args.eval_only:
        if args.checkpoint is None:
            raise ValueError("使用 --eval_only 时必须指定 --checkpoint 参数")
        
        print(f"[评估模式] 加载checkpoint: {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        
        # 检测checkpoint中的模型结构
        state_dict = checkpoint['model_state_dict']
        checkpoint_use_residual = 'fc_fusion.weight' in state_dict or 'fc_fusion.bias' in state_dict
        checkpoint_use_gated_fusion = 'gate_network.0.weight' in state_dict
        
        # 如果检测到的结构与当前模型不匹配，需要重新创建模型
        if checkpoint_use_residual != args.use_residual or checkpoint_use_gated_fusion != args.use_gated_fusion:
            print(f"[评估模式] 检测到checkpoint结构与命令行参数不匹配:")
            print(f"  checkpoint: use_residual={checkpoint_use_residual}, use_gated_fusion={checkpoint_use_gated_fusion}")
            print(f"  命令行参数: use_residual={args.use_residual}, use_gated_fusion={args.use_gated_fusion}")
            print(f"[评估模式] 根据checkpoint结构重新创建模型...")
            
            # 更新参数并重新创建模型
            args.use_residual = checkpoint_use_residual
            args.use_gated_fusion = checkpoint_use_gated_fusion
            
            model = Simple_HHEA(
                time_span=1+27*13,  # 与原始模型创建时保持一致
                ent_name_emb=ent_name_emb,
                ent_time_emb=ent_time_emb,
                ent_dw_emb=ent_dw_emb,
                use_structure=use_structure,
                use_time=use_time,
                emb_size=64,
                structure_size=structure_size,
                time_size=8,
                device=device,
                use_residual=args.use_residual,
                residual_lambda=args.residual_lambda,
                use_gated_fusion=args.use_gated_fusion
            )
            model = model.to(device)
            print(f"[评估模式] 模型已重新创建，结构: use_residual={args.use_residual}, use_gated_fusion={args.use_gated_fusion}")
        
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"[评估模式] 模型已加载，开始评估...")
        print(f"[评估模式] 评估时使用的名称模型: {eval_name_model}")
        
        # 计算 KG1 实体数（用于 candidate_mode="full"）
        # 从嵌入文件获取 KG1 实体数
        num_ent_kg1 = None
        if args.candidate_mode == "full":
            # 从名称嵌入文件获取 KG1 实体数
            model_suffix = f"_{_safe_model_tag(eval_name_model)}"
            lang_suffix = f"_{args.name_language}" if args.name_language and args.name_language != "en" else ""
            name_file_1 = os.path.join(data_path, f"ent_1_emb_64{model_suffix}{lang_suffix}.txt")
            
            if os.path.exists(name_file_1):
                kg1_name_emb = np.loadtxt(name_file_1)
                num_ent_kg1 = kg1_name_emb.shape[0]
                print(f"[评估模式] 从嵌入文件获取 KG1 实体数: {num_ent_kg1}")
            else:
                # 如果文件不存在，尝试从模型嵌入推断
                # 模型的总嵌入数 = KG1 + KG2，我们需要知道 KG1 的数量
                # 可以通过对齐对推断：KG1 的最大 ID + 1
                if len(dev_alignments) > 0:
                    max_kg1_id = np.max(dev_alignments[:, 0])
                    num_ent_kg1 = max_kg1_id + 1
                    print(f"[评估模式] 从对齐对推断 KG1 实体数: {num_ent_kg1} (最大KG1 ID: {max_kg1_id})")
                else:
                    raise ValueError(f"无法确定 KG1 实体数。请确保嵌入文件存在: {name_file_1}")
        
        # 直接评估
        t_prec_set, acc, t_mrr = evaluate(
            model, dev_alignments, hit_k=[1, 5, 10],
            eval_languages=eval_languages,
            data_path=data_path,
            eval_name_model=eval_name_model,
            add_noise=args.add_noise,
            noise_ratio=args.noise_ratio,
            print_negative_sim_stats=True,
            candidate_mode=args.candidate_mode,
            num_ent_kg1=num_ent_kg1
        )
        
        print(f"\n{'='*60}")
        print(f"评估结果:")
        print(f"  hits@[1, 5, 10] = {acc}")
        print(f"  MRR = {t_mrr:.3f}")
        print(f"{'='*60}\n")
        
        # 保存评估结果
        result_dir = "result"
        if not os.path.exists(result_dir):
            os.makedirs(result_dir)
        with open(os.path.join(result_dir, f"{data}_eval_only_result.txt"), "a+", encoding="utf-8") as fw:
            fw.write(f"checkpoint: {args.checkpoint}\n")
            fw.write(f"eval_languages: {args.eval_languages}\n")
            fw.write(f"hits@[1, 5, 10] = {acc}, mrr = {t_mrr:.3f}\n\n")
        
        exit(0)
    
    # 正常训练模式
    alignment_pairs = get_train_set(train_alignments, node_size, node_size)
    
    # 创建checkpoint目录
    if args.save_checkpoint:
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        print(f"[训练] checkpoint将保存到: {args.checkpoint_dir}")
    
    # 为Soft-InfoNCE加载实体名称（如果需要）
    entity_names_for_soft = None
    if args.loss_type == "soft_infonce" and args.soft_similarity_type == "bm25":
        try:
            entity_names_for_soft = load_entity_names(data_path, language=args.name_language)
            print(f"[Soft-InfoNCE] 已加载实体名称用于BM25计算，共 {len(entity_names_for_soft)} 个实体")
        except Exception as e:
            print(f"[Soft-InfoNCE警告] 无法加载实体名称: {e}，将使用预训练相似度")
            args.soft_similarity_type = "pretrained"
    
    losses, t_prec, accs, t_mrrs, best_acc, best_mrr = train(
        model, alignment_pairs, dev_alignments, args.epochs, args.lr, args.wd, args.gamma, 
        hit_k=[1, 5, 10], loss_type=args.loss_type, tau=args.tau, 
        gradient_accumulation_steps=args.gradient_accumulation_steps,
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
        warmup_epochs=args.warmup_epochs,
        use_consistency=args.use_consistency,
        consistency_beta=args.consistency_beta,
        consistency_type=args.consistency_type,
        soft_similarity_type=args.soft_similarity_type,
        soft_weight_alpha=args.soft_weight_alpha,
        soft_weight_beta=args.soft_weight_beta,
        soft_weight_mode=args.soft_weight_mode,
        entity_names=entity_names_for_soft
    )

    ### save result
    result_dir = "result"
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)
    with open(os.path.join(result_dir, f"{data}_result_file_mlp.txt"), "a+", encoding="utf-8") as fw:
        loss_info = f"loss_type: {args.loss_type}"
        if args.loss_type == "infonce":
            loss_info += f", tau: {args.tau}"
            if args.use_mochi:
                loss_info += f", mochi: k={args.mochi_k}, alpha={args.mochi_alpha}"
        elif args.loss_type == "dcl":
            loss_info += f", tau: {args.tau}"
        elif args.loss_type == "soft_infonce":
            loss_info += f", tau: {args.tau}, soft_similarity_type: {args.soft_similarity_type}, soft_weight_alpha: {args.soft_weight_alpha}, soft_weight_beta: {args.soft_weight_beta}"
        else:
            loss_info += f", gamma: {args.gamma}"
        if use_structure:
            loss_info += f", structure_type: {args.structure_type}"
        if args.gradient_accumulation_steps > 1:
            loss_info += f", gradient_accumulation_steps: {args.gradient_accumulation_steps}"
        # 记录相似度退化问题解决方案
        if args.use_residual:
            loss_info += f", residual: lambda={args.residual_lambda}"
        if args.use_gated_fusion:
            loss_info += f", gated_fusion: enabled"
        if args.use_consistency:
            loss_info += f", consistency: beta={args.consistency_beta}, type={args.consistency_type}"
        fw.write(f"settings: {loss_info}, noise_ratio: {args.noise_ratio}, use_time: {use_time}, use_structure: {use_structure}\n\tbest results: hits@[1, 5, 10] = {best_acc}, mrr = {best_mrr:.3f}\n")