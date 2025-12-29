#!/usr/bin/env python3
"""
实现加权InfoNCE损失的示例代码
可以在main_SimpleHHEA.py中使用
"""

import torch
import torch.nn.functional as F


def weighted_infonce_loss(l, r, tau=0.07, original_name_sims=None, alpha=0.5):
    """
    加权InfoNCE损失：对原始name相似度高的正样本对给予更高权重
    
    Args:
        l: 左实体特征 [batch_size, emb_dim]
        r: 右实体特征 [batch_size, emb_dim]
        tau: 温度参数
        original_name_sims: 原始name embedding相似度 [batch_size]，可选
        alpha: 权重系数，alpha越大，对原始相似度高的样本权重越大
    Returns:
        loss: 加权InfoNCE损失值
    """
    batch_size = l.size(0)
    
    # L2归一化
    l_norm = F.normalize(l, p=2, dim=1)
    r_norm = F.normalize(r, p=2, dim=1)
    
    # 计算权重：原始相似度越高，权重越大
    if original_name_sims is not None:
        # 将原始相似度映射到权重 [0.5, 1.5]
        # 原始相似度高的样本（如0.2）得到更高权重（如1.4）
        weights = 1.0 + alpha * original_name_sims
        # 归一化，使平均权重为1
        weights = weights / weights.mean()
        weights = weights.to(l.device)
    else:
        weights = torch.ones(batch_size, device=l.device)
    
    # 计算相似度矩阵
    sim_matrix = torch.mm(l_norm, r_norm.t()) / tau
    
    # 对角线是正样本对
    labels = torch.arange(batch_size, device=l.device)
    
    # l->r方向：使用加权交叉熵
    # 注意：PyTorch的cross_entropy的weight参数是按类别加权的，不是按样本
    # 所以我们需要手动实现加权损失
    log_probs_l2r = F.log_softmax(sim_matrix, dim=1)
    # 选择正样本的概率
    pos_log_probs_l2r = log_probs_l2r[range(batch_size), labels]
    # 加权平均（负号因为我们要最小化负对数似然）
    loss_l2r = -(weights * pos_log_probs_l2r).mean()
    
    # r->l方向
    log_probs_r2l = F.log_softmax(sim_matrix.t(), dim=1)
    pos_log_probs_r2l = log_probs_r2l[range(batch_size), labels]
    loss_r2l = -(weights * pos_log_probs_r2l).mean()
    
    # 双向平均
    return (loss_l2r + loss_r2l) / 2


def similarity_preservation_loss(trained_emb_l, trained_emb_r, 
                                 original_name_emb_l, original_name_emb_r, 
                                 lambda_reg=0.1):
    """
    相似度保护损失：惩罚训练后相似度相对于原始name相似度的退化
    
    Args:
        trained_emb_l: 训练后的左实体嵌入 [batch_size, emb_dim]
        trained_emb_r: 训练后的右实体嵌入 [batch_size, emb_dim]
        original_name_emb_l: 原始name嵌入左实体 [batch_size, emb_dim]
        original_name_emb_r: 原始name嵌入右实体 [batch_size, emb_dim]
        lambda_reg: 正则化系数
    Returns:
        reg_loss: 正则化损失
    """
    # 归一化
    trained_l_norm = F.normalize(trained_emb_l, p=2, dim=1)
    trained_r_norm = F.normalize(trained_emb_r, p=2, dim=1)
    orig_l_norm = F.normalize(original_name_emb_l, p=2, dim=1)
    orig_r_norm = F.normalize(original_name_emb_r, p=2, dim=1)
    
    # 计算相似度
    trained_sims = (trained_l_norm * trained_r_norm).sum(dim=1)
    orig_sims = (orig_l_norm * orig_r_norm).sum(dim=1)
    
    # 只对原始相似度为正的样本进行保护
    mask = orig_sims > 0
    
    if mask.sum() == 0:
        return torch.tensor(0.0, device=trained_emb_l.device)
    
    # 计算退化程度：如果训练后相似度低于原始相似度的某个阈值（如80%），则惩罚
    threshold = 0.8 * orig_sims[mask]
    degradation = F.relu(threshold - trained_sims[mask])
    
    # L2正则化
    reg_loss = lambda_reg * (degradation ** 2).mean()
    
    return reg_loss


def combined_loss(trained_emb_l, trained_emb_r, 
                  original_name_emb_l, original_name_emb_r,
                  tau=0.07, alpha=0.5, lambda_reg=0.1):
    """
    组合损失：加权InfoNCE + 相似度保护
    
    Args:
        trained_emb_l: 训练后的左实体嵌入
        trained_emb_r: 训练后的右实体嵌入
        original_name_emb_l: 原始name嵌入左实体
        original_name_emb_r: 原始name嵌入右实体
        tau: InfoNCE温度参数
        alpha: 加权系数
        lambda_reg: 正则化系数
    Returns:
        total_loss: 总损失
    """
    # 计算原始name相似度（用于加权）
    orig_l_norm = F.normalize(original_name_emb_l, p=2, dim=1)
    orig_r_norm = F.normalize(original_name_emb_r, p=2, dim=1)
    orig_sims = (orig_l_norm * orig_r_norm).sum(dim=1)
    
    # 加权InfoNCE损失
    infonce_loss = weighted_infonce_loss(
        trained_emb_l, trained_emb_r, 
        tau=tau, 
        original_name_sims=orig_sims,
        alpha=alpha
    )
    
    # 相似度保护损失
    preservation_loss = similarity_preservation_loss(
        trained_emb_l, trained_emb_r,
        original_name_emb_l, original_name_emb_r,
        lambda_reg=lambda_reg
    )
    
    # 总损失
    total_loss = infonce_loss + preservation_loss
    
    return total_loss, infonce_loss, preservation_loss


# 使用示例
if __name__ == "__main__":
    batch_size = 32
    emb_dim = 64
    
    # 模拟数据
    trained_l = torch.randn(batch_size, emb_dim)
    trained_r = torch.randn(batch_size, emb_dim)
    orig_name_l = torch.randn(batch_size, emb_dim)
    orig_name_r = torch.randn(batch_size, emb_dim)
    
    # 计算损失
    total_loss, infonce_loss, preservation_loss = combined_loss(
        trained_l, trained_r,
        orig_name_l, orig_name_r,
        tau=0.07,
        alpha=0.5,
        lambda_reg=0.1
    )
    
    print(f"InfoNCE Loss: {infonce_loss.item():.4f}")
    print(f"Preservation Loss: {preservation_loss.item():.4f}")
    print(f"Total Loss: {total_loss.item():.4f}")

