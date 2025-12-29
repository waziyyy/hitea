#!/usr/bin/env python3
"""
为干扰项生成独立的嵌入文件

用法:
    python scripts/generate_distractor_embeddings.py \
        --data icews_wiki \
        --distractor_tag distract_train \
        --model albert-base-v2 \
        --dim 64
"""

import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from process_name_embedding import init_embedding_encoder, model_to_tag, compute_kernel_bias, transform_and_normalize
import numpy as np
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(description="为干扰项生成独立的名称嵌入")
    parser.add_argument("--data", type=str, required=True, help="数据集名")
    parser.add_argument("--distractor_tag", type=str, required=True, 
                       help="干扰项标记（对应 ent_ids_2_{tag} 文件）")
    parser.add_argument("--model", type=str, default="albert-base-v2",
                       help="预训练模型名称（与 process_name_embedding.py 的 --model 一致）")
    parser.add_argument("--dim", type=int, default=64, help="降维后的维度")
    parser.add_argument("--device", type=str, default=None,
                       help="设备（cuda/cpu），默认自动选择")
    parser.add_argument("--whiten", action="store_true",
                       help="是否应用PCA+whitening（与 process_name_embedding.py 的 --whiten 一致）")
    args = parser.parse_args()
    
    data_dir = os.path.join("data", args.data)
    device = args.device or ("cuda" if __import__("torch").cuda.is_available() else "cpu")
    
    # 检查干扰项实体文件
    distractor_ent_file = f"ent_ids_2_{args.distractor_tag}"
    distractor_ent_path = os.path.join(data_dir, distractor_ent_file)
    
    if not os.path.exists(distractor_ent_path):
        print(f"[错误] 未找到干扰项实体文件: {distractor_ent_path}")
        print(f"请先运行 add_wiki_distractors.py 生成干扰项")
        return
    
    print(f"[信息] 数据集: {args.data}")
    print(f"[信息] 干扰项标记: {args.distractor_tag}")
    print(f"[信息] 模型: {args.model}")
    print(f"[信息] 设备: {device}")
    print(f"[信息] 输入文件: {distractor_ent_file}")
    
    # 生成模型标签
    model_tag = model_to_tag(args.model)
    
    # 生成原始嵌入（未降维）
    print(f"\n[步骤1] 生成原始嵌入（模型: {args.model}）...")
    raw_emb_file = init_embedding_encoder(
        data_dir=data_dir,
        file_name=distractor_ent_file,
        model_name=args.model,
        device=device,
        model_tag=model_tag
    )
    
    # 加载原始嵌入
    raw_emb_path = os.path.join(data_dir, raw_emb_file)
    print(f"[步骤2] 加载原始嵌入: {raw_emb_file}")
    
    # 读取原始嵌入（格式：ent_id \t emb1,emb2,emb3,...）
    raw_embs = []
    ent_ids = []
    with open(raw_emb_path, "r", encoding="utf-8") as f:
        for line in tqdm(f.readlines(), desc="加载嵌入"):
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                ent_id = int(parts[0])
                emb_str = parts[1]
                emb = np.array([float(x) for x in emb_str.split(",")])
                ent_ids.append(ent_id)
                raw_embs.append(emb)
    
    if not raw_embs:
        print(f"[错误] 未读取到任何嵌入，请检查文件: {raw_emb_path}")
        return
    
    raw_embs = np.array(raw_embs)
    print(f"[信息] 原始嵌入形状: {raw_embs.shape}")
    
    # 降维（PCA + whitening 或直接投影）
    if args.whiten:
        print(f"[步骤3] 应用PCA+whitening降维到 {args.dim} 维...")
        target_dim = min(args.dim, raw_embs.shape[1])
        kernel, bias = compute_kernel_bias(raw_embs, n_components=target_dim)
        final_embs = transform_and_normalize(raw_embs, kernel, bias)
        print(f"[信息] 降维后形状: {final_embs.shape}")
    else:
        # 不使用whitening，使用简单的线性投影（PCA）
        print(f"[步骤3] 应用PCA降维到 {args.dim} 维...")
        try:
            from sklearn.decomposition import PCA
            pca = PCA(n_components=min(args.dim, raw_embs.shape[1]))
            final_embs = pca.fit_transform(raw_embs)
            print(f"[信息] 降维后形状: {final_embs.shape}")
            print(f"[信息] 保留方差: {pca.explained_variance_ratio_.sum():.4f}")
        except ImportError:
            print("[警告] sklearn未安装，使用简单的平均池化降维（不推荐）")
            # 简单的降维：平均池化（不推荐，但可以作为fallback）
            if raw_embs.shape[1] > args.dim:
                pool_size = raw_embs.shape[1] // args.dim
                final_embs = raw_embs[:, :args.dim * pool_size].reshape(-1, args.dim, pool_size).mean(axis=2)
            else:
                final_embs = raw_embs
            print(f"[信息] 降维后形状: {final_embs.shape}")
    
    # 保存最终嵌入文件
    output_file = f"ent_2_distractor_{args.distractor_tag}_emb_{args.dim}_{model_tag}.txt"
    output_path = os.path.join(data_dir, output_file)
    
    print(f"[步骤4] 保存嵌入到: {output_file}")
    np.savetxt(output_path, final_embs, fmt="%.8f")
    
    print(f"\n✓ 完成！干扰项嵌入已保存到: {output_path}")
    print(f"  实体数: {len(ent_ids)}")
    print(f"  嵌入维度: {final_embs.shape[1]}")
    print(f"\n提示：训练时使用 --distractor_emb_file {output_file} 加载此嵌入")


if __name__ == "__main__":
    main()

