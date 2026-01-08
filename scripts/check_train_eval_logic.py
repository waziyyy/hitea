#!/usr/bin/env python3
"""
检查 train_semantic_gat.py 的训练和评估逻辑是否正确
"""
import os
import numpy as np

def check_data_logic(data_dir="data/icews_wiki"):
    """检查训练和评估数据逻辑"""
    sup_pairs_path = os.path.join(data_dir, "sup_pairs")
    ref_pairs_path = os.path.join(data_dir, "ref_pairs")
    
    # 加载数据
    def load_pairs(path):
        pairs = []
        if not os.path.exists(path):
            print(f"[错误] 文件不存在: {path}")
            return None
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    pairs.append((int(parts[0]), int(parts[1])))
        return np.array(pairs, dtype=np.int64)
    
    train_pairs_raw = load_pairs(sup_pairs_path)
    dev_pairs = load_pairs(ref_pairs_path)
    
    if train_pairs_raw is None or dev_pairs is None:
        print("[错误] 无法加载数据文件")
        return
    
    print("=" * 80)
    print("数据检查结果")
    print("=" * 80)
    print(f"\n1. 训练数据 (sup_pairs):")
    print(f"   数量: {len(train_pairs_raw)} 对")
    print(f"   KG1 ID 范围: [{train_pairs_raw[:, 0].min()}, {train_pairs_raw[:, 0].max()}]")
    print(f"   KG2 ID 范围: [{train_pairs_raw[:, 1].min()}, {train_pairs_raw[:, 1].max()}]")
    
    print(f"\n2. 评估数据 (ref_pairs):")
    print(f"   数量: {len(dev_pairs)} 对")
    print(f"   KG1 ID 范围: [{dev_pairs[:, 0].min()}, {dev_pairs[:, 0].max()}]")
    print(f"   KG2 ID 范围: [{dev_pairs[:, 1].min()}, {dev_pairs[:, 1].max()}]")
    
    # 检查是否有重叠
    train_set = set(tuple(p) for p in train_pairs_raw)
    dev_set = set(tuple(p) for p in dev_pairs)
    overlap = train_set & dev_set
    print(f"\n3. 数据重叠检查:")
    print(f"   训练集和测试集重叠: {len(overlap)} 对")
    if len(overlap) > 0:
        print(f"   [警告] 训练集和测试集有重叠，这可能导致评估结果不准确！")
        print(f"   重叠的对（前10个）: {list(overlap)[:10]}")
    
    # 模拟训练数据扩展逻辑
    print(f"\n4. 训练数据扩展逻辑（模拟）:")
    # 假设 node_size（需要从实际数据获取）
    # 通常 node_size = KG1实体数 + KG2实体数
    max_kg1_id = max(train_pairs_raw[:, 0].max(), dev_pairs[:, 0].max())
    max_kg2_id = max(train_pairs_raw[:, 1].max(), dev_pairs[:, 1].max())
    # 假设实体ID从0开始连续
    estimated_node_size = max_kg1_id + max_kg2_id + 2  # +2 因为从0开始
    print(f"   估计 node_size: {estimated_node_size}")
    
    num_sup = len(train_pairs_raw)
    negative_ratio = estimated_node_size // num_sup + 1
    print(f"   negative_ratio: {negative_ratio}")
    
    tiled = np.repeat(np.expand_dims(train_pairs_raw, axis=0), repeats=negative_ratio, axis=0)
    tiled = np.reshape(tiled, newshape=(-1, 2))
    np.random.seed(42)  # 固定随机种子以便复现
    np.random.shuffle(tiled)
    train_pairs = tiled[:estimated_node_size]
    
    print(f"   扩展前: {num_sup} 对")
    print(f"   扩展后: {len(train_pairs)} 对")
    print(f"   唯一对数量: {len(np.unique(train_pairs, axis=0))} 对")
    print(f"   重复率: {(1 - len(np.unique(train_pairs, axis=0)) / len(train_pairs)) * 100:.1f}%")
    
    # 检查评估逻辑
    print(f"\n5. 评估逻辑检查:")
    print(f"   restricted 模式:")
    print(f"     - 使用 dev_pairs 中的实体进行评估")
    print(f"     - L = z[dev_pairs[:, 0]]  # {len(dev_pairs)} 个 KG1 实体")
    print(f"     - R = z[dev_pairs[:, 1]]  # {len(dev_pairs)} 个 KG2 实体")
    print(f"     - 相似度矩阵: [{len(dev_pairs)}, {len(dev_pairs)}]")
    print(f"     - 候选集大小: {len(dev_pairs)} 个实体（受限）")
    
    print(f"\n   full 模式:")
    print(f"     - 使用所有 KG2 实体进行评估")
    print(f"     - L = z[dev_pairs[:, 0]]  # {len(dev_pairs)} 个 KG1 实体")
    print(f"     - R = z[num_ent_kg1:]  # 所有 KG2 实体（数量取决于实际数据）")
    print(f"     - 相似度矩阵: [{len(dev_pairs)}, KG2实体数]")
    print(f"     - 候选集大小: 所有 KG2 实体（完整）")
    
    print("\n" + "=" * 80)
    print("结论:")
    print("=" * 80)
    print(f"✓ 训练数据: {len(train_pairs_raw)} 对原始数据，扩展后 {len(train_pairs)} 对用于训练")
    print(f"✓ 评估数据: {len(dev_pairs)} 对用于评估")
    if len(overlap) == 0:
        print(f"✓ 训练集和测试集无重叠，评估结果可靠")
    else:
        print(f"✗ 训练集和测试集有 {len(overlap)} 对重叠，需要检查数据划分逻辑")
    print("=" * 80)

if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data/icews_wiki"
    check_data_logic(data_dir)




