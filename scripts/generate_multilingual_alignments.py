#!/usr/bin/env python3
"""
基于Wikidata QID生成跨语言对齐对
"""

import argparse
import os
import random
from typing import Dict, List, Tuple


def load_entities_with_qid(ent_file: str, qid_file: str) -> Dict[int, Tuple[str, str]]:
    """
    加载实体及其QID

    Returns:
        {entity_id: (name, qid)}
    """
    entities = {}

    # 加载实体名称
    with open(ent_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                eid = int(parts[0])
                name = '\t'.join(parts[1:])
                entities[eid] = (name, "")

    # 加载QID
    if os.path.exists(qid_file):
        with open(qid_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    eid = int(parts[0])
                    qid = parts[1]
                    if eid in entities:
                        name = entities[eid][0]
                        entities[eid] = (name, qid)

    return entities


def generate_alignments_by_qid(
    entities_1: Dict[int, Tuple[str, str]],
    entities_2: Dict[int, Tuple[str, str]]
) -> List[Tuple[int, int]]:
    """
    基于QID生成对齐对

    Args:
        entities_1: {id: (name, qid)} KG1实体
        entities_2: {id: (name, qid)} KG2实体

    Returns:
        [(id1, id2), ...] 对齐对
    """
    # 构建QID到实体ID的映射
    qid_to_id1 = {qid: eid for eid, (name, qid) in entities_1.items() if qid}
    qid_to_id2 = {qid: eid for eid, (name, qid) in entities_2.items() if qid}

    # 找到共同的QID
    common_qids = set(qid_to_id1.keys()) & set(qid_to_id2.keys())

    alignments = []
    for qid in common_qids:
        id1 = qid_to_id1[qid]
        id2 = qid_to_id2[qid]
        alignments.append((id1, id2))

    return alignments


def split_train_test(alignments: List[Tuple[int, int]], train_ratio: float = 0.3):
    """划分训练集和测试集"""
    random.shuffle(alignments)
    split_idx = int(len(alignments) * train_ratio)
    return alignments[:split_idx], alignments[split_idx:]


def save_alignments(train: List[Tuple], test: List[Tuple], output_dir: str, suffix: str = ""):
    """保存对齐对"""
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, f'sup_pairs{suffix}'), 'w', encoding='utf-8') as f:
        for id1, id2 in train:
            f.write(f"{id1}\t{id2}\n")

    with open(os.path.join(output_dir, f'ref_pairs{suffix}'), 'w', encoding='utf-8') as f:
        for id1, id2 in test:
            f.write(f"{id1}\t{id2}\n")

    all_ent_ids = set()
    for id1, id2 in train + test:
        all_ent_ids.add(id1)
        all_ent_ids.add(id2)

    with open(os.path.join(output_dir, f'ref_ent_ids{suffix}'), 'w', encoding='utf-8') as f:
        for eid in sorted(all_ent_ids):
            f.write(f"{eid}\n")

    print(f"已保存对齐对{suffix}:")
    print(f"  训练集: {len(train)}对")
    print(f"  测试集: {len(test)}对")


def main():
    parser = argparse.ArgumentParser(description='生成跨语言对齐对')
    parser.add_argument('--data', type=str, required=True, help='数据目录')
    parser.add_argument('--train_ratio', type=float, default=0.3,
                        help='训练集比例 (默认: 0.3)')
    parser.add_argument('--suffix', type=str, default='',
                        help='输出文件后缀（如 _zh 用于中文对齐）')

    args = parser.parse_args()

    # 加载实体和QID
    entities_1 = load_entities_with_qid(
        os.path.join(args.data, "ent_ids_1"),
        os.path.join(args.data, "ent_ids_1_qids")  # 如果KG1也有QID
    )
    entities_2 = load_entities_with_qid(
        os.path.join(args.data, "ent_ids_2"),
        os.path.join(args.data, "ent_ids_2_qids")
    )

    print(f"KG1实体数: {len(entities_1)}, 有QID: {sum(1 for _, qid in entities_1.values() if qid)}")
    print(f"KG2实体数: {len(entities_2)}, 有QID: {sum(1 for _, qid in entities_2.values() if qid)}")

    # 生成对齐对
    alignments = generate_alignments_by_qid(entities_1, entities_2)
    print(f"\n找到 {len(alignments)} 对对齐")

    if len(alignments) == 0:
        print("\n警告：未找到任何对齐对！")
        print("请确保:")
        print("1. 已运行 enrich_multilingual_names.py 生成 QID 文件")
        print("2. ent_ids_1_qids 和 ent_ids_2_qids 文件存在且包含有效的 QID")
        return

    # 划分训练集和测试集
    train, test = split_train_test(alignments, args.train_ratio)

    # 保存
    save_alignments(train, test, args.data, args.suffix)

    print("\n✓ 对齐对生成完成！")
    print("\n下一步：")
    print("1. 运行: python feature_perprocessing/preproccess.py --l icews_wiki")
    print("2. 运行: python main_SimpleHHEA.py --data icews_wiki")


if __name__ == '__main__':
    main()
