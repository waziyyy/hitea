#!/usr/bin/env python3
"""
跨语言对齐对生成脚本
使用Wikidata SPARQL查询生成英-中实体对齐对
"""

import argparse
import os
import random
from collections import defaultdict
from typing import Dict, List, Tuple

try:
    from SPARQLWrapper import SPARQLWrapper, JSON
    SPARQL_AVAILABLE = True
except ImportError:
    SPARQL_AVAILABLE = False
    print("警告：未安装SPARQLWrapper，无法执行Wikidata查询")
    print("安装命令：pip install SPARQLWrapper")


def load_entities(ent_file: str) -> Dict[int, str]:
    """
    加载实体文件

    Args:
        ent_file: 实体文件路径 (格式: ID<tab>名称)

    Returns:
        {entity_id: entity_name}
    """
    entities = {}
    with open(ent_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                eid = int(parts[0])
                name = '\t'.join(parts[1:])
                entities[eid] = name
    return entities


def query_wikidata_alignments(en_entities: Dict[int, str],
                                zh_entities: Dict[int, str],
                                max_queries: int = 100) -> List[Tuple[int, int]]:
    """
    通过Wikidata SPARQL查询英-中对齐对

    Args:
        en_entities: {id: name} 英文实体
        zh_entities: {id: name} 中文实体
        max_queries: 最大查询次数

    Returns:
        [(en_id, zh_id), ...] 对齐对
    """
    if not SPARQL_AVAILABLE:
        print("错误：需要安装SPARQLWrapper才能查询Wikidata")
        return []

    print(f"正在通过Wikidata查询英-中对齐对...")

    sparql = SPARQLWrapper("https://query.wikidata.org/sparql")
    sparql.setReturnFormat(JSON)

    # 构建名称到ID的反向映射
    en_name_to_id = {name: eid for eid, name in en_entities.items()}
    zh_name_to_id = {name: eid for eid, name in zh_entities.items()}

    alignments = []

    # 采样英文实体进行查询（避免查询过多）
    sampled_en = list(en_entities.items())[:max_queries]

    for en_id, en_name in sampled_en:
        # 构建SPARQL查询
        query = f"""
        SELECT ?item ?labelEN ?labelZH WHERE {{
          ?item rdfs:label ?labelEN FILTER(LANG(?labelEN) = "en") .
          ?item rdfs:label ?labelZH FILTER(LANG(?labelZH) = "zh") .
          FILTER(CONTAINS(LCASE(?labelEN), LCASE("{en_name}")))
        }}
        LIMIT 5
        """

        try:
            sparql.setQuery(query)
            results = sparql.query().convert()

            for result in results["results"]["bindings"]:
                label_en = result["labelEN"]["value"]
                label_zh = result["labelZH"]["value"]

                # 查找匹配的实体
                if label_zh in zh_name_to_id:
                    zh_id = zh_name_to_id[label_zh]
                    alignments.append((en_id, zh_id))
                    print(f"找到对齐: {en_name} <-> {label_zh}")

        except Exception as e:
            print(f"查询失败: {en_name}, 错误: {e}")
            continue

    print(f"通过Wikidata找到 {len(alignments)} 对对齐")
    return alignments


def generate_alignments_by_name_similarity(en_entities: Dict[int, str],
                                           zh_entities: Dict[int, str],
                                           target_count: int = 500) -> List[Tuple[int, int]]:
    """
    通过名称相似度生成对齐对（备用方法）

    这是一个简化的实现，实际使用时应该结合：
    1. Wikidata SPARQL查询
    2. interwiki链接
    3. 拼音转换和编辑距离
    4. 人工验证

    Args:
        en_entities: {id: name} 英文实体
        zh_entities: {id: name} 中文实体
        target_count: 目标对齐对数量

    Returns:
        [(en_id, zh_id), ...] 对齐对
    """
    print(f"使用名称相似度方法生成对齐对（模拟）...")

    alignments = []

    # TODO: 实际实现应该包含：
    # 1. 从Wikipedia interwiki链接获取对齐
    # 2. 使用Wikidata API查询
    # 3. 拼音转换和编辑距离匹配
    # 4. 实体类型验证

    # 这里使用随机采样作为示例（实际不应该这样做！）
    en_ids = list(en_entities.keys())
    zh_ids = list(zh_entities.keys())

    num_pairs = min(target_count, len(en_ids), len(zh_ids))

    for i in range(num_pairs):
        en_id = en_ids[i]
        zh_id = zh_ids[i]  # 实际应该基于语义相似度选择
        alignments.append((en_id, zh_id))

    print(f"生成 {len(alignments)} 对对齐（注意：这是模拟数据！）")
    print("警告：请使用真实的Wikidata查询或Wikipedia interwiki链接！")

    return alignments


def split_train_test(alignments: List[Tuple[int, int]],
                      train_ratio: float = 0.3) -> Tuple[List, List]:
    """
    划分训练集和测试集

    Args:
        alignments: [(id1, id2), ...]
        train_ratio: 训练集比例

    Returns:
        train_alignments, test_alignments
    """
    random.shuffle(alignments)

    split_idx = int(len(alignments) * train_ratio)
    train = alignments[:split_idx]
    test = alignments[split_idx:]

    return train, test


def save_alignments(train: List[Tuple], test: List[Tuple], output_dir: str):
    """
    保存对齐对到文件

    Args:
        train: [(id1, id2), ...] 训练集
        test: [(id1, id2), ...] 测试集
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)

    # 保存训练集
    with open(os.path.join(output_dir, 'sup_pairs'), 'w', encoding='utf-8') as f:
        for id1, id2 in train:
            f.write(f"{id1}\t{id2}\n")
    print(f"已保存: sup_pairs ({len(train)}对)")

    # 保存测试集
    with open(os.path.join(output_dir, 'ref_pairs'), 'w', encoding='utf-8') as f:
        for id1, id2 in test:
            f.write(f"{id1}\t{id2}\n")
    print(f"已保存: ref_pairs ({len(test)}对)")

    # 保存所有对齐实体
    all_ent_ids = set()
    for id1, id2 in train + test:
        all_ent_ids.add(id1)
        all_ent_ids.add(id2)

    with open(os.path.join(output_dir, 'ref_ent_ids'), 'w', encoding='utf-8') as f:
        for eid in sorted(all_ent_ids):
            f.write(f"{eid}\n")
    print(f"已保存: ref_ent_ids ({len(all_ent_ids)}个实体)")


def main():
    parser = argparse.ArgumentParser(description='生成跨语言对齐对')
    parser.add_argument('--data', type=str, required=True, help='数据目录 (包含ent_ids_1和ent_ids_2)')
    parser.add_argument('--lang_pair', type=str, default='en-zh', help='语言对 (en-zh, zh-ko, en-ko)')
    parser.add_argument('--target_count', type=int, default=500, help='目标对齐对数量')
    parser.add_argument('--train_ratio', type=float, default=0.3, help='训练集比例')
    parser.add_argument('--use_wikidata', action='store_true', help='使用Wikidata查询（需要网络）')

    args = parser.parse_args()

    # 加载实体
    ent1_file = os.path.join(args.data, 'ent_ids_1')
    ent2_file = os.path.join(args.data, 'ent_ids_2')

    if not os.path.exists(ent1_file) or not os.path.exists(ent2_file):
        print(f"错误：找不到实体文件！")
        print(f"请确保 {ent1_file} 和 {ent2_file} 存在")
        return

    en_entities = load_entities(ent1_file)
    zh_entities = load_entities(ent2_file)

    print(f"英文实体数: {len(en_entities)}")
    print(f"中文实体数: {len(zh_entities)}")

    # 生成对齐对
    if args.use_wikidata and SPARQL_AVAILABLE:
        alignments = query_wikidata_alignments(en_entities, zh_entities, max_queries=100)
    else:
        alignments = generate_alignments_by_name_similarity(en_entities, zh_entities, args.target_count)

    if len(alignments) == 0:
        print("\n错误：未能生成任何对齐对！")
        print("建议：")
        print("1. 使用 --use_wikidata 参数启用Wikidata查询")
        print("2. 或手动准备对齐对文件")
        return

    # 划分训练集和测试集
    train, test = split_train_test(alignments, args.train_ratio)

    print(f"\n训练集: {len(train)}对")
    print(f"测试集: {len(test)}对")

    # 保存
    save_alignments(train, test, args.data)

    print("\n✓ 对齐对生成完成！")
    print("\n重要提示：")
    print("- 如果使用了模拟数据，请务必替换为真实的Wikidata对齐或Wikipedia interwiki链接")
    print("- 建议对高价值实体进行人工验证")


if __name__ == '__main__':
    main()
