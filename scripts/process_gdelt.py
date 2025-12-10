#!/usr/bin/env python3
"""
GDELT Event Database处理脚本
从GDELT CSV文件中提取Actor实体和事件三元组，生成适用于HHEA的数据格式
"""

import argparse
import csv
import os
from collections import Counter, defaultdict
from typing import Dict, List, Set, Tuple


def load_gdelt_events(input_file: str, min_frequency: int = 50) -> Tuple[Dict, Dict, List, Dict]:
    """
    加载GDELT事件数据

    Args:
        input_file: GDELT CSV文件路径
        min_frequency: 最小实体出现频次

    Returns:
        entities: {entity_name: entity_id}
        relations: {relation_code: relation_id}
        triples: [(head_id, rel_id, tail_id, start_time, end_time), ...]
        time_dict: {time_str: time_id}
    """
    print(f"正在加载GDELT事件数据: {input_file}")

    # 统计实体频次
    actor_counter = Counter()
    event_list = []

    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t')
        for row in reader:
            if len(row) < 57:  # GDELT有57列
                continue

            # 提取Actor1和Actor2
            actor1_name = row[6]  # Actor1Name
            actor2_name = row[16]  # Actor2Name
            event_code = row[26]  # EventCode
            sqldate = row[1]  # SQLDATE

            if not actor1_name or not actor2_name or not event_code:
                continue

            # 筛选政治/外交事件(EventCode 01-10)
            if not (event_code.startswith('01') or event_code.startswith('02') or
                    event_code.startswith('03') or event_code.startswith('04') or
                    event_code.startswith('05') or event_code.startswith('06') or
                    event_code.startswith('07') or event_code.startswith('08') or
                    event_code.startswith('09') or event_code.startswith('10')):
                continue

            actor_counter[actor1_name] += 1
            actor_counter[actor2_name] += 1
            event_list.append((actor1_name, event_code, actor2_name, sqldate))

    print(f"原始事件数: {len(event_list)}")
    print(f"原始实体数: {len(actor_counter)}")

    # 过滤低频实体
    valid_actors = {actor for actor, count in actor_counter.items() if count >= min_frequency}
    print(f"高频实体数 (>={}次): {}".format(min_frequency, len(valid_actors)))

    # 构建实体和关系映射
    entities = {}
    relations = {}
    time_dict = {}
    triples = []

    entity_id = 0
    relation_id = 0
    time_id = 0

    for actor1, event_code, actor2, sqldate in event_list:
        if actor1 not in valid_actors or actor2 not in valid_actors:
            continue

        # 分配实体ID
        if actor1 not in entities:
            entities[actor1] = entity_id
            entity_id += 1
        if actor2 not in entities:
            entities[actor2] = entity_id
            entity_id += 1

        # 分配关系ID
        if event_code not in relations:
            relations[event_code] = relation_id
            relation_id += 1

        # 分配时间ID
        if sqldate not in time_dict:
            time_dict[sqldate] = time_id
            time_id += 1

        # 构建三元组 (head, rel, tail, time_start, time_end)
        head_id = entities[actor1]
        rel_id = relations[event_code]
        tail_id = entities[actor2]
        t_id = time_dict[sqldate]

        triples.append((head_id, rel_id, tail_id, t_id, t_id))  # start_time = end_time

    print(f"最终实体数: {len(entities)}")
    print(f"最终关系数: {len(relations)}")
    print(f"最终三元组数: {len(triples)}")

    return entities, relations, triples, time_dict


def save_data(entities: Dict, relations: Dict, triples: List, time_dict: Dict, output_dir: str):
    """
    保存数据到文件

    Args:
        entities: {entity_name: entity_id}
        relations: {relation_code: relation_id}
        triples: [(head, rel, tail, time_start, time_end), ...]
        time_dict: {time_str: time_id}
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)

    # 保存ent_ids_1
    with open(os.path.join(output_dir, 'ent_ids_1'), 'w', encoding='utf-8') as f:
        sorted_entities = sorted(entities.items(), key=lambda x: x[1])
        for name, eid in sorted_entities:
            f.write(f"{eid}\t{name}\n")
    print(f"已保存: ent_ids_1 ({len(entities)}个实体)")

    # 保存rel_ids_1
    with open(os.path.join(output_dir, 'rel_ids_1'), 'w', encoding='utf-8') as f:
        sorted_relations = sorted(relations.items(), key=lambda x: x[1])
        for code, rid in sorted_relations:
            f.write(f"{rid}\t{code}\n")
    print(f"已保存: rel_ids_1 ({len(relations)}个关系)")

    # 保存triples_1
    with open(os.path.join(output_dir, 'triples_1'), 'w', encoding='utf-8') as f:
        for head, rel, tail, t_start, t_end in triples:
            f.write(f"{head}\t{rel}\t{tail}\t{t_start}\t{t_end}\n")
    print(f"已保存: triples_1 ({len(triples)}个三元组)")

    # 保存time_id
    with open(os.path.join(output_dir, 'time_id'), 'w', encoding='utf-8') as f:
        sorted_times = sorted(time_dict.items(), key=lambda x: x[1])
        for time_str, tid in sorted_times:
            f.write(f"{tid}\t{time_str}\n")
    print(f"已保存: time_id ({len(time_dict)}个时间戳)")


def main():
    parser = argparse.ArgumentParser(description='处理GDELT事件数据')
    parser.add_argument('--input', type=str, required=True, help='GDELT CSV文件路径')
    parser.add_argument('--output', type=str, required=True, help='输出目录')
    parser.add_argument('--min_freq', type=int, default=50, help='最小实体出现频次')

    args = parser.parse_args()

    # 加载数据
    entities, relations, triples, time_dict = load_gdelt_events(args.input, args.min_freq)

    # 保存数据
    save_data(entities, relations, triples, time_dict, args.output)

    print("\n✓ GDELT数据处理完成！")


if __name__ == '__main__':
    main()
