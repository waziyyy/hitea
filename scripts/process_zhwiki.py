#!/usr/bin/env python3
"""
中文维基百科处理脚本
从中文维基Dump中提取Infobox三元组，生成适用于HHEA的数据格式
"""

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from typing import Dict, List, Set, Tuple
import xml.etree.ElementTree as ET


def clean_chinese_name(name: str) -> str:
    """清洗中文实体名称"""
    # 去除括号内容（如：中国（中华人民共和国）-> 中国）
    name = re.sub(r'\([^\)]*\)', '', name)
    name = re.sub(r'（[^）]*）', '', name)

    # 去除前后空格
    name = name.strip()

    # 去除下划线，替换为空格
    name = name.replace('_', ' ')

    return name


def is_political_entity(categories: List[str]) -> bool:
    """判断是否为国际政治人物或组织"""
    political_keywords = [
        '政治', '总统', '总理', '首相', '国家元首', '外交',
        '国际组织', '联合国', '政府', '议会', '部长'
    ]

    for cat in categories:
        for keyword in political_keywords:
            if keyword in cat:
                return True
    return False


def parse_wikipedia_dump(dump_file: str, max_entities: int = 3000) -> Tuple[Dict, Dict, List]:
    """
    解析中文维基百科Dump文件

    注意：这是一个简化版本的实现框架
    实际使用时，建议使用WikiExtractor或DBpedia Extractor工具

    Args:
        dump_file: 维基Dump文件路径 (XML格式)
        max_entities: 最大实体数

    Returns:
        entities: {entity_name: entity_id}
        relations: {relation_name: relation_id}
        triples: [(head_id, rel_id, tail_id), ...]
    """
    print(f"正在解析中文维基百科Dump: {dump_file}")
    print("注意：这是简化实现，建议使用WikiExtractor或DBpedia Extractor")

    entities = {}
    relations = {}
    triples = []

    entity_id = 0
    relation_id = 0

    # TODO: 实际实现中应该使用专业的维基解析器
    # 以下是伪代码框架
    """
    推荐工具：
    1. WikiExtractor: https://github.com/attardi/wikiextractor
       python -m wikiextractor.WikiExtractor zhwiki-latest-pages-articles.xml.bz2 --json

    2. DBpedia Extractor: https://github.com/dbpedia/extraction-framework

    处理流程：
    1. 使用WikiExtractor提取纯文本和Infobox
    2. 解析Infobox获取属性-值对
    3. 将属性作为关系，值作为尾实体
    4. 过滤政治人物和国际组织
    """

    print(f"最终实体数: {len(entities)}")
    print(f"最终关系数: {len(relations)}")
    print(f"最终三元组数: {len(triples)}")

    return entities, relations, triples


def load_from_preprocessed_json(json_file: str, max_entities: int = 3000) -> Tuple[Dict, Dict, List]:
    """
    从预处理的JSON文件加载数据

    预期JSON格式：每行一个实体
    {
        "title": "实体名称",
        "categories": ["分类1", "分类2"],
        "infobox": {"属性1": "值1", "属性2": "值2"}
    }

    Args:
        json_file: 预处理的JSON文件路径
        max_entities: 最大实体数

    Returns:
        entities: {entity_name: entity_id}
        relations: {relation_name: relation_id}
        triples: [(head_id, rel_id, tail_id), ...]
    """
    print(f"正在加载预处理的JSON数据: {json_file}")

    entities = {}
    relations = {}
    triples = []

    entity_id = 0
    relation_id = 0

    with open(json_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f):
            if line_num >= max_entities:
                break

            try:
                data = json.loads(line)
                title = clean_chinese_name(data.get('title', ''))
                categories = data.get('categories', [])
                infobox = data.get('infobox', {})

                # 过滤非政治实体
                if not is_political_entity(categories):
                    continue

                # 添加头实体
                if title and title not in entities:
                    entities[title] = entity_id
                    entity_id += 1

                head_id = entities.get(title)
                if head_id is None:
                    continue

                # 处理Infobox属性
                for attr, value in infobox.items():
                    if not value:
                        continue

                    # 添加关系
                    if attr not in relations:
                        relations[attr] = relation_id
                        relation_id += 1

                    # 清洗尾实体名称
                    tail_name = clean_chinese_name(str(value))

                    # 添加尾实体
                    if tail_name and tail_name not in entities:
                        entities[tail_name] = entity_id
                        entity_id += 1

                    tail_id = entities.get(tail_name)
                    if tail_id is None:
                        continue

                    rel_id = relations[attr]

                    # 添加三元组
                    triples.append((head_id, rel_id, tail_id))

            except json.JSONDecodeError:
                continue

    print(f"最终实体数: {len(entities)}")
    print(f"最终关系数: {len(relations)}")
    print(f"最终三元组数: {len(triples)}")

    return entities, relations, triples


def save_data(entities: Dict, relations: Dict, triples: List, output_dir: str):
    """
    保存数据到文件

    Args:
        entities: {entity_name: entity_id}
        relations: {relation_name: relation_id}
        triples: [(head, rel, tail), ...]
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)

    # 保存ent_ids_2
    with open(os.path.join(output_dir, 'ent_ids_2'), 'w', encoding='utf-8') as f:
        sorted_entities = sorted(entities.items(), key=lambda x: x[1])
        for name, eid in sorted_entities:
            f.write(f"{eid}\t{name}\n")
    print(f"已保存: ent_ids_2 ({len(entities)}个实体)")

    # 保存rel_ids_2
    with open(os.path.join(output_dir, 'rel_ids_2'), 'w', encoding='utf-8') as f:
        sorted_relations = sorted(relations.items(), key=lambda x: x[1])
        for name, rid in sorted_relations:
            f.write(f"{rid}\t{name}\n")
    print(f"已保存: rel_ids_2 ({len(relations)}个关系)")

    # 保存triples_2
    with open(os.path.join(output_dir, 'triples_2'), 'w', encoding='utf-8') as f:
        for head, rel, tail in triples:
            f.write(f"{head}\t{rel}\t{tail}\n")
    print(f"已保存: triples_2 ({len(triples)}个三元组)")


def main():
    parser = argparse.ArgumentParser(description='处理中文维基百科数据')
    parser.add_argument('--input', type=str, required=True, help='输入文件路径 (XML Dump或预处理JSON)')
    parser.add_argument('--output', type=str, required=True, help='输出目录')
    parser.add_argument('--max_entities', type=int, default=3000, help='最大实体数')
    parser.add_argument('--input_format', type=str, default='json',
                        choices=['xml', 'json'], help='输入文件格式')

    args = parser.parse_args()

    # 加载数据
    if args.input_format == 'json':
        entities, relations, triples = load_from_preprocessed_json(args.input, args.max_entities)
    else:
        entities, relations, triples = parse_wikipedia_dump(args.input, args.max_entities)

    if len(entities) == 0:
        print("\n警告：未能提取到任何实体！")
        print("建议：")
        print("1. 使用WikiExtractor预处理维基Dump:")
        print("   python -m wikiextractor.WikiExtractor zhwiki-latest-pages-articles.xml.bz2 --json")
        print("2. 然后使用 --input_format json 参数运行本脚本")
        return

    # 保存数据
    save_data(entities, relations, triples, args.output)

    print("\n✓ 中文维基百科数据处理完成！")


if __name__ == '__main__':
    main()
