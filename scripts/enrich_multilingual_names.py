#!/usr/bin/env python3
"""
通过Wikidata QID为实体添加多语言名称
复用现有ICEWS数据，无需重新下载GDELT
"""

import argparse
import os
import time
from typing import Dict, List, Tuple

try:
    from SPARQLWrapper import SPARQLWrapper, JSON
    SPARQL_AVAILABLE = True
except ImportError:
    SPARQL_AVAILABLE = False
    print("警告：未安装SPARQLWrapper，无法执行Wikidata查询")
    print("安装命令：pip install SPARQLWrapper")


def load_entities(ent_file: str) -> Dict[int, str]:
    """加载实体文件"""
    entities = {}
    with open(ent_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                eid = int(parts[0])
                name = '\t'.join(parts[1:])
                entities[eid] = name
    return entities


def extract_wikipedia_title(entity_name: str) -> str:
    """
    从实体名称提取Wikipedia标题

    例如：
    - "https://en.wikipedia.org/wiki/Donald_Trump" -> "Donald_Trump"
    - "United_States" -> "United_States"
    """
    if "wikipedia.org/wiki/" in entity_name:
        return entity_name.split("/wiki/")[-1]
    return entity_name


def query_wikidata_qid(wikipedia_title: str) -> str:
    """
    通过Wikipedia标题查询Wikidata QID

    Args:
        wikipedia_title: Wikipedia页面标题

    Returns:
        Wikidata QID (如 "Q22686") 或 None
    """
    sparql = SPARQLWrapper("https://query.wikidata.org/sparql")
    sparql.setReturnFormat(JSON)

    query = f"""
    SELECT ?item WHERE {{
      ?article schema:about ?item ;
               schema:isPartOf <https://en.wikipedia.org/> ;
               schema:name "{wikipedia_title}"@en .
    }}
    LIMIT 1
    """

    try:
        sparql.setQuery(query)
        results = sparql.query().convert()

        if results["results"]["bindings"]:
            qid_uri = results["results"]["bindings"][0]["item"]["value"]
            qid = qid_uri.split("/")[-1]
            return qid
        return None
    except Exception as e:
        print(f"  查询QID失败: {wikipedia_title}, 错误: {e}")
        return None


def query_multilingual_labels(qid: str, languages: List[str] = ["zh", "ko"]) -> Dict[str, str]:
    """
    通过QID查询多语言标签

    Args:
        qid: Wikidata QID (如 "Q22686")
        languages: 目标语言列表

    Returns:
        {lang: label} 字典，如 {"zh": "唐纳德·特朗普", "ko": "도널드 트럼프"}
    """
    sparql = SPARQLWrapper("https://query.wikidata.org/sparql")
    sparql.setReturnFormat(JSON)

    lang_filters = " || ".join([f'LANG(?label) = "{lang}"' for lang in languages])

    query = f"""
    SELECT ?label WHERE {{
      wd:{qid} rdfs:label ?label .
      FILTER({lang_filters})
    }}
    """

    try:
        sparql.setQuery(query)
        results = sparql.query().convert()

        labels = {}
        for result in results["results"]["bindings"]:
            label_value = result["label"]["value"]
            label_lang = result["label"]["xml:lang"]
            labels[label_lang] = label_value

        return labels
    except Exception as e:
        print(f"  查询标签失败: {qid}, 错误: {e}")
        return {}


def enrich_entities_with_multilingual_names(
    entities: Dict[int, str],
    target_languages: List[str] = ["zh", "ko"],
    max_queries: int = None,
    delay: float = 0.5
) -> Dict[int, Dict[str, str]]:
    """
    为实体添加多语言名称

    Args:
        entities: {entity_id: entity_name}
        target_languages: 目标语言列表
        max_queries: 最大查询数量（用于测试）
        delay: 查询间隔（秒），避免Wikidata限流

    Returns:
        {entity_id: {lang: name}} 字典
    """
    enriched = {}
    total = min(len(entities), max_queries) if max_queries else len(entities)

    print(f"开始查询 {total} 个实体的多语言名称...")

    for idx, (eid, name) in enumerate(entities.items()):
        if max_queries and idx >= max_queries:
            break

        if (idx + 1) % 10 == 0:
            print(f"进度: {idx + 1}/{total}")

        # 提取Wikipedia标题
        wiki_title = extract_wikipedia_title(name)

        # 查询QID
        qid = query_wikidata_qid(wiki_title)
        if not qid:
            print(f"  跳过: {name} (未找到QID)")
            enriched[eid] = {"en": name}
            time.sleep(delay)
            continue

        # 查询多语言标签
        labels = query_multilingual_labels(qid, target_languages)
        labels["en"] = name  # 保留英文原名
        labels["qid"] = qid  # 保存QID以供后续使用

        enriched[eid] = labels

        if labels:
            langs = ", ".join([f"{k}: {v[:20]}..." if len(v) > 20 else f"{k}: {v}"
                               for k, v in labels.items() if k != "qid"])
            print(f"  ✓ {name[:30]}... -> {langs}")

        # 避免Wikidata限流
        time.sleep(delay)

    return enriched


def save_multilingual_entities(
    enriched: Dict[int, Dict[str, str]],
    output_dir: str,
    kg_num: int = 1
):
    """
    保存多语言实体文件

    生成文件：
    - ent_ids_{kg_num}_en: 英文名称
    - ent_ids_{kg_num}_zh: 中文名称
    - ent_ids_{kg_num}_ko: 韩文名称
    - ent_ids_{kg_num}_qids: Wikidata QID
    """
    os.makedirs(output_dir, exist_ok=True)

    languages = ["en", "zh", "ko"]
    files = {lang: open(os.path.join(output_dir, f"ent_ids_{kg_num}_{lang}"), 'w', encoding='utf-8')
             for lang in languages}
    qid_file = open(os.path.join(output_dir, f"ent_ids_{kg_num}_qids"), 'w', encoding='utf-8')

    for eid in sorted(enriched.keys()):
        labels = enriched[eid]
        qid = labels.get("qid", "")

        for lang in languages:
            name = labels.get(lang, labels.get("en", ""))  # 缺失语言时使用英文
            files[lang].write(f"{eid}\t{name}\n")

        qid_file.write(f"{eid}\t{qid}\n")

    for f in files.values():
        f.close()
    qid_file.close()

    print(f"\n已保存多语言实体文件到: {output_dir}")
    for lang in languages:
        print(f"  - ent_ids_{kg_num}_{lang}")
    print(f"  - ent_ids_{kg_num}_qids")


def main():
    parser = argparse.ArgumentParser(description='为实体添加多语言名称')
    parser.add_argument('--data', type=str, required=True,
                        help='数据目录 (如 data/icews_wiki)')
    parser.add_argument('--kg', type=int, default=2,
                        help='KG编号 (1或2，通常Wikipedia在KG2)')
    parser.add_argument('--languages', type=str, default='zh,ko',
                        help='目标语言，逗号分隔 (如 zh,ko,ja)')
    parser.add_argument('--max_queries', type=int, default=None,
                        help='最大查询数量（用于测试）')
    parser.add_argument('--delay', type=float, default=0.5,
                        help='查询间隔（秒），避免限流')

    args = parser.parse_args()

    if not SPARQL_AVAILABLE:
        print("\n错误：需要安装SPARQLWrapper")
        print("运行命令：pip install SPARQLWrapper")
        return

    # 加载实体
    ent_file = os.path.join(args.data, f"ent_ids_{args.kg}")
    if not os.path.exists(ent_file):
        print(f"错误：找不到文件 {ent_file}")
        return

    entities = load_entities(ent_file)
    print(f"加载 {len(entities)} 个实体")

    # 查询多语言名称
    target_languages = args.languages.split(',')
    enriched = enrich_entities_with_multilingual_names(
        entities,
        target_languages=target_languages,
        max_queries=args.max_queries,
        delay=args.delay
    )

    # 保存结果
    save_multilingual_entities(enriched, args.data, args.kg)

    print("\n✓ 多语言扩展完成！")
    print("\n下一步：")
    print("1. 检查生成的文件质量")
    print("2. 运行: python process_name_embedding.py --data icews_wiki --model xlm-roberta-base")


if __name__ == '__main__':
    main()
