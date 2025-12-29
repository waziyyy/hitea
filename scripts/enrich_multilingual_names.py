#!/usr/bin/env python3
"""
通过Wikidata QID为实体添加多语言名称
复用现有ICEWS数据，无需重新下载GDELT
"""

import argparse
import os
import time
from typing import Dict, List, Tuple
import requests
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json

try:
    from SPARQLWrapper import SPARQLWrapper, JSON
    SPARQL_AVAILABLE = True
except ImportError:
    SPARQL_AVAILABLE = False
    print("警告：未安装SPARQLWrapper，无法执行部分回退查询")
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
        entity_name = entity_name.split("/wiki/")[-1]
    return entity_name


def resolve_redirect_title(entity_name: str) -> str:
    """
    若输入是URL，则尝试跟随HTTP重定向获取最终路径中的标题
    """
    if not entity_name.startswith("http"):
        return ""
    try:
        resp = requests.get(entity_name, allow_redirects=True, timeout=5)
        resp.raise_for_status()
        final_url = resp.url
        path = urlparse(final_url).path  # /wiki/XXX
        if "/wiki/" in path:
            return path.split("/wiki/")[-1]
        return path.strip("/")
    except Exception:
        return ""


def candidate_titles(entity_name: str) -> List[str]:
    """
    生成一组候选Wikipedia标题，提升命中率
    - 原始标题
    - 将下划线替换为空格的标题
    - 若是URL则尝试跟随重定向取最终标题
    """
    title = extract_wikipedia_title(entity_name)
    titles = [title]

    redirect_title = resolve_redirect_title(entity_name)
    if redirect_title:
        titles.append(redirect_title)

    spaced_titles = []
    for t in titles:
        spaced = t.replace("_", " ")
        if spaced != t:
            spaced_titles.append(spaced)
    titles.extend(spaced_titles)

    # 去重保持顺序
    seen = set()
    uniq = []
    for t in titles:
        if t not in seen:
            uniq.append(t)
            seen.add(t)
    return uniq


def query_wikidata_qid_fast(title: str) -> str:
    """
    使用 Wikidata wbsearchentities API 搜索QID（比SPARQL更快）
    """
    url = "https://www.wikidata.org/w/api.php"
    params = {
        "action": "wbsearchentities",
        "format": "json",
        "language": "en",
        "search": title,
        "limit": 1
    }
    try:
        resp = requests.get(url, params=params, timeout=5)
        resp.raise_for_status()
        js = resp.json()
        if js.get("search"):
            return js["search"][0]["id"]
    except Exception:
        return None
    return None


def query_wikidata_qid(wikipedia_titles: List[str]) -> str:
    """
    通过Wikipedia标题查询Wikidata QID（先用 API，再回落 SPARQL）
    """
    # 优先用快速 API
    for wikipedia_title in wikipedia_titles:
        qid = query_wikidata_qid_fast(wikipedia_title)
        if qid:
            return qid

    # 回落精确 SPARQL
    if not SPARQL_AVAILABLE:
        return None
    sparql = SPARQLWrapper("https://query.wikidata.org/sparql")
    sparql.setReturnFormat(JSON)

    for wikipedia_title in wikipedia_titles:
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
        except Exception:
            continue
    return None


def query_multilingual_labels(qid: str, languages: List[str] = ["zh", "ko"]) -> Dict[str, str]:
    """
    通过 Wikidata EntityData JSON 获取多语言标签（设置 UA 以避免 403）
    """
    url = f"https://www.wikidata.org/wiki/Special:EntityData/{qid}.json"
    headers = {"User-Agent": "Simple-HHEA/1.0 (research; contact@example.com)"}
    try:
        resp = requests.get(url, headers=headers, timeout=8)
        resp.raise_for_status()
        data = resp.json()
        node = data.get("entities", {}).get(qid, {})
        label_map = node.get("labels", {})
        labels = {}
        for lang in languages:
            if lang in label_map:
                labels[lang] = label_map[lang]["value"]
        return labels
    except Exception:
        return {}


def enrich_entities_with_multilingual_names(
    entities: Dict[int, str],
    qid_map: Dict[int, str],
    target_languages: List[str] = ["zh", "ko"],
    max_queries: int = None,
    delay: float = 0.0,
    workers: int = 16,
    checkpoint_every: int = 500,
    ckpt_path: str = None,
    resume_from_ckpt: Dict = None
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
    total = min(len(entities), max_queries) if max_queries else len(entities)
    print(f"开始查询 {total} 个实体的多语言名称... (并行 {workers} 线程, delay={delay}s)")

    items = list(entities.items())
    if max_queries:
        items = items[:max_queries]

    # 初始化（支持从检查点恢复，保证键为 int）
    enriched = {}
    success = 0
    fail = 0
    processed = 0
    if resume_from_ckpt:
        enriched_raw = resume_from_ckpt.get("enriched", {})
        enriched = {int(k): v for k, v in enriched_raw.items()}
        success = resume_from_ckpt.get("success", 0)
        fail = resume_from_ckpt.get("fail", 0)
        processed = len(enriched)

    def worker(item):
        eid, name = item
        qid = qid_map.get(eid, None)
        if not qid:
            titles = candidate_titles(name)
            qid = query_wikidata_qid(titles)
        if not qid:
            return eid, {"en": name}, False
        labels = query_multilingual_labels(qid, target_languages)
        labels["en"] = name
        labels["qid"] = qid
        return eid, labels, True

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(worker, item): idx for idx, item in enumerate(items)}
        for fut in as_completed(futures):
            idx = futures[fut]
            eid, labels, ok = fut.result()
            enriched[eid] = labels
            if ok:
                success += 1
            else:
                fail += 1
            processed += 1
            if (idx + 1) % 200 == 0 or idx < 20:
                status = "ok" if ok else "skip"
                langs = ", ".join([f"{k}:{v[:15]}..." for k, v in labels.items() if k in target_languages])
                print(f"{idx + 1}/{total} [{status}] {labels.get('en','')[:40]} -> {langs}")
            if delay:
                time.sleep(delay)

            # checkpoint
            if ckpt_path and processed % checkpoint_every == 0:
                with open(ckpt_path, "w", encoding="utf-8") as fw:
                    json.dump({"enriched": enriched, "success": success, "fail": fail}, fw, ensure_ascii=False)
                print(f"已写入检查点: {ckpt_path} (processed {processed})")

    print(f"完成: 成功 {success}, 跳过 {fail}")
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
    parser.add_argument('--delay', type=float, default=0.0,
                        help='查询间隔（秒），默认0以提速')
    parser.add_argument('--workers', type=int, default=16,
                        help='并行线程数 (默认16)')
    parser.add_argument('--checkpoint_every', type=int, default=500,
                        help='每处理多少条写一次检查点')
    parser.add_argument('--checkpoint', type=str, default='multilingual_ckpt.json',
                        help='检查点文件路径')
    parser.add_argument('--resume', action='store_true',
                        help='从checkpoint恢复已处理的enriched结果继续跑')
    parser.add_argument('--qid_file', type=str, default=None,
                        help='可选：提供已有的QID文件（格式 ent_id\\tQxxxx），可跳过QID查询')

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
    # 读取已有QID（如有）
    qid_file = args.qid_file or os.path.join(args.data, f"ent_ids_{args.kg}_qids")
    qid_map = {}
    if os.path.exists(qid_file):
        with open(qid_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 2 and parts[1]:
                    qid_map[int(parts[0])] = parts[1]
        print(f"读取到 {len(qid_map)} 条现有QID (来源: {qid_file})")
    print(f"加载 {len(entities)} 个实体")

    # 查询多语言名称
    target_languages = args.languages.split(',')
    # 如果需要恢复
    resume_obj = None
    if args.resume and os.path.exists(args.checkpoint):
        with open(args.checkpoint, "r", encoding="utf-8") as fr:
            resume_obj = json.load(fr)
        print(f"从检查点恢复: {args.checkpoint} (包含 {len(resume_obj.get('enriched', {}))} 条)")

    enriched = enrich_entities_with_multilingual_names(
        entities,
        qid_map,
        target_languages=target_languages,
        max_queries=args.max_queries,
        delay=args.delay,
        workers=args.workers,
        checkpoint_every=args.checkpoint_every,
        ckpt_path=args.checkpoint,
        resume_from_ckpt=resume_obj
    )

    # 保存结果
    save_multilingual_entities(enriched, args.data, args.kg)

    print("\n✓ 多语言扩展完成！")
    print("\n下一步：")
    print("1. 检查生成的文件质量")
    print("2. 运行: python process_name_embedding.py --data icews_wiki --model xlm-roberta-base")


if __name__ == '__main__':
    main()
