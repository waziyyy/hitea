import argparse
import json
import os
import random
import time
from typing import List, Tuple, Dict, Set, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
import threading

import requests
from tqdm import tqdm

# 导入LLM提取器
try:
    from wiki_triple_extractor import WikiTripleExtractor
    LLM_EXTRACTION_AVAILABLE = True
except ImportError:
    LLM_EXTRACTION_AVAILABLE = False
    print("[warning] wiki_triple_extractor模块未找到，LLM提取功能不可用")


WIKI_API = "https://en.wikipedia.org/w/api.php"
HEADERS = {
    "User-Agent": "Simple-HHEA-distractor/0.1 (+https://example.com; contact: research@example.com)"
}


def load_ent_file(path: str) -> Tuple[Dict[int, int], List[str]]:
    """
    读取 ent_ids_* 文件。
    返回：id -> 行号 的映射，以及按行号排列的名称列表。
    """
    id2idx = {}
    names = []
    with open(path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            ent_id_str, name = line.rstrip("\n").split("\t", 1)
            ent_id = int(ent_id_str)
            id2idx[ent_id] = idx
            names.append(name)
    return id2idx, names


def load_triples(path: str) -> List[Tuple[int, int, int, int, int]]:
    triples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            h, r, t, ts, te = line.rstrip("\n").split("\t")
            triples.append((int(h), int(r), int(t), int(ts), int(te)))
    return triples


def load_rel_ids(path: str) -> Dict[int, str]:
    """
    加载 rel_ids_2 文件，返回 rel_id -> rel_name 的映射。
    格式：rel_id \t rel_name
    """
    rel_map = {}
    if not os.path.exists(path):
        return rel_map
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                rel_id = int(parts[0])
                rel_name = parts[1]
                rel_map[rel_id] = rel_name
    return rel_map


def wiki_search(title: str, k: int, delay: float) -> List[str]:
    """
    使用 Wikipedia search API 返回候选页面标题（不含原始 title）。
    """
    params = {
        "action": "query",
        "list": "search",
        "srsearch": title,
        "srlimit": k + 5,  # 多取一些，后续去重过滤
        "format": "json"
    }
    try:
        resp = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        hits = [item["title"] for item in data.get("query", {}).get("search", [])]
    except Exception:
        hits = []
    time.sleep(delay)
    return hits


def wiki_get_text(title: str, delay: float, max_length: int = 2000, max_retries: int = 3) -> str:
    """
    获取Wikipedia页面的文本内容（摘要）。
    
    Args:
        title: 页面标题
        delay: 请求间隔
        max_length: 最大文本长度（字符数）
        max_retries: 最大重试次数
    
    Returns:
        页面文本内容，如果失败返回空字符串
    """
    params = {
        "action": "query",
        "titles": title,
        "prop": "extracts",
        "exintro": True,  # 只获取介绍部分
        "explaintext": True,  # 纯文本格式
        "format": "json"
    }
    
    for attempt in range(max_retries):
        try:
            resp = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            pages = data.get("query", {}).get("pages", {})
            
            # 检查页面是否存在
            for page_id, page in pages.items():
                # 检查是否是重定向或缺失页面
                if page_id == "-1":
                    # 页面不存在
                    return ""
                
                # 检查是否是重定向
                if "redirect" in page:
                    # 是重定向页，尝试获取重定向目标
                    redirect_title = page.get("redirect", {}).get("title", "")
                    if redirect_title and attempt < max_retries - 1:
                        params["titles"] = redirect_title
                        time.sleep(delay)
                        continue
                    return ""
                
                text = page.get("extract", "")
                if text:
                    # 截断到最大长度
                    if len(text) > max_length:
                        text = text[:max_length] + "..."
                    return text
                else:
                    # 页面存在但没有文本内容（可能是消歧义页或其他特殊页面）
                    return ""
            
            # 没有找到页面
            return ""
            
        except requests.exceptions.RequestException as e:
            if attempt < max_retries - 1:
                wait_time = delay * (attempt + 1)
                time.sleep(wait_time)
                continue
            else:
                # 重试失败
                return ""
        except Exception as e:
            # 其他异常，直接返回空字符串
            return ""
        finally:
            if attempt < max_retries - 1:
                time.sleep(delay)
    
    return ""


def wiki_links(title: str, max_links: int, delay: float) -> List[str]:
    """
    获取页面的前 max_links 个 wikilink，用于构造结构。
    """
    params = {
        "action": "query",
        "titles": title,
        "prop": "links",
        "pllimit": max_links,
        "format": "json"
    }
    links = []
    try:
        resp = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        pages = data.get("query", {}).get("pages", {})
        for _, page in pages.items():
            for link in page.get("links", []):
                if "title" in link:
                    links.append(link["title"])
    except Exception:
        links = []
    time.sleep(delay)
    return links


def sample_incident_edges(
    triples: List[Tuple[int, int, int, int, int]],
    target_id: int,
    max_each_side: int,
) -> List[Tuple[int, int, int, int, int]]:
    """
    选出与 target_id 相连的前 max_each_side 条 head 边和 tail 边。
    """
    head_edges, tail_edges = [], []
    for trip in triples:
        h, r, t, ts, te = trip
        if h == target_id and len(head_edges) < max_each_side:
            head_edges.append(trip)
        if t == target_id and len(tail_edges) < max_each_side:
            tail_edges.append(trip)
        if len(head_edges) >= max_each_side and len(tail_edges) >= max_each_side:
            break
    return head_edges + tail_edges


def _add_link_triples(
    title: str,
    cur_id: int,
    links_per_entity: int,
    delay: float,
    created_entities: Dict[str, int],
    new_ent_lines: List[str],
    new_triples: List[Tuple[int, int, int, int, int]],
    original_rel_map: Dict[int, str],
    original_edges: List[Tuple[int, int, int, int, int]],
    new_id: int,
    readable_triples: Optional[List[Dict]] = None,
    lock: Optional[Lock] = None
) -> int:
    """
    使用简单的链接方式生成三元组（降级策略）
    
    Returns:
        更新后的new_id
    """
    links = wiki_links(title, links_per_entity, delay)
    for link_title in links:
        # 线程安全：获取实体ID
        if lock:
            lock.acquire()
        try:
            # 如果实体已存在，复用ID；否则创建新实体
            if link_title in created_entities:
                obj_id = created_entities[link_title]
            else:
                obj_id = new_id
                new_id += 1
                new_ent_lines.append(f"{obj_id}\t{link_title}\n")
                created_entities[link_title] = obj_id
        finally:
            if lock:
                lock.release()
        
        # 使用原始关系映射中的关系（如果有），否则使用默认关系
        if original_rel_map:
            # 从原始边中采样关系类型，或随机选择一个
            if original_edges:
                _, r_sample, _, _, _ = random.choice(original_edges)
                r = r_sample
            else:
                # 随机选择一个原始关系类型
                r = random.choice(list(original_rel_map.keys()))
        else:
            r = 0  # 默认关系ID
        
        # 使用常见的时间戳（从原始边中采样，或使用0）
        if original_edges:
            _, _, _, ts_sample, te_sample = random.choice(original_edges)
            ts, te = ts_sample, te_sample
        else:
            ts, te = 0, 0
        
        # 线程安全：添加三元组
        if lock:
            lock.acquire()
        try:
            new_triples.append((cur_id, r, obj_id, ts, te))
            
            # 记录明文三元组（降级策略生成的链接）
            if readable_triples is not None:
                rel_name = original_rel_map.get(r, f"relation_{r}")
                readable_triples.append({
                    "head": title,
                    "relation": rel_name,
                    "tail": link_title,
                    "head_id": cur_id,
                    "relation_id": r,
                    "tail_id": obj_id,
                    "time_start": ts,
                    "time_end": te,
                    "source_entity": title,
                    "note": "generated from wiki links (fallback)"
                })
        finally:
            if lock:
                lock.release()
    
    return new_id


def process_single_entity(
    gid: int,
    name: str,
    args,
    triples2: List[Tuple[int, int, int, int, int]],
    ent2_id_to_name: Dict[int, str],
    original_rel_map: Dict[int, str],
    llm_extractor: Optional[WikiTripleExtractor],
    shared_state: Dict,
    lock: Lock
) -> Dict:
    """
    处理单个实体的干扰项提取（线程安全版本）
    
    Returns:
        包含该实体处理结果的字典
    """
    result = {
        "ent_lines": [],
        "triples": [],
        "readable_triples": [],
        "new_id_increment": 0
    }
    
    # 搜索干扰候选
    hits = wiki_search(name, args.k, args.delay)
    # 过滤掉原名称
    hits = [h for h in hits if h.lower() != name.lower()][: args.k]
    if not hits:
        return result
    
    # 如果启用边复制，从原实体采样边
    original_edges = []
    if args.edge_copy > 0:
        original_edges = sample_incident_edges(triples2, gid, args.edge_copy)
    
    local_created_entities = {}  # 本地创建的实体（用于去重）
    local_new_id_start = 0
    
    # 线程安全：获取起始ID
    lock.acquire()
    try:
        local_new_id_start = shared_state["new_id"]
        shared_state["new_id"] += len(hits)  # 预分配ID
    finally:
        lock.release()
    
    local_new_id = local_new_id_start
    
    for title in hits:
        cur_id = local_new_id
        local_new_id += 1
        # 先创建实体（如果后续LLM提取失败，实体仍然会保留，但没有三元组）
        result["ent_lines"].append(f"{cur_id}\t{title}\n")
        local_created_entities[title] = cur_id
        
        # 1. 从原实体复制边（保持原始关系类型和时间戳）
        for h, r, t, ts, te in original_edges:
            # 查找目标实体：如果目标实体在原KG2中，尝试找到对应的名称
            if t in ent2_id_to_name:
                target_name = ent2_id_to_name[t]
                # 为这个目标实体创建一个新实体（或复用已创建的）
                if target_name not in local_created_entities:
                    # 线程安全：获取新ID
                    lock.acquire()
                    try:
                        if target_name not in shared_state["created_entities"]:
                            target_id = shared_state["new_id"]
                            shared_state["new_id"] += 1
                            shared_state["created_entities"][target_name] = target_id
                            result["ent_lines"].append(f"{target_id}\t{target_name}\n")
                        else:
                            target_id = shared_state["created_entities"][target_name]
                    finally:
                        lock.release()
                else:
                    target_id = local_created_entities[target_name]
                
                # 复制边：使用原始的关系ID和时间戳
                result["triples"].append((cur_id, r, target_id, ts, te))
                
                # 记录明文三元组（从原实体复制的边）
                rel_name = original_rel_map.get(r, f"relation_{r}")
                result["readable_triples"].append({
                    "head": title,
                    "relation": rel_name,
                    "tail": target_name,
                    "head_id": cur_id,
                    "relation_id": r,
                    "tail_id": target_id,
                    "time_start": ts,
                    "time_end": te,
                    "source_entity": title,
                    "note": "copied from original entity"
                })
        
        # 2. 使用LLM提取生成结构边（不允许降级）
        if args.use_llm_extraction and llm_extractor:
            # 使用LLM从Wikipedia文本提取三元组
            try:
                wiki_text = wiki_get_text(title, args.delay, max_length=2000, max_retries=3)
                if not wiki_text:
                    # 无法获取文本，跳过该干扰项（不生成三元组）
                    print(f"[warning] 无法获取 {title} 的文本，跳过该干扰项")
                    continue  # 跳过当前干扰项，继续处理下一个
                
                extracted_triples = llm_extractor.extract_triples(wiki_text, title)
                # 限制三元组数量
                extracted_triples = extracted_triples[:args.llm_max_triples]
                
                if not extracted_triples:
                    # LLM提取失败或没有提取到三元组，跳过该干扰项（保留实体但不生成三元组）
                    print(f"[warning] 从 {title} 未提取到有效三元组，跳过该干扰项（仅保留实体）")
                    continue
                
                for triple in extracted_triples:
                    head_name = triple["head"]
                    relation_name = triple["relation"]
                    tail_name = triple["tail"]
                    
                    # 获取关系ID
                    rel_id = llm_extractor.get_relation_id(relation_name)
                    if rel_id is None:
                        continue  # 跳过无效关系
                    
                    # 处理head实体（通常是当前干扰项）
                    if head_name.lower() == title.lower() or head_name == title:
                        head_id = cur_id
                    else:
                        # 如果head是其他实体，创建或查找
                        if head_name not in local_created_entities:
                            # 线程安全：获取新ID
                            lock.acquire()
                            try:
                                if head_name not in shared_state["created_entities"]:
                                    head_id = shared_state["new_id"]
                                    shared_state["new_id"] += 1
                                    shared_state["created_entities"][head_name] = head_id
                                    result["ent_lines"].append(f"{head_id}\t{head_name}\n")
                                else:
                                    head_id = shared_state["created_entities"][head_name]
                            finally:
                                lock.release()
                        else:
                            head_id = local_created_entities[head_name]
                    
                    # 处理tail实体
                    if tail_name not in local_created_entities:
                        # 线程安全：获取新ID
                        lock.acquire()
                        try:
                            if tail_name not in shared_state["created_entities"]:
                                tail_id = shared_state["new_id"]
                                shared_state["new_id"] += 1
                                shared_state["created_entities"][tail_name] = tail_id
                                result["ent_lines"].append(f"{tail_id}\t{tail_name}\n")
                            else:
                                tail_id = shared_state["created_entities"][tail_name]
                        finally:
                            lock.release()
                    else:
                        tail_id = local_created_entities[tail_name]
                    
                    # 添加三元组（时间戳从原始边中采样，或使用0）
                    if original_edges:
                        _, _, _, ts_sample, te_sample = random.choice(original_edges)
                        ts, te = ts_sample, te_sample
                    else:
                        ts, te = 0, 0
                    result["triples"].append((head_id, rel_id, tail_id, ts, te))
                    
                    # 记录明文三元组（用于评估）
                    result["readable_triples"].append({
                        "head": head_name,
                        "relation": relation_name,
                        "tail": tail_name,
                        "head_id": head_id,
                        "relation_id": rel_id,
                        "tail_id": tail_id,
                        "time_start": ts,
                        "time_end": te,
                        "source_entity": title
                    })
                
                if extracted_triples:
                    print(f"[info] 从 {title} 提取了 {len(extracted_triples)} 个三元组")
                    
            except Exception as e:
                # LLM提取异常，跳过该干扰项（不降级，但保留实体）
                print(f"[error] LLM提取失败（{title}）: {e}，跳过该干扰项（仅保留实体）")
                continue  # 跳过当前干扰项，继续处理下一个
        elif not args.use_llm_extraction:
            # 未启用LLM提取，使用简单的链接方式（这是正常的，不是降级）
            local_new_id = _add_link_triples(
                title, cur_id, args.links_per_entity, args.delay,
                shared_state["created_entities"], result["ent_lines"], result["triples"],
                original_rel_map, original_edges, local_new_id, result["readable_triples"], lock
            )
        else:
            # 启用了LLM提取但没有提取器，跳过（保留实体）
            print(f"[error] LLM提取器未初始化，跳过 {title}（仅保留实体）")
            continue
    
    result["new_id_increment"] = local_new_id - local_new_id_start
    return result


def main():
    parser = argparse.ArgumentParser(
        description="为测试集 KG2 实体从 Wikipedia 添加干扰实体并生成简单图结构"
    )
    parser.add_argument("--data", type=str, default="icews_wiki", help="数据集名（位于 data/ 下）")
    parser.add_argument("--k", type=int, default=3, help="每个测试实体添加的干扰实体数")
    parser.add_argument("--edge_copy", type=int, default=0, help="从原实体拷贝的 incident 边数量（每侧最多）；设为0表示不拷贝")
    parser.add_argument("--delay", type=float, default=0.5, help="Wikipedia API 请求间隔，防止被限流")
    parser.add_argument("--links_per_entity", type=int, default=5, help="为干扰实体从wiki提取的链接数，用于生成结构")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--output_tag", type=str, default="distract", help="输出文件后缀标记")
    parser.add_argument("--max_entities", type=int, default=None, help="仅处理前 N 个测试KG2实体（用于抽样调试）")
    parser.add_argument("--offset", type=int, default=0, help="从排序后的第 offset 个测试实体开始处理（便于分批运行）")
    parser.add_argument("--append", action="store_true", help="存在输出文件时以追加模式写入（分批生成时使用）")
    parser.add_argument("--use_llm_extraction", action="store_true", help="使用LLM从Wikipedia文本提取三元组（而非简单链接）")
    parser.add_argument("--llm_api_key", type=str, default=None, help="DeepSeek API密钥（可通过环境变量DEEPSEEK_API_KEY设置）")
    parser.add_argument("--llm_max_triples", type=int, default=10, help="每个干扰项最多提取的三元组数量")
    parser.add_argument("--num_threads", type=int, default=4, help="并行处理的线程数（默认: 4）")
    args = parser.parse_args()

    random.seed(args.seed)
    data_dir = os.path.join("data", args.data)
    ent1_path = os.path.join(data_dir, "ent_ids_1")
    ent2_path = os.path.join(data_dir, "ent_ids_2")
    triples2_path = os.path.join(data_dir, "triples_2")
    ref_pairs_path = os.path.join(data_dir, "ref_pairs")

    # 加载实体与三元组
    ent1_map, _ = load_ent_file(ent1_path)
    ent2_map, ent2_names = load_ent_file(ent2_path)
    triples2 = load_triples(triples2_path)
    
    # 加载原始关系映射（用于保持格式一致）
    rel_ids_2_path = os.path.join(data_dir, "rel_ids_2")
    original_rel_map = load_rel_ids(rel_ids_2_path)
    print(f"[info] 加载了 {len(original_rel_map)} 个原始关系类型")
    
    # 初始化LLM提取器（如果启用）
    llm_extractor: Optional[WikiTripleExtractor] = None
    if args.use_llm_extraction:
        if not LLM_EXTRACTION_AVAILABLE:
            print("[error] LLM提取功能不可用，请检查wiki_triple_extractor模块")
            return
        
        api_key = args.llm_api_key or os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            print("[error] 未提供DeepSeek API密钥")
            print("[info] 请使用以下方式之一提供密钥：")
            print("  1. 命令行参数: --llm_api_key sk-...")
            print("  2. 环境变量: export DEEPSEEK_API_KEY=sk-...")
            print("[info] 获取API密钥: https://platform.deepseek.com/")
            return
        
        # 检查是否是占位符
        if "YOUR_API_KEY" in api_key.upper() or api_key.startswith("sk-xxxx"):
            print("[error] 检测到占位符API密钥，请使用真实的DeepSeek API密钥")
            print("[info] 获取API密钥: https://platform.deepseek.com/")
            return
        
        if not original_rel_map:
            print("[error] 无法加载关系映射，LLM提取需要关系映射")
            return
        
        try:
            llm_extractor = WikiTripleExtractor(
                api_key=api_key,
                relation_map=original_rel_map,
                max_retries=3
            )
            print(f"[info] LLM提取器已初始化（DeepSeek）")
        except ValueError as e:
            print(f"[error] API密钥验证失败: {e}")
            print("[info] 请检查：")
            print("  1. API密钥是否正确（通常以'sk-'开头）")
            print("  2. API密钥是否已过期")
            print("  3. 账户是否有足够的余额")
            print("[info] 获取新密钥: https://platform.deepseek.com/")
            return

    # 读取测试集 KG2 实体（原始 id 是全局 id）
    test_kg2_ids: Set[int] = set()
    with open(ref_pairs_path) as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.strip().split("\t")
            if len(parts) != 2:
                continue
            l, r = parts
            test_kg2_ids.add(int(r))
    test_kg2_list = sorted(list(test_kg2_ids))
    
    # 记录干扰项实体的ID范围（用于后续识别）
    distractor_id_start = max(max(ent1_map.keys()), max(ent2_map.keys())) + 1
    if args.offset:
        test_kg2_list = test_kg2_list[args.offset :]
    if args.max_entities:
        test_kg2_list = test_kg2_list[: args.max_entities]

    # 生成新实体 id 起点（已在上面计算）
    new_id = distractor_id_start

    new_ent_lines = []
    new_triples = []
    # 明文三元组用于评估（格式：human-readable）
    readable_triples = []  # List[Dict] with keys: head, relation, tail, head_id, relation_id, tail_id
    # 使用原始关系映射，保持格式一致
    rel_name_to_id = original_rel_map.copy() if original_rel_map else {}
    # 如果原始关系映射为空，则使用默认的 wiki_link
    if not rel_name_to_id:
        rel_name_to_id = {"wiki_link": 0}
        print("[warning] 未找到原始关系映射，将使用默认的 wiki_link 关系")
    
    # 构建实体ID到名称的映射（用于查找目标实体名称）
    ent2_id_to_name = {gid: ent2_names[ent2_map[gid]] for gid in ent2_map.keys()}
    # 构建实体名称到ID的映射（用于查找已存在的实体）
    ent2_name_to_id = {name: gid for gid, name in ent2_id_to_name.items()}
    
    # 用于跟踪已创建的实体（避免重复创建相同的实体）
    created_entities = {}  # name -> id

    print(f"[info] 将为 {len(test_kg2_list)} 个测试集 KG2 实体添加干扰，每个 {args.k} 个。")
    print(f"[info] 使用 {args.num_threads} 个线程并行处理")
    if args.edge_copy > 0:
        print(f"[info] 将从每个原实体复制最多 {args.edge_copy} 条边（每侧）")
    if args.use_llm_extraction:
        print(f"[info] 将使用LLM从Wikipedia文本提取三元组（每个干扰项最多{args.llm_max_triples}个）")
    
    # 共享状态（线程安全）
    shared_state = {
        "new_id": new_id,
        "created_entities": created_entities
    }
    lock = Lock()
    
    # 多线程处理
    with ThreadPoolExecutor(max_workers=args.num_threads) as executor:
        # 提交所有任务
        future_to_gid = {
            executor.submit(
                process_single_entity,
                gid,
                ent2_names[ent2_map[gid]],
                args,
                triples2,
                ent2_id_to_name,
                original_rel_map,
                llm_extractor,
                shared_state,
                lock
            ): gid
            for gid in test_kg2_list
        }
        
        # 收集结果（带进度条）
        with tqdm(total=len(test_kg2_list), desc="add distractors") as pbar:
            for future in as_completed(future_to_gid):
                gid = future_to_gid[future]
                try:
                    result = future.result()
                    # 线程安全：合并结果
                    lock.acquire()
                    try:
                        new_ent_lines.extend(result["ent_lines"])
                        new_triples.extend(result["triples"])
                        readable_triples.extend(result["readable_triples"])
                    finally:
                        lock.release()
                except Exception as e:
                    print(f"[error] 处理实体 {gid} 时出错: {e}")
                finally:
                    pbar.update(1)

    # 写出新文件
    ent_out = os.path.join(data_dir, f"ent_ids_2_{args.output_tag}")
    tri_out = os.path.join(data_dir, f"triples_2_{args.output_tag}")
    rel_out = os.path.join(data_dir, f"relation2id_{args.output_tag}.txt")
    rel_ids_out = os.path.join(data_dir, f"rel_ids_2_{args.output_tag}")
    readable_out = os.path.join(data_dir, f"triples_2_{args.output_tag}_readable.json")
    mode = "a" if args.append and os.path.exists(ent_out) else "w"
    with open(ent_out, mode, encoding="utf-8") as f:
        f.writelines(new_ent_lines)
    mode = "a" if args.append and os.path.exists(tri_out) else "w"
    with open(tri_out, mode, encoding="utf-8") as f:
        for h, r, t, ts, te in new_triples:
            f.write(f"{h}\t{r}\t{t}\t{ts}\t{te}\n")
    # 关系文件：如果使用原始关系映射，则保持原始格式
    # 否则创建新的关系文件
    if original_rel_map:
        # 使用原始关系映射，保持格式一致
        with open(rel_out, "w", encoding="utf-8") as f:
            # relation2id.txt 格式：第一行是总数，后续是 name \t id
            f.write(f"{len(original_rel_map)}\n")
            for rel_id, rel_name in sorted(original_rel_map.items(), key=lambda x: x[0]):
                f.write(f"{rel_name}\t{rel_id}\n")
        with open(rel_ids_out, "w", encoding="utf-8") as f:
            # rel_ids_2 格式：id \t name
            for rel_id, rel_name in sorted(original_rel_map.items(), key=lambda x: x[0]):
                f.write(f"{rel_id}\t{rel_name}\n")
    else:
        # 使用默认关系
        with open(rel_out, "w", encoding="utf-8") as f:
            f.write(f"{len(rel_name_to_id)}\n")
            for name, idx in sorted(rel_name_to_id.items(), key=lambda x: x[1]):
                f.write(f"{name}\t{idx}\n")
        with open(rel_ids_out, "w", encoding="utf-8") as f:
            for name, idx in sorted(rel_name_to_id.items(), key=lambda x: x[1]):
                f.write(f"{idx}\t{name}\n")

    # 写出明文三元组（JSON格式，便于评估）
    with open(readable_out, "w", encoding="utf-8") as f:
        json.dump(readable_triples, f, ensure_ascii=False, indent=2)
    
    # 记录干扰项ID范围信息
    distractor_id_end = shared_state["new_id"] - 1
    distractor_info = {
        "distractor_id_start": distractor_id_start,
        "distractor_id_end": distractor_id_end,
        "total_distractor_entities": len(new_ent_lines),
        "total_distractor_triples": len(new_triples),
        "output_tag": args.output_tag
    }
    info_out = os.path.join(data_dir, f"distractor_info_{args.output_tag}.json")
    with open(info_out, "w", encoding="utf-8") as f:
        json.dump(distractor_info, f, ensure_ascii=False, indent=2)
    
    print(f"[done] 生成干扰实体 {len(new_ent_lines)} 条，写入 {ent_out}")
    print(f"[done] 生成干扰三元组 {len(new_triples)} 条，写入 {tri_out}")
    print(f"[done] 明文三元组 {len(readable_triples)} 条，写入 {readable_out}（用于质量评估）")
    print(f"[done] 关系文件 {rel_out} / {rel_ids_out}")
    print(f"[done] 干扰项信息 {info_out}（ID范围: {distractor_id_start}-{distractor_id_end}）")
    print("提示：若要参与训练/评估，请将新文件合并到原 KG2（并重新生成名称/结构嵌入与 relation2id/rel_ids_2）。")
    print(f"提示：干扰项实体ID范围 [{distractor_id_start}, {distractor_id_end}]，可用于后续过滤或分析。")


if __name__ == "__main__":
    main()
