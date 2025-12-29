import argparse
import os
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
from tqdm import tqdm

import torch
from transformers import AutoTokenizer, AutoModel

# 确保可以从项目根目录导入 CSLS_ / utils
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 复用项目内的评估与数据读取逻辑，确保结果与主训练脚本一致
from CSLS_ import eval_alignment_by_sim_mat
from utils import load_alignments


def load_alignments_safe(file_path: str) -> np.ndarray:
    """兼容性读取对齐文件，跳过空行或残缺行。"""
    alignments = []
    with open(file_path, "r", encoding="utf-8") as fr:
        for line in fr:
            parts = line.strip().split("\t")
            if len(parts) != 2:
                continue
            try:
                e1, e2 = int(parts[0]), int(parts[1])
                alignments.append([e1, e2])
            except ValueError:
                continue
    return np.array(alignments, dtype=np.int64)


def load_entity_names(data_dir: str, language: str = "en") -> Tuple[List[str], int, int]:
    """读取实体名称，返回名字列表以及KG1/KG2的实体数量。

    - ent_ids_1: 必须存在，默认从0开始连续编号。
    - ent_ids_2_{language}: 如不存在则回退到 ent_ids_2。
    """

    ent1_path = os.path.join(data_dir, "ent_ids_1")
    ent2_file = f"ent_ids_2_{language}" if language != "en" else "ent_ids_2"
    ent2_path = os.path.join(data_dir, ent2_file)
    if not os.path.exists(ent2_path):
        ent2_path = os.path.join(data_dir, "ent_ids_2")

    ent1_names, ent2_names = [], []
    with open(ent1_path, "r", encoding="utf-8") as fr:
        for line in fr:
            if line.strip():
                _, name = line.rstrip("\n").split("\t", 1)
                ent1_names.append(name)
    with open(ent2_path, "r", encoding="utf-8") as fr:
        for line in fr:
            if line.strip():
                _, name = line.rstrip("\n").split("\t", 1)
                ent2_names.append(name)

    names = ent1_names + ent2_names
    return names, len(ent1_names), len(ent2_names)


def build_neighbor_index(triples_path: str, ent_offset: int = 0) -> List[List[int]]:
    """从 triples_* 构建一跳邻居列表。

    只使用同一KG的三元组文件，返回相对ID（不含 offset）。
    """

    with open(triples_path, "r", encoding="utf-8") as fr:
        triples = [line.rstrip("\n").split("\t") for line in fr if line.strip()]

    triples = np.array(triples, dtype=np.int64)
    max_id = int(triples[:, [0, 2]].max()) - ent_offset
    neigh = [[] for _ in range(max_id + 1)]
    for h, _, t, _, _ in triples:
        h -= ent_offset
        t -= ent_offset
        if h == t:
            continue
        neigh[h].append(t + ent_offset)
        neigh[t].append(h + ent_offset)
    # 去重并保持可重复性
    for i in range(len(neigh)):
        if neigh[i]:
            neigh[i] = list(dict.fromkeys(neigh[i]))
    return neigh


def make_texts(names: List[str], ent1_len: int, neigh1: List[List[int]], neigh2: List[List[int]],
               max_neighbors: int = 5, with_neighbors: bool = False) -> List[str]:
    """根据名称与邻居构造可送入编码器的文本。"""

    texts = []
    total = len(names)
    for eid in range(total):
        base = names[eid]
        if not with_neighbors:
            texts.append(base)
            continue
        if eid < ent1_len:
            neigh_ids = neigh1[eid]
        else:
            neigh_ids = neigh2[eid - ent1_len]
        neigh_ids = neigh_ids[:max_neighbors]
        neigh_names = [names[nid] for nid in neigh_ids]
        if neigh_names:
            text = f"{base}. Neighbors: " + "; ".join(neigh_names)
        else:
            text = base
        texts.append(text)
    return texts


def encode_texts(texts: List[str], model_name: str, device: str = "cpu", batch_size: int = 32) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    all_vecs = []
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="encoding"):
            batch = texts[i:i + batch_size]
            inputs = tokenizer(batch, padding=True, truncation=True, return_tensors="pt").to(device)
            outputs = model(**inputs).last_hidden_state  # [B, L, H]
            vec = outputs.mean(dim=1)  # 平均池化
            vec = torch.nn.functional.normalize(vec, p=2, dim=1)
            all_vecs.append(vec.cpu())
    return torch.cat(all_vecs, dim=0).numpy()


def model_tag(model_name: str) -> str:
    """将模型名转换为可用于文件名的短标签。"""
    return model_name.strip().replace("/", "-").replace(" ", "_")


def load_precomputed(data_dir: str, dim: int, language: str, model_name: str = None) -> np.ndarray:
    """
    加载已有降维后的名称嵌入，并按实体ID顺序对齐。
    
    Args:
        data_dir: 数据目录
        dim: 嵌入维度
        language: 语言后缀（en/zh/ko等）
        model_name: 模型名称（与 process_name_embedding.py 的 --model 一致），必须指定
    """
    if model_name is None:
        raise ValueError("必须指定 model_name 参数，用于加载对应模型的名称嵌入。")
    
    model_tag = model_name.replace("/", "-").replace(":", "-").replace(" ", "_")
    lang_suffix = f"_{language}" if language != "en" else ""
    ent1_file = os.path.join(data_dir, f"ent_1_emb_{dim}_{model_tag}{lang_suffix}.txt")
    ent2_file = os.path.join(data_dir, f"ent_2_emb_{dim}_{model_tag}{lang_suffix}.txt")
    
    if not (os.path.exists(ent1_file) and os.path.exists(ent2_file)):
        raise FileNotFoundError(
            f"名称嵌入文件未找到: {ent1_file} 或 {ent2_file}。\n"
            f"请确认已用 process_name_embedding.py 生成模型({model_name})与语言({language})的名称向量。"
        )
    
    ent1 = np.loadtxt(ent1_file)
    ent2 = np.loadtxt(ent2_file)
    return np.vstack([ent1, ent2])


def evaluate(embeddings: np.ndarray, ref_pairs_path: str, ent1_len: int, csls: int = 10,
             hit_k=(1, 5, 10), candidate_mode: str = "test_only"):
    """
    评估实体对齐性能

    Args:
        embeddings: 所有实体的嵌入 [total_entities, dim]
        ref_pairs_path: 测试集对齐对文件路径
        ent1_len: KG1的实体数量
        csls: CSLS k值
        hit_k: Hits@k 的k值列表
        candidate_mode: 候选集模式
            - "test_only": 仅在测试集中评估（默认，与原论文一致，避免数据泄露）
            - "all": 在整个KG2中评估（更严格，全局候选集）
    """
    # 使用安全读取以防数据文件中存在空行
    ref_pairs = load_alignments_safe(ref_pairs_path)

    # 判断 ref_pairs 第二列是否已是全局索引（ICEWS-WIKI 数据集默认是全局索引）
    use_global = np.max(ref_pairs[:, 1]) >= ent1_len

    if candidate_mode == "test_only":
        # 原始评估方式：仅在测试集中找（与原论文一致）
        left = embeddings[ref_pairs[:, 0]]
        if use_global:
            right = embeddings[ref_pairs[:, 1]]
        else:
            right = embeddings[ref_pairs[:, 1] + ent1_len]
        print(f"[info] 候选集模式: test_only (测试集 {len(ref_pairs)} 对)")
        _, acc, mrr = eval_alignment_by_sim_mat(left, right, list(hit_k), nums_threads=16, csls=csls, accurate=True)

    elif candidate_mode == "all":
        # 全局评估方式：在整个KG2中找（更严格）
        total_size = embeddings.shape[0]
        kg2_size = total_size - ent1_len

        left = embeddings[ref_pairs[:, 0]]  # [N, dim] KG1测试实体
        right = embeddings[ent1_len:]        # [kg2_size, dim] 整个KG2

        # 调整ref_pairs中的KG2索引为相对于KG2的索引
        adjusted_pairs = ref_pairs.copy()
        adjusted_pairs[:, 1] = adjusted_pairs[:, 1] - ent1_len if use_global else adjusted_pairs[:, 1]

        print(f"[info] 候选集模式: all (整个KG2 {kg2_size} 个实体)")

        # 使用调整后的索引进行评估
        # 注意：这里需要手动计算，因为评估函数期望索引对齐
        sim_mat = np.matmul(left, right.T)  # [N, kg2_size]

        # 应用CSLS
        if csls > 0:
            from CSLS_ import CSLS_sim
            csls1 = CSLS_sim(sim_mat, csls, 16)
            csls2 = CSLS_sim(sim_mat.T, csls, 16)
            sim_mat = 2 * sim_mat.T - csls1
            sim_mat = sim_mat.T - csls2

        # 计算指标
        mean_rank = 0
        mrr = 0
        num = [0 for k in hit_k]

        for i in range(len(adjusted_pairs)):
            target_idx = adjusted_pairs[i, 1]  # KG2中的相对索引
            rank = (-sim_mat[i, :]).argsort()
            rank_index = np.where(rank == target_idx)[0][0]
            mean_rank += (rank_index + 1)
            mrr += 1 / (rank_index + 1)
            for j in range(len(hit_k)):
                if rank_index < hit_k[j]:
                    num[j] += 1

        acc = np.array(num) / len(adjusted_pairs) * 100
        acc = [round(x, 2) for x in acc]
        mrr = mrr / len(adjusted_pairs)

    else:
        raise ValueError(f"不支持的候选集模式: {candidate_mode}")

    return acc, mrr


def main():
    parser = argparse.ArgumentParser(description="零训练直接评估名称/邻居文本嵌入的对齐准确率")
    parser.add_argument("--data", type=str, default="icews_wiki", help="数据集目录名（位于 data/ 下）")
    parser.add_argument("--language", type=str, default="en", help="KG2名称语言后缀，例如 en/zh/ko")
    parser.add_argument("--mode", type=str, default="name", choices=["name", "name+neighbor", "precomputed"],
                        help="name: 仅名称编码；name+neighbor: 名称+邻居文本；precomputed: 直接用已有嵌入文件")
    parser.add_argument("--encoder", type=str, default="albert-base-v2",
                        help="Transformers 文本编码模型；仅在非 precomputed 模式下使用（默认 albert-base-v2）")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_neighbors", type=int, default=5, help="邻居文本模式下最多加入的邻居数")
    parser.add_argument("--dim", type=int, default=64, help="预计算嵌入维度（precomputed 模式使用）")
    parser.add_argument("--name_model", type=str, default=None,
                        help="名称嵌入模型标签（precomputed 模式使用，与 process_name_embedding.py 的 --model 一致）。例如: albert-base-v2, BAAI/bge-m3")
    parser.add_argument("--csls", type=int, default=10, help="CSLS k 值，与主代码保持一致")
    parser.add_argument("--device", type=str, default=None, help="cpu / cuda:0 等；默认自动选择")
    parser.add_argument("--cache", action="store_true", help="在非 precomputed 模式下缓存/复用编码结果以避免重复计算")
    parser.add_argument("--overwrite", action="store_true", help="在缓存存在时强制重算并覆盖缓存")
    parser.add_argument("--candidate_mode", type=str, default="test_only", choices=["test_only", "all"],
                        help="候选集模式：test_only=仅测试集（与原论文一致），all=整个KG2（更严格）")
    args = parser.parse_args()

    data_dir = os.path.join("data", args.data)
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"未找到数据目录: {data_dir}")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] device = {device}")

    # 1) 加载名称
    names, ent1_len, ent2_len = load_entity_names(data_dir, args.language)
    total_nodes = len(names)
    print(f"[info] entities: KG1={ent1_len}, KG2={ent2_len}, total={total_nodes}")

    # 2) 构造文本或直接加载嵌入
    cache_dir = os.path.join(data_dir, "cache_eval")
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(
        cache_dir,
        f"{args.mode}_{args.language}_{model_tag(args.encoder)}.npy"
    )

    if args.mode == "precomputed":
        if args.name_model is None:
            raise ValueError("使用 --mode precomputed 时必须指定 --name_model 参数。")
        embeddings = load_precomputed(data_dir, args.dim, args.language, args.name_model)
    else:
        if args.cache and (not args.overwrite) and os.path.exists(cache_file):
            print(f"[info] load cached embeddings: {cache_file}")
            embeddings = np.load(cache_file)
        else:
            neigh1 = build_neighbor_index(os.path.join(data_dir, "triples_1"), ent_offset=0)
            neigh2 = build_neighbor_index(os.path.join(data_dir, "triples_2"), ent_offset=ent1_len)
            texts = make_texts(
                names,
                ent1_len,
                neigh1,
                neigh2,
                max_neighbors=args.max_neighbors,
                with_neighbors=(args.mode == "name+neighbor"),
            )
            embeddings = encode_texts(texts, args.encoder, device=device, batch_size=args.batch_size)
            if args.cache:
                np.save(cache_file, embeddings)
                print(f"[info] cached embeddings saved to {cache_file}")

    # 3) 评估（ref_pairs 对应验证/测试集）
    ref_path = os.path.join(data_dir, "ref_pairs")
    acc, mrr = evaluate(embeddings, ref_path, ent1_len=ent1_len, csls=args.csls,
                        candidate_mode=args.candidate_mode)
    print(f"[result] hits@1/5/10 = {acc}, MRR = {mrr:.4f}")


if __name__ == "__main__":
    main()
