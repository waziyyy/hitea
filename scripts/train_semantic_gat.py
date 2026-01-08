import argparse
import os
import json
import sys
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

'''
默认运行参数（已设置为默认值，可直接运行）：
python scripts/train_semantic_gat.py --data icews_wiki --name_model albert-base-v2

完整参数示例（所有参数已设置为默认值）：
python scripts/train_semantic_gat.py   --data icews_wiki   --device cuda:0   --epochs 40   --lr 0.001   --batch_size 256   --tau 0.07   --heads 2   --hidden_dim 64   --dropout 0.1   --eval_interval 5   --conv_type transformer   --neighbor_hops 1   --name_model albert-base-v2   --name_language en   --wd 0.0   --use_amp   --gradient_accumulation_steps 16   --use_directed   --monitor_memory   --eval_languages en --self_loop --save_checkpoint --remove_url_prefix

如需禁用某些默认启用的选项，可使用对应的 --no_* 参数，例如：
python scripts/train_semantic_gat.py --data icews_wiki --name_model albert-base-v2 --no_use_amp --no_self_loop
'''
try:
    from torch_geometric.nn import GATConv, GATv2Conv, TransformerConv, GatedGraphConv
except ImportError as exc:
    raise ImportError(
        "torch-geometric is required for this script. "
        "Please install torch-geometric and its dependencies."
    ) from exc

# 导入 CSLS 评估模块（与 main_SimpleHHEA.py 保持一致）
# 需要从项目根目录导入
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
try:
    from CSLS_ import eval_alignment_by_sim_mat
except ImportError as exc:
    raise ImportError(
        "CSLS_ module is required for evaluation. "
        "Please ensure CSLS_.py is in the project root directory."
    ) from exc

# 导入Time2Vec和load_ent_time_matrix（用于时序信息融合，可选）
try:
    from model import Time2Vec
    from utils import load_ent_time_matrix
    TIME_MODULES_AVAILABLE = True
except ImportError:
    # 如果不使用时序功能，这些模块不是必需的
    TIME_MODULES_AVAILABLE = False
    Time2Vec = None
    load_ent_time_matrix = None


def _safe_model_tag(model_name: str) -> str:
    """将模型名转换为适合文件名的短标签（与 process_name_embedding.py 保持一致）"""
    return model_name.replace("/", "-").replace(":", "-")


def noise_name_emb(name_emb, noise_ratio, emb_size=64):
    """
    对名称嵌入应用掩码噪声（与 main_SimpleHHEA.py 保持一致）
    
    Args:
        name_emb: 名称嵌入矩阵 [num_entities, emb_dim]
        noise_ratio: 噪声比例（0-1之间），表示要掩码的维度比例
        emb_size: 嵌入维度（默认64）
    
    Returns:
        name_emb: 掩码后的名称嵌入
    """
    import random
    sample_list = [i for i in range(emb_size)]
    mask_id = random.sample(sample_list, int(emb_size * noise_ratio))
    name_emb[:, mask_id] = 0
    return name_emb


def load_name_embeddings(data_dir, dim=64, model_name=None, language="en", remove_url_prefix=False, add_noise=False, noise_ratio=0.3, use_whitened_emb=True):
    """
    加载名称嵌入，必须指定 model_name（与 process_name_embedding.py 的 --model 一致）。
    
    参数:
        use_whitened_emb: 是否使用白化降维后的嵌入（True=64维白化后，False=768维原始）
    
    文件命名格式（白化后）: ent_1_emb_<dim>_<model_tag>[_noprefix][_<lang>].txt
    文件命名格式（原始）:   ent_1_emb_<model_tag>[_noprefix][_<lang>].txt
    例如:
      use_whitened_emb=True:  ent_1_emb_64_albert-base-v2_noprefix.txt  (白化降维后64维)
      use_whitened_emb=False: ent_1_emb_albert-base-v2_noprefix.txt     (原始768维)
    
    注意：process_name_embedding.py 现在只生成带模型标签的文件，不再生成默认文件。
    """
    if model_name is None:
        raise ValueError("必须指定 model_name 参数，用于加载对应模型的名称嵌入。"
                         "请使用与 process_name_embedding.py 的 --model 一致的模型名称。")
    
    # 模型后缀（必须指定）
    tag = _safe_model_tag(model_name)
    
    # 根据是否使用白化选择文件名
    if use_whitened_emb:
        # 使用白化降维后的文件（包含维度）
        base_1 = f"ent_1_emb_{dim}_{tag}"
        base_2 = f"ent_2_emb_{dim}_{tag}"
    else:
        # 使用原始768维文件（不包含维度）
        base_1 = f"ent_1_emb_{tag}"
        base_2 = f"ent_2_emb_{tag}"
    
    # URL前缀标识（如果去除URL前缀）
    if remove_url_prefix:
        base_1 += "_noprefix"
        base_2 += "_noprefix"
    # 语言后缀（非 en 时才加）
    if language and language != "en":
        base_1 += f"_{language}"
        base_2 += f"_{language}"

    name_1 = os.path.join(data_dir, base_1 + ".txt")
    name_2 = os.path.join(data_dir, base_2 + ".txt")
    if not (os.path.exists(name_1) and os.path.exists(name_2)):
        prefix_info = "（去除URL前缀）" if remove_url_prefix else ""
        emb_type = "白化降维后" if use_whitened_emb else "原始"
        raise FileNotFoundError(
            f"Name embeddings not found: {name_1} or {name_2}. "
            f"请确认已用 process_name_embedding.py 生成相应模型({model_name})与语言({language})的{emb_type}名称向量{prefix_info}。"
        )
    kg1_name = np.loadtxt(name_1)
    kg2_name = np.loadtxt(name_2)
    name_emb = np.array(kg1_name.tolist() + kg2_name.tolist(), dtype=np.float32)
    actual_dim = name_emb.shape[1]
    emb_type = "白化降维后" if use_whitened_emb else "原始"
    print(f"[name_emb] loaded from {os.path.basename(name_1)}, {os.path.basename(name_2)}, shape={name_emb.shape} ({emb_type})")
    
    # 应用掩码噪声（如果启用）
    if add_noise:
        name_emb = noise_name_emb(name_emb, noise_ratio, emb_size=actual_dim)
        print(f"[name_emb] 已应用掩码噪声，噪声比例: {noise_ratio:.2%} (掩码维度: {int(actual_dim * noise_ratio)}/{actual_dim})")
    
    return name_emb


def load_relation_embeddings(data_dir, dim=32, model_name=None):
    """
    加载关系嵌入，支持：
    - 默认：rel_1_emb_32.txt / rel_2_emb_32.txt
    - 指定模型：rel_1_emb_32_<model_tag>.txt
      其中 model_tag 与 process_relation_embedding.py 中一致
    """
    base_1 = f"rel_1_emb_{dim}"
    base_2 = f"rel_2_emb_{dim}"
    if model_name:
        tag = _safe_model_tag(model_name)
        base_1 += f"_{tag}"
        base_2 += f"_{tag}"

    rel_1 = os.path.join(data_dir, base_1 + ".txt")
    rel_2 = os.path.join(data_dir, base_2 + ".txt")
    if not (os.path.exists(rel_1) and os.path.exists(rel_2)):
        raise FileNotFoundError(
            f"Relation embeddings not found: {rel_1} or {rel_2}. "
            f"请确认已用 process_relation_embedding.py 生成相应模型({model_name})的关系向量。"
        )
    kg1_rel = np.loadtxt(rel_1)
    kg2_rel = np.loadtxt(rel_2)
    # 构建 rel_id -> embedding 的映射字典
    # 需要读取 rel_ids_1 和 rel_ids_2 来建立映射
    rel_emb_dict = {}
    for rel_file, rel_emb in [("rel_ids_1", kg1_rel), ("rel_ids_2", kg2_rel)]:
        rel_path = os.path.join(data_dir, rel_file)
        if os.path.exists(rel_path):
            with open(rel_path, "r", encoding="utf-8") as fr:
                for idx, line in enumerate(fr):
                    parts = line.strip().split("\t")
                    if len(parts) >= 1:
                        rel_id = int(parts[0])
                        if idx < len(rel_emb):
                            rel_emb_dict[rel_id] = rel_emb[idx]
    print(f"[rel_emb] loaded from {os.path.basename(rel_1)}, {os.path.basename(rel_2)}, {len(rel_emb_dict)} relations, dim={dim}")
    return rel_emb_dict


def load_edges(triples_path_1, triples_path_2, node_size, add_self_loop=False, neighbor_hops=1, use_relation=False, directed=False):
    """
    加载边，可选择是否保留关系类型
    
    Args:
        use_relation: 如果为True，返回edge_index和edge_type（关系ID列表）
        directed: 如果为True，只存储原始方向（有向图），否则存储双向边（无向图）
    """
    edges = []
    edge_relations = []  # 存储每条边的关系ID

    def add_edge(h, t, r=None):
        if h == t:
            return
        if directed:
            # 有向图：只存储原始方向，减少一半边数
            edges.append((h, t))
            if use_relation and r is not None:
                edge_relations.append(r)
        else:
            # 无向图：存储双向边
            edges.append((h, t))
            edges.append((t, h))
            if use_relation and r is not None:
                edge_relations.append(r)
                edge_relations.append(r)  # 双向边使用相同关系

    def read_triples(path):
        with open(path, "r", encoding="utf-8") as fr:
            for line in fr:
                if not line:
                    continue
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue
                h, r, t = parts[:3]
                h, t = int(h), int(t)
                r = int(r) if use_relation else None
                add_edge(h, t, r)

    read_triples(triples_path_1)
    read_triples(triples_path_2)

    # expand multi-hop by connecting node to nodes within neighbor_hops (<=2 recommended)
    if neighbor_hops > 1:
        # 构建邻接表
        adj = [[] for _ in range(node_size)]
        for h, t in edges:
            if h != t:
                adj[h].append(t)
        
        # 对于多hop，新边的关系类型设为-1（表示间接连接，后续可以用零向量或特殊嵌入）
        for hop in range(2, neighbor_hops + 1):
            new_edges = []
            new_relations = []
            for i in range(node_size):
                frontier = set(adj[i])
                for _ in range(hop - 1):
                    nxt = set()
                    for nb in frontier:
                        nxt.update(adj[nb])
                    frontier = nxt
                for nb in frontier:
                    if nb != i:
                        if directed:
                            # 有向图：只添加单向边
                            new_edges.append((i, nb))
                            if use_relation:
                                new_relations.append(-1)  # 多hop边用-1标记
                        else:
                            # 无向图：添加双向边
                            new_edges.append((i, nb))
                            new_edges.append((nb, i))
                            if use_relation:
                                new_relations.append(-1)  # 多hop边用-1标记
                                new_relations.append(-1)
            edges.extend(new_edges)
            if use_relation:
                edge_relations.extend(new_relations)

    if add_self_loop:
        for i in range(node_size):
            edges.append((i, i))
            if use_relation:
                edge_relations.append(-1)  # 自环也用-1标记

    if not edges:
        raise ValueError("No edges found from triples files.")

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    
    if use_relation:
        edge_type = torch.tensor(edge_relations, dtype=torch.long)
        return edge_index, edge_type
    else:
        return edge_index


def load_alignments(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Alignment file not found: {path}")
    alignments = []
    with open(path, "r", encoding="utf-8") as fr:
        for line in fr:
            if not line:
                continue
            parts = line.strip().split("\t")
            if len(parts) != 2:
                continue
            e1, e2 = int(parts[0]), int(parts[1])
            alignments.append((e1, e2))
    if not alignments:
        raise ValueError("No alignment pairs loaded.")
    return np.array(alignments, dtype=np.int64)


def _append_jsonl(path, obj):
    if not path:
        return
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


class GraphEncoder(nn.Module):
    def __init__(
        self,
        conv_type,
        in_dim,
        out_dim=64,
        hidden_dim=64,
        heads=2,
        dropout=0.1,
        residual=True,
        use_gau_gate: bool = False,
        gate_hidden_dim: int = None,
        use_edge_attr: bool = False,
        edge_attr_dim: int = 32,
        use_time: bool = False,
        time_weight: float = 0.1,
        fusion_type: str = "weighted",  # 新增：特征融合方式 weighted/gated/concat
    ):
        super().__init__()
        self.conv_type = conv_type
        self.residual = residual and (in_dim == out_dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ELU()
        self.use_gau_gate = use_gau_gate
        self.use_edge_attr = use_edge_attr
        # 时序信息融合
        self.use_time = use_time
        self.time_weight = time_weight
        self.fusion_type = fusion_type  # weighted/gated/concat

        if conv_type == "gat":
            # GAT 不支持 edge_attr，如果指定使用边特征则报错
            if use_edge_attr:
                raise ValueError("GATConv does not support edge_attr. Use gatv2 or transformer instead.")
            self.conv = GATConv(
                in_channels=in_dim,
                out_channels=hidden_dim,
                heads=heads,
                concat=False,
                dropout=dropout,
            )
            conv_out_dim = hidden_dim
        elif conv_type == "gatv2":
            self.conv = GATv2Conv(
                in_channels=in_dim,
                out_channels=hidden_dim,
                heads=heads,
                concat=False,
                dropout=dropout,
                edge_dim=edge_attr_dim if use_edge_attr else None,
            )
            conv_out_dim = hidden_dim
        elif conv_type == "transformer":
            self.conv = TransformerConv(
                in_channels=in_dim,
                out_channels=hidden_dim,
                heads=heads,
                concat=False,
                dropout=dropout,
                edge_dim=edge_attr_dim if use_edge_attr else None,
            )
            conv_out_dim = hidden_dim
        elif conv_type == "gated":
            # GatedGraphConv 不支持 edge_attr
            if use_edge_attr:
                raise ValueError("GatedGraphConv does not support edge_attr. Use gatv2 or transformer instead.")
            self.conv = GatedGraphConv(out_channels=hidden_dim, num_layers=1)
            conv_out_dim = hidden_dim
        else:
            raise ValueError(f"Unsupported conv_type: {conv_type}")

        # Qwen-style GAU gating over attention output (optionally concat with x)
        self.gate_act = nn.GELU()
        self.gate_hidden_dim = gate_hidden_dim or hidden_dim
        if self.use_gau_gate:
            # 如果有残差（in_dim == out_dim），则使用 [h_attn, x] 作为 GAU 输入；
            # 否则仅使用 h_attn，避免复杂的维度对齐。
            if self.residual:
                gate_in_dim = conv_out_dim + in_dim
            else:
                gate_in_dim = conv_out_dim
            self.gate_u = nn.Linear(gate_in_dim, self.gate_hidden_dim)
            self.gate_v = nn.Linear(gate_in_dim, self.gate_hidden_dim)
            # 将 GAU 输出映射回 conv_out_dim，方便后续复用 out_proj
            self.gate_out = nn.Linear(self.gate_hidden_dim, conv_out_dim)
        else:
            self.gate_u = None
            self.gate_v = None
            self.gate_out = None

        self.out_proj = nn.Linear(conv_out_dim, out_dim)

        # 时序信息融合相关层（如果启用）
        if self.use_time:
            # Time2Vec编码器
            self.time2vec = Time2Vec(hidden_dim=32)
            # 初始化 Time2Vec 的权重为更小的值，避免数值溢出
            for param in self.time2vec.parameters():
                if param.dim() > 1:
                    nn.init.xavier_uniform_(param, gain=0.1)  # 使用较小的 gain
                else:
                    nn.init.uniform_(param, -0.01, 0.01)  # 偏置使用很小的值
            
            # 时间特征投影层：将Time2Vec输出投影到out_dim
            self.fc_time_0 = nn.Linear(32, 32)
            self.fc_time = nn.Linear(32, out_dim)
            # 初始化投影层权重
            nn.init.xavier_uniform_(self.fc_time_0.weight, gain=0.1)
            nn.init.zeros_(self.fc_time_0.bias)
            nn.init.xavier_uniform_(self.fc_time.weight, gain=0.1)
            nn.init.zeros_(self.fc_time.bias)
            
            # 根据融合方式初始化不同的层
            if self.fusion_type == "gated":
                # 门控融合：使用门控网络动态决定权重
                self.gate_network = nn.Sequential(
                    nn.Linear(out_dim * 2, out_dim),  # [h_struct; h_time] -> gate_hidden
                    nn.Sigmoid()
                )
                nn.init.xavier_uniform_(self.gate_network[0].weight, gain=0.1)
                nn.init.zeros_(self.gate_network[0].bias)
            elif self.fusion_type == "concat":
                # 拼接融合：拼接后通过MLP
                self.fusion_mlp = nn.Sequential(
                    nn.Linear(out_dim * 2, out_dim),  # [h_struct; h_time] -> out_dim
                    nn.ReLU(),
                    nn.Linear(out_dim, out_dim)
                )
                for layer in self.fusion_mlp:
                    if isinstance(layer, nn.Linear):
                        nn.init.xavier_uniform_(layer.weight, gain=0.1)
                        nn.init.zeros_(layer.bias)
        else:
            self.time2vec = None
            self.fc_time_0 = None
            self.fc_time = None
            self.gate_network = None
            self.fusion_mlp = None

    def forward(self, x, edge_index, edge_attr=None, time_emb=None, time_span_index=None):
        # 基础注意力卷积
        if self.use_edge_attr and edge_attr is not None:
            # 如果 edge_attr 是稀疏存储（字典），动态构建完整张量
            if isinstance(edge_attr, dict):
                device = x.device
                num_edges = edge_attr['num_edges']
                rel_emb_dim = edge_attr['rel_emb_dim']
                rel_emb_dict = edge_attr['rel_emb_dict']
                
                # 优化：使用 torch.zeros 在GPU上直接创建，避免CPU-GPU传输
                # 使用更节省显存的方式：先创建，填充后立即使用，避免中间变量
                with torch.cuda.device(device):
                    # 使用与输入 x 相同的精度（如果 x 是半精度，edge_attr 也用半精度）
                    edge_dtype = x.dtype
                    edge_attr_full = torch.zeros(num_edges, rel_emb_dim, dtype=edge_dtype, device=device, pin_memory=False)
                    
                    # 批量填充：一次性处理所有非零关系
                    nonzero_indices = edge_attr['nonzero_indices']  # 已在GPU
                    nonzero_rel_ids = edge_attr['nonzero_rel_ids']  # 已在GPU
                    
                    # 按关系ID分组，批量填充（优化：减少GPU内存碎片）
                    unique_rel_ids = torch.unique(nonzero_rel_ids)
                    for rel_id in unique_rel_ids:
                        rel_id_int = rel_id.item()
                        if rel_id_int in rel_emb_dict:
                            mask = (nonzero_rel_ids == rel_id)
                            indices = nonzero_indices[mask]
                            # 将嵌入移到GPU并填充（使用 inplace 操作减少显存）
                            emb = torch.tensor(rel_emb_dict[rel_id_int], dtype=edge_dtype, device=device)
                            edge_attr_full.index_copy_(0, indices, emb.unsqueeze(0).expand(len(indices), -1))
                    
                    edge_attr = edge_attr_full
            
            h_attn = self.conv(x, edge_index, edge_attr=edge_attr)
            # 如果edge_attr是临时构建的，在conv后可以释放（但PyTorch会自动管理，这里不手动释放）
        else:
            h_attn = self.conv(x, edge_index)

        # Qwen 风格 GAU 门控（简化版）
        if self.use_gau_gate and self.gate_u is not None:
            if self.residual:
                z = torch.cat([h_attn, x], dim=-1)
            else:
                z = h_attn
            u = self.gate_u(z)
            v = self.gate_v(z)
            g = torch.sigmoid(v)
            h = self.gate_act(u) * g
            h = self.gate_out(h)
        else:
            h = h_attn

        h = self.act(h)
        h = self.dropout(h)
        h_struct = self.out_proj(h)  # GNN输出：融合了name和struct的特征
        # 当启用 GAU 并且 residual=True 时，残差信息已经在 GAU 中融合，这里不再额外相加
        if self.residual and (not self.use_gau_gate):
            h_struct = h_struct + x
        
        # 时序信息融合
        if self.use_time and time_emb is not None and self.time2vec is not None:
            # 数值稳定性检查：确保输入不包含 NaN 或 Inf
            if torch.isnan(h_struct).any() or torch.isinf(h_struct).any():
                print("[警告] h_struct 包含 NaN 或 Inf，跳过时序融合")
                return h_struct
            
            # 处理时间嵌入：使用Time2Vec编码
            time_span_feature = self.time2vec(time_span_index)  # [time_span, 32]
            
            # 检查 Time2Vec 输出
            if torch.isnan(time_span_feature).any() or torch.isinf(time_span_feature).any():
                print("[警告] time_span_feature 包含 NaN 或 Inf，跳过时序融合")
                return h_struct
            
            # 限制 time_span_feature 的值范围，避免数值溢出
            time_span_feature = torch.clamp(time_span_feature, min=-10.0, max=10.0)
            
            # 检查时间嵌入矩阵
            if torch.isnan(time_emb).any() or torch.isinf(time_emb).any():
                print("[警告] time_emb 包含 NaN 或 Inf，跳过时序融合")
                return h_struct
            
            time_span = time_span_index.size(0)
            # 使用更安全的计算方式：限制输入值范围，避免矩阵乘法溢出
            # 时间嵌入通常是非负的（0-10范围），归一化到 [0, 1] 范围
            time_emb_max = time_emb.max().item()
            time_emb_min = time_emb.min().item()
            if time_emb_max > time_emb_min:
                # 归一化到 [0, 1]
                time_emb_normalized = (time_emb - time_emb_min) / (time_emb_max - time_emb_min + 1e-8)
            else:
                time_emb_normalized = time_emb
            # 进一步限制到合理范围，避免数值溢出
            time_emb_clamped = torch.clamp(time_emb_normalized, min=0.0, max=1.0)
            
            # 分块计算矩阵乘法，避免一次性计算导致溢出
            # 使用更安全的计算：先归一化，再计算，最后再归一化
            try:
                # 方法1：直接矩阵乘法（如果维度合理）
                if time_emb_clamped.size(0) * time_span_feature.size(1) < 1e6:
                    ent_time_feature = torch.mm(time_emb_clamped, time_span_feature) / time_span  # [num_nodes, 32]
                else:
                    # 方法2：分块计算（对于大矩阵）
                    chunk_size = 1000
                    ent_time_feature_list = []
                    for i in range(0, time_emb_clamped.size(0), chunk_size):
                        chunk = time_emb_clamped[i:i+chunk_size]
                        chunk_result = torch.mm(chunk, time_span_feature) / time_span
                        ent_time_feature_list.append(chunk_result)
                    ent_time_feature = torch.cat(ent_time_feature_list, dim=0)
                
                # 限制结果范围，避免后续计算溢出
                ent_time_feature = torch.clamp(ent_time_feature, min=-10.0, max=10.0)
            except RuntimeError as e:
                print(f"[错误] 矩阵乘法失败: {e}，跳过时序融合")
                return h_struct
            
            # 检查中间结果
            if torch.isnan(ent_time_feature).any() or torch.isinf(ent_time_feature).any():
                print("[警告] ent_time_feature 计算后包含 NaN 或 Inf，跳过时序融合")
                # 打印调试信息
                print(f"  - time_emb 统计: min={time_emb.min().item():.4f}, max={time_emb.max().item():.4f}, mean={time_emb.mean().item():.4f}")
                print(f"  - time_span_feature 统计: min={time_span_feature.min().item():.4f}, max={time_span_feature.max().item():.4f}, mean={time_span_feature.mean().item():.4f}")
                return h_struct
            
            # 应用激活函数和投影
            ent_time_feature = self.fc_time_0(ent_time_feature)
            ent_time_feature = torch.clamp(ent_time_feature, min=-10.0, max=10.0)  # 限制中间值范围
            ent_time_feature = self.fc_time(ent_time_feature)  # [num_nodes, out_dim]
            
            # 检查最终时间特征
            if torch.isnan(ent_time_feature).any() or torch.isinf(ent_time_feature).any():
                print("[警告] ent_time_feature 最终结果包含 NaN 或 Inf，跳过时序融合")
                return h_struct
            
            # 根据融合方式选择不同的融合策略
            if self.fusion_type == "weighted":
                # 加权融合：final_output = (1 - time_weight) * struct_output + time_weight * time_feature
                time_weight = torch.clamp(torch.tensor(self.time_weight, device=h_struct.device), min=0.0, max=1.0)
                h_final = (1 - time_weight) * h_struct + time_weight * ent_time_feature
            elif self.fusion_type == "gated":
                # 门控融合：使用门控网络动态决定权重
                # 拼接两个特征
                h_concat = torch.cat([h_struct, ent_time_feature], dim=-1)  # [num_nodes, out_dim*2]
                # 计算门控权重
                gate = self.gate_network(h_concat)  # [num_nodes, out_dim]
                # 门控融合：gate * h_struct + (1 - gate) * ent_time_feature
                h_final = gate * h_struct + (1 - gate) * ent_time_feature
            elif self.fusion_type == "concat":
                # 拼接融合：拼接后通过MLP
                h_concat = torch.cat([h_struct, ent_time_feature], dim=-1)  # [num_nodes, out_dim*2]
                h_final = self.fusion_mlp(h_concat)  # [num_nodes, out_dim]
            else:
                # 默认使用加权融合
                time_weight = torch.clamp(torch.tensor(self.time_weight, device=h_struct.device), min=0.0, max=1.0)
                h_final = (1 - time_weight) * h_struct + time_weight * ent_time_feature
            
            # 最终检查
            if torch.isnan(h_final).any() or torch.isinf(h_final).any():
                print("[警告] h_final 包含 NaN 或 Inf，返回 h_struct")
                return h_struct
            
            return h_final
        else:
            return h_struct


def l1_distance(ll, rr):
    """L1距离（用于triplet loss）"""
    return torch.sum(torch.abs(ll - rr), dim=-1)


def triplet_loss(l, r, fl, fr, gamma=1.0):
    """
    Triplet loss（参考 main_SimpleHHEA.py）
    
    Args:
        l: 左实体特征 [batch_size, emb_dim]
        r: 右实体特征 [batch_size, emb_dim]
        fl: 左实体负样本特征 [batch_size, emb_dim]
        fr: 右实体负样本特征 [batch_size, emb_dim]
        gamma: margin参数（默认1.0）
    
    Returns:
        loss: Triplet损失值
    """
    batch_size = l.size(0)
    
    # 数值稳定性检查
    if torch.isnan(l).any() or torch.isinf(l).any():
        raise ValueError(f"输入 l 包含 NaN 或 Inf")
    if torch.isnan(r).any() or torch.isinf(r).any():
        raise ValueError(f"输入 r 包含 NaN 或 Inf")
    
    # 计算损失：max(0, gamma + d(l, r) - d(l, fr)) + max(0, gamma + d(l, r) - d(fl, r))
    loss = torch.sum(nn.ReLU()(gamma + l1_distance(l, r) - l1_distance(l, fr)) + 
                     nn.ReLU()(gamma + l1_distance(l, r) - l1_distance(fl, r))) / batch_size
    
    if torch.isnan(loss) or torch.isinf(loss):
        raise ValueError(f"Triplet loss 为 NaN 或 Inf: {loss.item()}")
    
    return loss


def soft_infonce_loss(l, r, tau=0.07, prior_sim=None, soft_weight_alpha=1.3, soft_weight_beta=0.7):
    """
    Soft-InfoNCE损失（参考 main_SimpleHHEA.py，简化版：只支持standard模式）
    
    Args:
        l: 左实体特征 [batch_size, emb_dim]
        r: 右实体特征 [batch_size, emb_dim]
        tau: 温度参数
        prior_sim: 先验相似度矩阵 [batch_size, batch_size]，如果为None则退化为标准InfoNCE
        soft_weight_alpha: 权重计算超参数α（默认1.3）
        soft_weight_beta: 权重计算超参数β（默认0.7）
    
    Returns:
        loss: Soft-InfoNCE损失值
    """
    batch_size = l.size(0)
    
    # 数值稳定性检查
    if torch.isnan(l).any() or torch.isinf(l).any():
        raise ValueError(f"输入 l 包含 NaN 或 Inf")
    if torch.isnan(r).any() or torch.isinf(r).any():
        raise ValueError(f"输入 r 包含 NaN 或 Inf")
    
    # L2归一化
    l = torch.nn.functional.normalize(l, p=2, dim=1, eps=1e-8)
    r = torch.nn.functional.normalize(r, p=2, dim=1, eps=1e-8)
    
    # 计算相似度矩阵
    tau = max(tau, 1e-8)
    sim_matrix = torch.mm(l, r.t()) / tau
    sim_matrix = torch.clamp(sim_matrix, min=-50.0, max=50.0)
    
    labels = torch.arange(batch_size, device=l.device)
    
    if prior_sim is not None:
        # Soft-InfoNCE: 使用先验相似度作为权重
        mask = torch.eye(batch_size, device=l.device, dtype=torch.bool)
        alpha = soft_weight_alpha
        beta = soft_weight_beta
        N = batch_size
        
        # 1. 将先验相似度归一化到[0,1]范围
        prior_sim_min = prior_sim.min(dim=1, keepdim=True)[0]
        prior_sim_max = prior_sim.max(dim=1, keepdim=True)[0]
        prior_sim_range = torch.clamp(prior_sim_max - prior_sim_min, min=1e-8)
        prior_sim_normalized = (prior_sim - prior_sim_min) / prior_sim_range
        
        # 2. 对每个查询，归一化负例相似度使其和为1
        prior_sim_neg = prior_sim_normalized.clone()
        prior_sim_neg[mask] = 0
        neg_sum = torch.clamp(prior_sim_neg.sum(dim=1, keepdim=True), min=1e-8)
        prior_sim_neg_normalized = prior_sim_neg / neg_sum
        
        # 3. 计算权重：w_{ij} = (β - α * sim_{ij}) / (β - α/(N-1))
        numerator = beta - alpha * prior_sim_neg_normalized
        denominator = beta - alpha / (N - 1)
        weights = numerator / denominator
        weights = weights * (~mask).float() + mask.float()
        
        # l->r方向
        pos_sim_l2r = torch.diag(sim_matrix)
        exp_sim_l2r = torch.exp(sim_matrix)
        pos_exp_l2r = torch.diag(exp_sim_l2r)
        weighted_exp_sim_l2r = weights * exp_sim_l2r
        neg_weighted_sum_l2r = torch.sum(weighted_exp_sim_l2r * (1 - mask.float()), dim=1)
        denominator_l2r = pos_exp_l2r + neg_weighted_sum_l2r
        loss_l2r = -pos_sim_l2r + torch.log(denominator_l2r + 1e-8)
        loss_l2r = torch.mean(loss_l2r)
        
        # r->l方向
        pos_sim_r2l = torch.diag(sim_matrix.t())
        exp_sim_r2l = torch.exp(sim_matrix.t())
        pos_exp_r2l = torch.diag(exp_sim_r2l)
        weighted_exp_sim_r2l = weights.t() * exp_sim_r2l
        neg_weighted_sum_r2l = torch.sum(weighted_exp_sim_r2l * (1 - mask.float()), dim=1)
        denominator_r2l = pos_exp_r2l + neg_weighted_sum_r2l
        loss_r2l = -pos_sim_r2l + torch.log(denominator_r2l + 1e-8)
        loss_r2l = torch.mean(loss_r2l)
        
        return (loss_l2r + loss_r2l) / 2
    else:
        # 如果没有提供先验相似度，退化为标准InfoNCE
        return infonce_loss(l, r, tau)


def infonce_loss(l, r, tau=0.07):
    batch_size = l.size(0)
    
    # 数值稳定性检查：确保输入不包含 NaN 或 Inf
    if torch.isnan(l).any() or torch.isinf(l).any():
        raise ValueError(f"输入 l 包含 NaN 或 Inf: NaN={torch.isnan(l).sum().item()}, Inf={torch.isinf(l).sum().item()}")
    if torch.isnan(r).any() or torch.isinf(r).any():
        raise ValueError(f"输入 r 包含 NaN 或 Inf: NaN={torch.isnan(r).sum().item()}, Inf={torch.isinf(r).sum().item()}")
    
    # 限制输入值范围，避免数值溢出
    l = torch.clamp(l, min=-10.0, max=10.0)
    r = torch.clamp(r, min=-10.0, max=10.0)
    
    # 确保 tau 不为零且为正数
    tau = max(tau, 1e-8)
    
    l = torch.nn.functional.normalize(l, p=2, dim=1, eps=1e-8)
    r = torch.nn.functional.normalize(r, p=2, dim=1, eps=1e-8)
    
    # 检查归一化后的结果
    if torch.isnan(l).any() or torch.isinf(l).any():
        raise ValueError(f"归一化后 l 包含 NaN 或 Inf")
    if torch.isnan(r).any() or torch.isinf(r).any():
        raise ValueError(f"归一化后 r 包含 NaN 或 Inf")
    
    sim = torch.mm(l, r.t()) / tau
    
    # 限制相似度矩阵的值范围，避免数值溢出
    sim = torch.clamp(sim, min=-50.0, max=50.0)
    
    labels = torch.arange(batch_size, device=l.device)
    loss_l2r = torch.nn.functional.cross_entropy(sim, labels)
    loss_r2l = torch.nn.functional.cross_entropy(sim.t(), labels)
    
    # 检查 loss 是否为 NaN 或 Inf
    if torch.isnan(loss_l2r) or torch.isinf(loss_l2r):
        raise ValueError(f"loss_l2r 为 NaN 或 Inf: {loss_l2r.item()}")
    if torch.isnan(loss_r2l) or torch.isinf(loss_r2l):
        raise ValueError(f"loss_r2l 为 NaN 或 Inf: {loss_r2l.item()}")
    
    final_loss = (loss_l2r + loss_r2l) / 2
    
    if torch.isnan(final_loss) or torch.isinf(final_loss):
        raise ValueError(f"最终 loss 为 NaN 或 Inf: {final_loss.item()}")
    
    return final_loss


def evaluate(model, x, edge_index, dev_pairs, device, hit_k=[1, 5, 10], 
             eval_languages=None, data_dir=None, name_model=None, original_x=None, edge_attr=None, use_amp=False, remove_url_prefix=False, candidate_mode="restricted", num_ent_kg1=None, csls=10, num_threads=1,
             use_time=False, ent_time_emb_tensor=None, time_span_index=None, name_emb_dim=64, add_noise=False, noise_ratio=0.3):
    """
    评估函数，支持多语言评估，使用 CSLS 相似度（与 main_SimpleHHEA.py 保持一致）
    
    Args:
        model: 训练好的模型
        x: 当前输入特征（名称嵌入）
        edge_index: 边索引
        dev_pairs: 验证对齐对
        device: 设备
        hit_k: Hits@k 列表
        eval_languages: 评估语言列表，如["en"], ["zh"], ["ko"], 或["en","zh","ko"]表示all
                        注意：all模式会对同一批对齐对用不同语言分别评估，测试不同语言的效果
        data_dir: 数据目录（用于加载多语言嵌入）
        name_model: 名称模型标签（与process_name_embedding.py一致）
        original_x: 原始输入特征（用于恢复）
        candidate_mode: 候选集模式（与 main_SimpleHHEA.py 一致）
            - "restricted": 受限候选集（与论文一致，只在对齐对中的实体中评估，候选集大小 = 对齐对数量）
            - "full": 完整候选集（在所有 KG2 实体中评估，更严格，候选集大小 = 所有 KG2 实体数量）
        num_ent_kg1: KG1 实体数量（仅在 candidate_mode="full" 时需要）
        csls: CSLS k值（默认10，与 main_SimpleHHEA.py 一致）
        num_threads: 评估时使用的线程数（默认1）
    """
    if eval_languages is None:
        eval_languages = ["en"]
    
    # 保存原始输入
    if original_x is None:
        original_x = x.clone()
    
    # 如果只有一种语言，直接评估
    if len(eval_languages) == 1:
        language = eval_languages[0]
        # 增量更新名称嵌入
        if data_dir is not None and language:
            try:
                # 获取name_emb_dim（从args或默认64）
                name_emb_dim = getattr(original_x, 'name_emb_dim', 64) if hasattr(original_x, 'name_emb_dim') else 64
                new_name_emb = load_name_embeddings(
                    data_dir, dim=name_emb_dim, model_name=name_model, language=language, remove_url_prefix=remove_url_prefix,
                    add_noise=add_noise, noise_ratio=noise_ratio, use_whitened_emb=getattr(args, 'use_whitened_emb', True)
                )
                x = torch.tensor(new_name_emb, dtype=torch.float32, device=device)
                print(f"[评估] 已加载{language}语言嵌入，开始评估...")
            except Exception as e:
                print(f"[评估警告] 加载{language}语言嵌入失败: {e}，使用训练时的原始嵌入进行评估")
                x = original_x
        
        model.eval()
        with torch.no_grad():
            # 如果使用混合精度，评估时也需要使用autocast，并且确保edge_attr类型匹配
            if use_amp:
                # 如果edge_attr是FP16，需要转换为FP32（评估时通常用FP32更稳定）
                if edge_attr is not None and isinstance(edge_attr, torch.Tensor) and edge_attr.dtype == torch.float16:
                    edge_attr_eval = edge_attr.float()
                else:
                    edge_attr_eval = edge_attr
                with torch.cuda.amp.autocast():
                    # 确保时间嵌入在GPU上
                    if use_time and ent_time_emb_tensor is not None:
                        if not ent_time_emb_tensor.is_cuda:
                            ent_time_emb_tensor = ent_time_emb_tensor.to(device)
                    z = model(x, edge_index, edge_attr=edge_attr_eval, 
                             time_emb=ent_time_emb_tensor if use_time else None,
                             time_span_index=time_span_index if use_time else None)
            else:
                # 如果edge_attr是FP16但模型不是混合精度，转换为FP32
                if edge_attr is not None and isinstance(edge_attr, torch.Tensor) and edge_attr.dtype == torch.float16:
                    edge_attr = edge_attr.float()
                z = model(x, edge_index, edge_attr=edge_attr,
                         time_emb=ent_time_emb_tensor if use_time else None,
                         time_span_index=time_span_index if use_time else None)
            z = torch.nn.functional.normalize(z, p=2, dim=1).cpu().numpy()
            
            if candidate_mode == "restricted":
                # 受限候选集评估（与论文一致，使用 CSLS）
                L = z[dev_pairs[:, 0]]
                R = z[dev_pairs[:, 1]]
                print(f"[评估] 候选集模式: restricted (受限候选集，{len(R)} 个 KG2 实体，使用 CSLS k={csls})")
                # 使用 CSLS 评估（与 main_SimpleHHEA.py 保持一致）
                t_prec_set, acc, mrr = eval_alignment_by_sim_mat(L, R, hit_k, num_threads, csls, accurate=True)
                acc = [round(n, 3) for n in acc]  # 转换为百分比格式（与原有格式一致）
                mrr = round(float(mrr), 3)
            elif candidate_mode == "full":
                # 完整候选集评估（在所有 KG2 实体中评估，使用 CSLS）
                if num_ent_kg1 is None:
                    raise ValueError("使用 candidate_mode='full' 时必须提供 num_ent_kg1 参数")
                
                # 提取 KG1 测试实体嵌入
                L = z[dev_pairs[:, 0]]  # [N, dim]
                
                # 提取所有 KG2 实体嵌入
                R = z[num_ent_kg1:]  # [M, dim]，M 是所有 KG2 实体数量
                
                # 调整 dev_pairs 中的 KG2 索引为相对于 KG2 的索引
                adjusted_ref_indices = dev_pairs[:, 1] - num_ent_kg1  # [N]
                
                print(f"[评估] 候选集模式: full (完整候选集，{len(R)} 个 KG2 实体，使用 CSLS k={csls})")
                
                # 使用 CSLS 计算相似度矩阵
                from CSLS_ import sim_handler
                sim = sim_handler(L, R, csls, num_threads)  # [N, M]，使用 CSLS
                
                # 手动计算排名（因为需要调整 ref 索引）
                ref_num = len(dev_pairs)
                t_num = [0 for k in hit_k]
                t_mean = 0
                t_mrr = 0
                
                ranks = np.argsort(-sim, axis=1)
                for i in range(ref_num):
                    ref = adjusted_ref_indices[i]  # 参考实体在 KG2 中的相对索引
                    rank = ranks[i]
                    rank_index = np.where(rank == ref)[0]
                    if len(rank_index) > 0:
                        rank_index = rank_index[0]
                        t_mean += (rank_index + 1)
                        t_mrr += 1.0 / (rank_index + 1)
                        for j in range(len(hit_k)):
                            if rank_index < hit_k[j]:
                                t_num[j] += 1
                
                acc = [round(float(t_num[j]) / ref_num * 100, 2) if ref_num > 0 else 0.0 for j in range(len(hit_k))]
                t_mean /= ref_num if ref_num > 0 else 1.0
                mrr = t_mrr / ref_num if ref_num > 0 else 0.0
                print(f"accurate results: hits@{hit_k} = {acc}, mr = {t_mean:.3f}, mrr = {mrr:.3f}")
            else:
                raise ValueError(f"不支持的 candidate_mode: {candidate_mode}，可选: restricted, full")
        return acc, round(float(mrr), 3)
    else:
        # all模式：对每个对齐对用三种语言分别评估，测试不同语言嵌入的效果
        # 注意：这是为了测试不同语言的效果，不是重复评估
        results = {}
        all_acc = []
        all_mrr = []
        
        for language in eval_languages:
            # 增量更新名称嵌入
            if data_dir is not None:
                try:
                    new_name_emb = load_name_embeddings(
                        data_dir, dim=name_emb_dim, model_name=name_model, language=language, remove_url_prefix=remove_url_prefix,
                        add_noise=add_noise, noise_ratio=noise_ratio
                    )
                    x_lang = torch.tensor(new_name_emb, dtype=torch.float32, device=device)
                    print(f"[评估-{language}] 已加载{language}语言嵌入")
                except Exception as e:
                    print(f"[评估-{language}警告] 加载{language}语言嵌入失败: {e}，跳过该语言")
                    continue
            else:
                x_lang = original_x
            
            model.eval()
            with torch.no_grad():
                # 确保时间嵌入在GPU上（如果启用）
                eval_time_emb = None
                if use_time and ent_time_emb_tensor is not None:
                    if not ent_time_emb_tensor.is_cuda:
                        eval_time_emb = ent_time_emb_tensor.to(device)
                    else:
                        eval_time_emb = ent_time_emb_tensor
                
                # 如果使用混合精度，评估时也需要使用autocast
                if use_amp:
                    # 如果edge_attr是FP16，需要转换为FP32（评估时通常用FP32更稳定）
                    if edge_attr is not None and isinstance(edge_attr, torch.Tensor) and edge_attr.dtype == torch.float16:
                        edge_attr_eval = edge_attr.float()
                    else:
                        edge_attr_eval = edge_attr
                    with torch.cuda.amp.autocast():
                        z = model(x_lang, edge_index, edge_attr=edge_attr_eval,
                             time_emb=eval_time_emb,
                             time_span_index=time_span_index if use_time else None)
                else:
                    # 如果edge_attr是FP16但模型不是混合精度，转换为FP32
                    if edge_attr is not None and isinstance(edge_attr, torch.Tensor) and edge_attr.dtype == torch.float16:
                        edge_attr = edge_attr.float()
                    z = model(x_lang, edge_index, edge_attr=edge_attr,
                             time_emb=eval_time_emb,
                             time_span_index=time_span_index if use_time else None)
                z = torch.nn.functional.normalize(z, p=2, dim=1).cpu().numpy()
                L = z[dev_pairs[:, 0]]
                R = z[dev_pairs[:, 1]]
                # 使用 CSLS 评估（与 main_SimpleHHEA.py 保持一致）
                t_prec_set, acc, mrr = eval_alignment_by_sim_mat(L, R, hit_k, num_threads, csls, accurate=True)
                acc = [round(n, 3) for n in acc]  # 转换为百分比格式（与原有格式一致）
                mrr = round(float(mrr), 3)
                
                results[language] = {"acc": acc, "mrr": mrr}
                all_acc.append(acc)
                all_mrr.append(mrr)
                print(f"[评估-{language}] hits@{hit_k} = {acc}, mrr = {mrr:.3f}")
        
        # 计算平均结果（所有语言的准确率平均值）
        if len(all_acc) > 0:
            avg_acc = [round(sum(acc[i] for acc in all_acc) / len(all_acc), 3) for i in range(len(hit_k))]
            avg_mrr = round(sum(all_mrr) / len(all_mrr), 3)
            print(f"[评估-平均] hits@{hit_k} = {avg_acc}, mrr = {avg_mrr:.3f} (基于{len(all_acc)}种语言的平均值)")
            return avg_acc, avg_mrr
        else:
            # 如果所有语言都加载失败，使用原始嵌入评估
            model.eval()
            with torch.no_grad():
                # 如果使用混合精度，评估时也需要使用autocast
                if use_amp:
                    if edge_attr is not None and isinstance(edge_attr, torch.Tensor) and edge_attr.dtype == torch.float16:
                        edge_attr_eval = edge_attr.float()
                    else:
                        edge_attr_eval = edge_attr
                    with torch.cuda.amp.autocast():
                        # 确保时间嵌入在GPU上（如果启用）
                        eval_time_emb_fallback = None
                        if use_time and ent_time_emb_tensor is not None:
                            if not ent_time_emb_tensor.is_cuda:
                                eval_time_emb_fallback = ent_time_emb_tensor.to(device)
                            else:
                                eval_time_emb_fallback = ent_time_emb_tensor
                        z = model(original_x, edge_index, edge_attr=edge_attr_eval,
                                 time_emb=eval_time_emb_fallback if use_time else None,
                                 time_span_index=time_span_index if use_time else None)
                else:
                    if edge_attr is not None and isinstance(edge_attr, torch.Tensor) and edge_attr.dtype == torch.float16:
                        edge_attr = edge_attr.float()
                    # 确保时间嵌入在GPU上（如果启用）
                    eval_time_emb_fallback = None
                    if use_time and ent_time_emb_tensor is not None:
                        if not ent_time_emb_tensor.is_cuda:
                            eval_time_emb_fallback = ent_time_emb_tensor.to(device)
                        else:
                            eval_time_emb_fallback = ent_time_emb_tensor
                    z = model(original_x, edge_index, edge_attr=edge_attr,
                             time_emb=eval_time_emb_fallback if use_time else None,
                             time_span_index=time_span_index if use_time else None)
                z = torch.nn.functional.normalize(z, p=2, dim=1).cpu().numpy()
                
                if candidate_mode == "restricted":
                    # 受限候选集评估（与论文一致，使用 CSLS）
                    L = z[dev_pairs[:, 0]]
                    R = z[dev_pairs[:, 1]]
                    # 使用 CSLS 评估（与 main_SimpleHHEA.py 保持一致）
                    t_prec_set, acc, mrr = eval_alignment_by_sim_mat(L, R, hit_k, num_threads, csls, accurate=True)
                    acc = [round(n, 3) for n in acc]  # 转换为百分比格式（与原有格式一致）
                    mrr = round(float(mrr), 3)
                elif candidate_mode == "full":
                    # 完整候选集评估（在所有 KG2 实体中评估，使用 CSLS）
                    if num_ent_kg1 is None:
                        raise ValueError("使用 candidate_mode='full' 时必须提供 num_ent_kg1 参数")
                    
                    # 提取 KG1 测试实体嵌入
                    L = z[dev_pairs[:, 0]]  # [N, dim]
                    
                    # 提取所有 KG2 实体嵌入
                    R = z[num_ent_kg1:]  # [M, dim]
                    
                    # 调整 dev_pairs 中的 KG2 索引为相对于 KG2 的索引
                    adjusted_ref_indices = dev_pairs[:, 1] - num_ent_kg1  # [N]
                    
                    # 使用 CSLS 计算相似度矩阵
                    from CSLS_ import sim_handler
                    sim = sim_handler(L, R, csls, num_threads)  # [N, M]，使用 CSLS
                    
                    ref_num = len(dev_pairs)
                    t_num = [0 for k in hit_k]
                    t_mean = 0
                    t_mrr = 0
                    
                    ranks = np.argsort(-sim, axis=1)
                    for i in range(ref_num):
                        ref = adjusted_ref_indices[i]
                        rank = ranks[i]
                        rank_index = np.where(rank == ref)[0]
                        if len(rank_index) > 0:
                            rank_index = rank_index[0]
                            t_mean += (rank_index + 1)
                            t_mrr += 1.0 / (rank_index + 1)
                            for j in range(len(hit_k)):
                                if rank_index < hit_k[j]:
                                    t_num[j] += 1
                    
                    acc = [round(float(t_num[j]) / ref_num * 100, 2) if ref_num > 0 else 0.0 for j in range(len(hit_k))]
                    t_mean /= ref_num if ref_num > 0 else 1.0
                    mrr = t_mrr / ref_num if ref_num > 0 else 0.0
                else:
                    raise ValueError(f"不支持的 candidate_mode: {candidate_mode}，可选: restricted, full")
            return acc, round(float(mrr), 3)


def train_loop(args):
    data_dir = os.path.join("data", args.data)
    triples_1 = os.path.join(data_dir, "triples_1")
    triples_2 = os.path.join(data_dir, "triples_2")
    sup_pairs = os.path.join(data_dir, "sup_pairs")
    ref_pairs = os.path.join(data_dir, "ref_pairs")
    
    # 生成带完整训练配置的输出文件名（包含关键训练参数，避免不同配置覆盖）
    model_tag = _safe_model_tag(args.name_model) if args.name_model else "default"
    lang_suffix = f"_{args.name_language}" if args.name_language and args.name_language != "en" else ""
    
    # 构建训练配置标识（关键参数）
    config_parts = [
        f"conv{args.conv_type}",
        f"hop{args.neighbor_hops}",
        f"heads{args.heads}",
        f"hdim{args.hidden_dim}",
        f"do{args.dropout:.1f}".replace(".", "p"),  # 0.1 -> 0p1
    ]
    if args.self_loop:
        config_parts.append("selfloop")
    if getattr(args, "use_directed", False):
        config_parts.append("directed")
    if getattr(args, "use_edge_attr", False):
        config_parts.append("edge")
    if getattr(args, "remove_url_prefix", False):
        config_parts.append("noprefix")
    
    config_tag = "_".join(config_parts)
    out_path = os.path.join(data_dir, f"semantic_struct_emb_{model_tag}{lang_suffix}_{config_tag}.txt")

    loss_log_path = os.getenv("GAT_TRAIN_LOSS_JSONL", "")
    metrics_log_path = os.getenv("GAT_TRAIN_METRICS_JSONL", "")
    raw_log_path = os.getenv("GAT_TRAIN_LOG", "")

    # 解析评估语言参数
    eval_languages = getattr(args, 'eval_languages', 'en')
    if eval_languages.lower() == "all":
        eval_languages_list = ["en", "zh", "ko"]
    else:
        eval_languages_list = [lang.strip() for lang in eval_languages.split(",")]
    args.eval_languages_list = eval_languages_list

    # 名称向量：支持根据 --name_model / --name_language 选择不同模型生成的名称嵌入
    if args.name_model is None:
        raise ValueError("必须指定 --name_model 参数，用于加载对应模型的名称嵌入。"
                         "请使用与 process_name_embedding.py 的 --model 一致的模型名称。")
    remove_url_prefix = getattr(args, 'remove_url_prefix', True)
    name_emb_dim = getattr(args, 'name_emb_dim', 64)  # 新增：支持不同维度的名称嵌入
    add_noise = getattr(args, 'add_noise', False)  # 是否添加掩码噪声
    noise_ratio = getattr(args, 'noise_ratio', 0.3)  # 噪声比例
    name_emb = load_name_embeddings(
        data_dir,
        dim=name_emb_dim,
        model_name=args.name_model,
        language=args.name_language,
        remove_url_prefix=remove_url_prefix,
        add_noise=add_noise,
        noise_ratio=noise_ratio,
        use_whitened_emb=getattr(args, 'use_whitened_emb', True),
    )
    node_size, in_dim = name_emb.shape
    
    # 是否使用关系嵌入
    use_edge_attr = getattr(args, "use_edge_attr", False)
    # 是否使用有向图（减少边数和显存占用）
    use_directed = getattr(args, "use_directed", True)
    rel_emb_dict = None
    edge_attr = None
    edge_type = None
    
    if use_edge_attr:
        # 加载关系嵌入
        rel_emb_dim = getattr(args, "edge_attr_dim", 32)
        try:
            rel_emb_dict = load_relation_embeddings(
                data_dir,
                dim=rel_emb_dim,
                model_name=getattr(args, "relation_model", args.name_model),
            )
            # 加载边时保留关系类型
            edge_index, edge_type = load_edges(
                triples_1, triples_2, node_size,
                add_self_loop=args.self_loop,
                neighbor_hops=args.neighbor_hops,
                use_relation=True,
                directed=use_directed
            )
            # 优化策略：如果所有边都有关系（100%），直接预构建完整 edge_attr
            # 如果有很多零向量，使用稀疏存储
            edge_type_np = edge_type.numpy()
            num_edges = len(edge_type_np)
            num_nonzero = np.sum(edge_type_np != -1)
            zero_ratio = 1.0 - (num_nonzero / num_edges)
            print(f"[edge_attr] 总边数: {num_edges}, 非零关系边: {num_nonzero} ({100*num_nonzero/num_edges:.1f}%)")
            
            # 如果零向量比例 < 10%，直接预构建完整张量（避免每次forward重建的开销）
            # 如果零向量比例 >= 10%，使用稀疏存储
            if zero_ratio < 0.1:
                # 直接构建完整 edge_attr（一次性构建，避免每次forward重建）
                print(f"[edge_attr] 零向量比例低({zero_ratio*100:.1f}%)，预构建完整张量")
                edge_attr_list = []
                for rel_id in edge_type_np:
                    if rel_id == -1:
                        edge_attr_list.append(np.zeros(rel_emb_dim, dtype=np.float32))
                    elif rel_id in rel_emb_dict:
                        edge_attr_list.append(rel_emb_dict[rel_id])
                    else:
                        edge_attr_list.append(np.zeros(rel_emb_dim, dtype=np.float32))
                edge_attr = torch.tensor(np.array(edge_attr_list), dtype=torch.float32)
                # 注意：先不移到GPU，在train_loop中统一处理
            else:
                # 使用稀疏存储
                nonzero_mask = edge_type_np != -1
                nonzero_rel_ids = edge_type_np[nonzero_mask]
                nonzero_indices = np.where(nonzero_mask)[0]
                
                used_rel_emb_dict = {}
                for rel_id in np.unique(nonzero_rel_ids):
                    if rel_id in rel_emb_dict:
                        used_rel_emb_dict[rel_id] = rel_emb_dict[rel_id]
                
                edge_attr = {
                    'nonzero_indices': torch.tensor(nonzero_indices, dtype=torch.long),
                    'nonzero_rel_ids': torch.tensor(nonzero_rel_ids, dtype=torch.long),
                    'rel_emb_dict': used_rel_emb_dict,
                    'rel_emb_dim': rel_emb_dim,
                    'num_edges': num_edges,
                }
                print(f"[edge_attr] 使用稀疏存储，节省显存: {num_edges * rel_emb_dim * 4 / 1024**2:.1f}MB -> {len(nonzero_indices) * rel_emb_dim * 4 / 1024**2:.1f}MB")
        except Exception as e:
            print(f"[warn] Failed to load relation embeddings: {e}. Falling back to no edge attributes.")
            use_edge_attr = False
            edge_index = load_edges(triples_1, triples_2, node_size, add_self_loop=args.self_loop, neighbor_hops=args.neighbor_hops, directed=use_directed)
    else:
        edge_index = load_edges(triples_1, triples_2, node_size, add_self_loop=args.self_loop, neighbor_hops=args.neighbor_hops, directed=use_directed)
    
    # 打印边数信息
    num_edges = edge_index.size(1)
    print(f"[graph] 边数: {num_edges:,} ({'有向图' if use_directed else '无向图'})")
    
    # 原始监督对齐对（来自 sup_pairs）
    train_pairs_raw = load_alignments(sup_pairs)
    # 是否仅使用 sup_pairs 本身（与 Simple-HHEA 的 sup_only 对齐）
    if args.sup_only:
        train_pairs = train_pairs_raw
        print(f"[data] use sup_only mode: {len(train_pairs)} supervised pairs (no expansion).")
    else:
        # 按 Simple-HHEA 中 get_train_set 的思路，将 sup_pairs 扩展到与 node_size 规模一致
        num_sup = len(train_pairs_raw)
        negative_ratio = node_size // num_sup + 1
        tiled = np.repeat(np.expand_dims(train_pairs_raw, axis=0), repeats=negative_ratio, axis=0)
        tiled = np.reshape(tiled, newshape=(-1, 2))
        np.random.shuffle(tiled)
        train_pairs = tiled[:node_size]
        print(f"[data] expanded supervised pairs from {num_sup} to {len(train_pairs)} (node_size={node_size}).")
    dev_pairs = load_alignments(ref_pairs) if not args.no_eval else None
    
    # 计算 KG1 实体数量（用于 candidate_mode="full"）
    num_ent_kg1 = None
    candidate_mode = getattr(args, 'candidate_mode', 'restricted')
    if candidate_mode == "full":
        # 从名称嵌入文件获取 KG1 实体数
        model_tag = _safe_model_tag(args.name_model)
        lang_suffix = f"_{args.name_language}" if args.name_language and args.name_language != "en" else ""
        prefix_suffix = "_noprefix" if remove_url_prefix else ""
        name_file_1 = os.path.join(data_dir, f"ent_1_emb_64_{model_tag}{prefix_suffix}{lang_suffix}.txt")
        
        if os.path.exists(name_file_1):
            kg1_name_emb = np.loadtxt(name_file_1)
            num_ent_kg1 = kg1_name_emb.shape[0]
            print(f"[训练] 从嵌入文件获取 KG1 实体数: {num_ent_kg1}")
        else:
            # 如果文件不存在，尝试从对齐对推断
            if len(train_pairs_raw) > 0:
                max_kg1_id = np.max(train_pairs_raw[:, 0])
                num_ent_kg1 = max_kg1_id + 1
                print(f"[训练] 从对齐对推断 KG1 实体数: {num_ent_kg1} (最大KG1 ID: {max_kg1_id})")
            elif dev_pairs is not None and len(dev_pairs) > 0:
                max_kg1_id = np.max(dev_pairs[:, 0])
                num_ent_kg1 = max_kg1_id + 1
                print(f"[训练] 从验证对齐对推断 KG1 实体数: {num_ent_kg1} (最大KG1 ID: {max_kg1_id})")
            else:
                raise ValueError(f"无法确定 KG1 实体数。请确保嵌入文件存在: {name_file_1}")

    device = torch.device(args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu")
    
    # 显存监控
    monitor_mem = getattr(args, "monitor_memory", True)
    def print_memory(msg=""):
        if monitor_mem and torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(device) / 1024**3
            reserved = torch.cuda.memory_reserved(device) / 1024**3
            max_allocated = torch.cuda.max_memory_allocated(device) / 1024**3
            print(f"[显存] {msg} allocated: {allocated:.2f}GB, reserved: {reserved:.2f}GB, max: {max_allocated:.2f}GB")
    
    print_memory("初始化前")
    
    # 优化：如果使用混合精度，节点特征也可以使用半精度
    use_amp = getattr(args, "use_amp", True)
    x_dtype = torch.float16 if use_amp else torch.float32
    x = torch.tensor(name_emb, dtype=x_dtype, device=device)
    edge_index = edge_index.to(device)
    print_memory("加载节点和边后")
    
    # edge_attr 处理：如果是完整张量，移到GPU；如果是稀疏存储，保持字典格式
    if edge_attr is not None:
        if isinstance(edge_attr, dict):
            # 稀疏存储：将索引移到GPU，嵌入字典保持在CPU（按需使用）
            edge_attr['nonzero_indices'] = edge_attr['nonzero_indices'].to(device)
            edge_attr['nonzero_rel_ids'] = edge_attr['nonzero_rel_ids'].to(device)
            print_memory("加载稀疏edge_attr后")
        else:
            # 完整张量：移到GPU，如果使用混合精度则转换为半精度
            print(f"[edge_attr] 预构建完整张量，大小: {edge_attr.shape}, 约 {edge_attr.numel() * 4 / 1024**2:.1f}MB")
            if use_amp:
                # 使用半精度可以节省一半显存
                edge_attr = edge_attr.to(device, dtype=torch.float16, non_blocking=True)
                print(f"[edge_attr] 转换为FP16，显存占用: {edge_attr.numel() * 2 / 1024**2:.1f}MB")
            else:
                edge_attr = edge_attr.to(device, non_blocking=True)
            print_memory("加载完整edge_attr后")
            # 清理CPU内存
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                print_memory("清理缓存后")
    
    edge_attr_dim = getattr(args, "edge_attr_dim", 32) if use_edge_attr else None
    
    # 时序信息融合
    use_time = getattr(args, "use_time", False)
    time_weight = getattr(args, "time_weight", 0.1) if use_time else 0.0
    
    # 检查时序模块是否可用
    if use_time and not TIME_MODULES_AVAILABLE:
        raise ImportError(
            "使用时序信息融合需要 model.py 和 utils.py 中的 Time2Vec 和 load_ent_time_matrix。"
            "请确保这些文件在 Simple-HHEA 目录中。"
        )
    
    # 加载时间嵌入矩阵（如果启用）
    ent_time_emb = None
    time_span_index = None
    ent_time_emb_tensor = None
    if use_time:
        try:
            ent_time_emb = load_ent_time_matrix(data_dir)
            print(f"[时序信息] 已加载时间嵌入矩阵，形状: {ent_time_emb.shape}")
            
            # 数值检查：确保时间嵌入不包含 NaN 或 Inf
            if np.isnan(ent_time_emb).any():
                nan_count = np.isnan(ent_time_emb).sum()
                print(f"[时序信息警告] 时间嵌入矩阵包含 {nan_count} 个 NaN，将用 0 填充")
                ent_time_emb = np.nan_to_num(ent_time_emb, nan=0.0)
            
            if np.isinf(ent_time_emb).any():
                inf_count = np.isinf(ent_time_emb).sum()
                print(f"[时序信息警告] 时间嵌入矩阵包含 {inf_count} 个 Inf，将用 0 填充")
                ent_time_emb = np.nan_to_num(ent_time_emb, nan=0.0, posinf=0.0, neginf=0.0)
            
            # 限制时间嵌入的值范围，避免数值溢出
            ent_time_emb = np.clip(ent_time_emb, -10.0, 10.0)
            
            # 创建时间跨度索引（用于Time2Vec）
            time_span = 1 + 27 * 13  # 与Simple-HHEA一致
            time_span_index = torch.arange(time_span, dtype=torch.float32, device=device).unsqueeze(1)
            
            # 将时间嵌入转换为张量（延迟移到GPU，在需要时再移）
            ent_time_emb_tensor = torch.from_numpy(ent_time_emb).float()  # 先保持在CPU
            
            # 再次检查张量
            if torch.isnan(ent_time_emb_tensor).any():
                print(f"[时序信息警告] 转换后的时间嵌入张量包含 NaN，将用 0 填充")
                ent_time_emb_tensor = torch.nan_to_num(ent_time_emb_tensor, nan=0.0)
            
            if torch.isinf(ent_time_emb_tensor).any():
                print(f"[时序信息警告] 转换后的时间嵌入张量包含 Inf，将用 0 填充")
                ent_time_emb_tensor = torch.nan_to_num(ent_time_emb_tensor, nan=0.0, posinf=0.0, neginf=0.0)
            
            print(f"[时序信息] 时间跨度: {time_span}, 时间权重: {time_weight}")
            print(f"[时序信息] 时间嵌入统计: min={ent_time_emb_tensor.min().item():.4f}, max={ent_time_emb_tensor.max().item():.4f}, mean={ent_time_emb_tensor.mean().item():.4f}")
        except Exception as e:
            print(f"[时序信息警告] 加载时间嵌入失败: {e}，将禁用时序信息")
            use_time = False
            time_weight = 0.0
    
    fusion_type = getattr(args, 'fusion_type', 'weighted')  # 新增：特征融合方式
    model = GraphEncoder(
        conv_type=args.conv_type,
        in_dim=in_dim,
        out_dim=64,
        hidden_dim=args.hidden_dim,
        heads=args.heads,
        dropout=args.dropout,
        residual=not args.no_residual,
        use_gau_gate=getattr(args, "use_gau_gate", False),
        gate_hidden_dim=getattr(args, "gate_hidden_dim", None),
        use_edge_attr=use_edge_attr,
        edge_attr_dim=edge_attr_dim,
        use_time=use_time,
        time_weight=time_weight,
        fusion_type=fusion_type,  # 新增：传递融合方式
    ).to(device)
    print_memory("加载模型后")
    
    # 混合精度训练（FP16）- 可以显著减少显存占用
    if use_amp:
        scaler = torch.cuda.amp.GradScaler()
        print("[训练] 启用混合精度训练 (FP16)")
    else:
        scaler = None

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    print_memory("创建优化器后")

    batch_size = args.batch_size
    gradient_accumulation_steps = getattr(args, "gradient_accumulation_steps", 1)
    num_pairs = len(train_pairs)
    steps_per_epoch = (num_pairs + batch_size - 1) // batch_size
    print(f"Train pairs: {num_pairs}, batch_size: {batch_size}, steps/epoch: {steps_per_epoch}, gradient_accumulation_steps: {gradient_accumulation_steps}")

    best_mrr = 0
    best_epoch = 0
    best_acc = [0, 0, 0]
    
    # Checkpoint保存相关
    checkpoint_dir = getattr(args, 'checkpoint_dir', None)
    save_checkpoint = getattr(args, 'save_checkpoint', True)
    checkpoint_interval = getattr(args, 'checkpoint_interval', 10)  # 每N个epoch保存一次
    
    if save_checkpoint and checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
        print(f"[Checkpoint] 将保存到: {checkpoint_dir}")
        print(f"[Checkpoint] 保存策略: 最佳模型 + 每{checkpoint_interval}个epoch定期保存")
    
    for epoch in range(args.epochs):
        model.train()
        np.random.shuffle(train_pairs)
        losses = []
        optimizer.zero_grad()
        
        for step in range(steps_per_epoch):
            start = step * batch_size
            end = min((step + 1) * batch_size, num_pairs)
            batch = train_pairs[start:end]
            if len(batch) == 0:
                continue
            l_idx = torch.tensor(batch[:, 0], dtype=torch.long, device=device)
            r_idx = torch.tensor(batch[:, 1], dtype=torch.long, device=device)
            
            # 前向传播
            # 在训练时，定期清理GPU缓存以减少显存碎片
            if step % 10 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # 确保时间嵌入在GPU上（如果启用）
            if use_time and ent_time_emb_tensor is not None:
                if not ent_time_emb_tensor.is_cuda:
                    ent_time_emb_tensor = ent_time_emb_tensor.to(device)
            
            # 获取损失函数类型
            loss_type = getattr(args, 'loss_type', 'infonce')
            
            # 使用混合精度训练
            if use_amp:
                with torch.cuda.amp.autocast():
                    z = model(x, edge_index, edge_attr=edge_attr,
                             time_emb=ent_time_emb_tensor if use_time else None,
                             time_span_index=time_span_index if use_time else None)
                    l_vec = z[l_idx]
                    r_vec = z[r_idx]
                    
                    # 根据损失函数类型计算损失
                    if loss_type == "triplet":
                        # Triplet loss需要负样本：从batch中随机选择负样本
                        batch_size = len(batch)
                        # 为每个样本选择负样本（不能是正样本）
                        fl_idx = torch.randint(0, len(z), (batch_size,), device=device)
                        fr_idx = torch.randint(0, len(z), (batch_size,), device=device)
                        # 确保负样本不是正样本
                        fl_idx = torch.where(fl_idx == l_idx, (fl_idx + 1) % len(z), fl_idx)
                        fr_idx = torch.where(fr_idx == r_idx, (fr_idx + 1) % len(z), fr_idx)
                        fl_vec = z[fl_idx]
                        fr_vec = z[fr_idx]
                        del z
                        gamma = getattr(args, 'gamma', 1.0)
                        loss = triplet_loss(l_vec, r_vec, fl_vec, fr_vec, gamma=gamma)
                    elif loss_type == "soft_infonce":
                        # Soft-InfoNCE需要先验相似度（使用名称嵌入的相似度）
                        del z
                        with torch.no_grad():
                            # 使用名称嵌入计算先验相似度
                            l_name = x[l_idx]
                            r_name = x[r_idx]
                            l_name_norm = torch.nn.functional.normalize(l_name, p=2, dim=1)
                            r_name_norm = torch.nn.functional.normalize(r_name, p=2, dim=1)
                            prior_sim = torch.mm(l_name_norm, r_name_norm.t()).detach()
                        soft_weight_alpha = getattr(args, 'soft_weight_alpha', 1.3)
                        soft_weight_beta = getattr(args, 'soft_weight_beta', 0.7)
                        loss = soft_infonce_loss(l_vec, r_vec, tau=args.tau, 
                                                prior_sim=prior_sim,
                                                soft_weight_alpha=soft_weight_alpha,
                                                soft_weight_beta=soft_weight_beta)
                    else:
                        # 默认使用InfoNCE
                    del z
                    loss = infonce_loss(l_vec, r_vec, tau=args.tau)
                    
                    loss = loss / gradient_accumulation_steps
                
                scaler.scale(loss).backward()
            else:
                z = model(x, edge_index, edge_attr=edge_attr,
                         time_emb=ent_time_emb_tensor if use_time else None,
                         time_span_index=time_span_index if use_time else None)
                l_vec = z[l_idx]
                r_vec = z[r_idx]
                
                # 根据损失函数类型计算损失
                if loss_type == "triplet":
                    # Triplet loss需要负样本
                    batch_size = len(batch)
                    fl_idx = torch.randint(0, len(z), (batch_size,), device=device)
                    fr_idx = torch.randint(0, len(z), (batch_size,), device=device)
                    fl_idx = torch.where(fl_idx == l_idx, (fl_idx + 1) % len(z), fl_idx)
                    fr_idx = torch.where(fr_idx == r_idx, (fr_idx + 1) % len(z), fr_idx)
                    fl_vec = z[fl_idx]
                    fr_vec = z[fr_idx]
                    del z
                    gamma = getattr(args, 'gamma', 1.0)
                    loss = triplet_loss(l_vec, r_vec, fl_vec, fr_vec, gamma=gamma)
                elif loss_type == "soft_infonce":
                    # Soft-InfoNCE需要先验相似度
                    del z
                    with torch.no_grad():
                        l_name = x[l_idx]
                        r_name = x[r_idx]
                        l_name_norm = torch.nn.functional.normalize(l_name, p=2, dim=1)
                        r_name_norm = torch.nn.functional.normalize(r_name, p=2, dim=1)
                        prior_sim = torch.mm(l_name_norm, r_name_norm.t()).detach()
                    soft_weight_alpha = getattr(args, 'soft_weight_alpha', 1.3)
                    soft_weight_beta = getattr(args, 'soft_weight_beta', 0.7)
                    loss = soft_infonce_loss(l_vec, r_vec, tau=args.tau,
                                            prior_sim=prior_sim,
                                            soft_weight_alpha=soft_weight_alpha,
                                            soft_weight_beta=soft_weight_beta)
                else:
                    # 默认使用InfoNCE
                del z
                loss = infonce_loss(l_vec, r_vec, tau=args.tau)
                
                loss = loss / gradient_accumulation_steps
                loss.backward()
            
            # 检查 loss 是否为 NaN 或 Inf
            loss_value = loss.item() * gradient_accumulation_steps
            if not (np.isfinite(loss_value)):
                print(f"[错误] Step {step}: loss 为 NaN 或 Inf: {loss_value}")
                print(f"  - l_vec 统计: min={l_vec.min().item():.4f}, max={l_vec.max().item():.4f}, mean={l_vec.mean().item():.4f}")
                print(f"  - r_vec 统计: min={r_vec.min().item():.4f}, max={r_vec.max().item():.4f}, mean={r_vec.mean().item():.4f}")
                if use_time:
                    print(f"  - 时间嵌入统计: min={ent_time_emb_tensor.min().item():.4f}, max={ent_time_emb_tensor.max().item():.4f}")
                # 跳过这个 batch，不更新参数
                del loss, l_vec, r_vec
                continue
            
            # 每 accumulation_steps 步或最后一步才更新
            if (step + 1) % gradient_accumulation_steps == 0 or (step + 1) == steps_per_epoch:
                # 梯度裁剪：防止梯度爆炸
                if use_amp:
                    # 对于混合精度，需要先 unscale
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                optimizer.zero_grad()
                # 更新后清理缓存
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            
            # 记录loss值后释放loss张量
            del loss, l_vec, r_vec
            losses.append(loss_value)  # 记录原始loss值
            
            # 定期打印显存（每10步）
            if monitor_mem and step % 10 == 0:
                print_memory(f"训练中 step={step}")

        avg_loss = sum(losses) / max(1, len(losses))
        log_msg = f"[Epoch {epoch+1}/{args.epochs}] loss={avg_loss:.4f}"
        _append_jsonl(loss_log_path, {"epoch": epoch + 1, "loss": avg_loss})

        if (not args.no_eval) and ((epoch + 1) % args.eval_interval == 0):
            remove_url_prefix = getattr(args, 'remove_url_prefix', True)
            candidate_mode = getattr(args, 'candidate_mode', 'restricted')
            csls = getattr(args, 'csls', 10)  # 默认 CSLS k=10，与 main_SimpleHHEA.py 一致
            num_threads = getattr(args, 'num_threads', 1)  # 默认单线程
            acc, mrr = evaluate(model, x, edge_index, dev_pairs, device, hit_k=[1, 5, 10],
                              eval_languages=getattr(args, 'eval_languages_list', ['en']),
                              data_dir=data_dir,
                              edge_attr=edge_attr,
                              name_model=args.name_model,
                              original_x=x,
                              use_amp=use_amp,
                              remove_url_prefix=remove_url_prefix,
                              candidate_mode=candidate_mode,
                              num_ent_kg1=num_ent_kg1,
                              csls=csls,
                              num_threads=num_threads,
                              use_time=use_time,
                              ent_time_emb_tensor=ent_time_emb_tensor,
                              time_span_index=time_span_index,
                              name_emb_dim=name_emb_dim,
                              add_noise=add_noise,
                              noise_ratio=noise_ratio)
            if mrr > best_mrr:
                best_mrr = mrr
                best_epoch = epoch + 1
                best_acc = acc
                # 保存最佳模型
                if save_checkpoint and checkpoint_dir:
                    checkpoint_path = os.path.join(checkpoint_dir, f"best_epoch_{epoch+1}.pt")
                    torch.save({
                        'epoch': epoch + 1,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'best_mrr': best_mrr,
                        'best_acc': best_acc,
                        'acc': acc,
                        'mrr': mrr,
                        'loss': avg_loss,
                        'args': vars(args)  # 保存所有参数
                    }, checkpoint_path)
                    print(f"[Checkpoint] 保存最佳模型: {checkpoint_path} (MRR={mrr:.3f})")
            log_msg += f" | dev hits@1/5/10={acc} mrr={mrr:.3f} (best_mrr={best_mrr:.3f})"
            _append_jsonl(metrics_log_path, {"epoch": epoch + 1, "acc": acc, "mrr": mrr})
            
            # 定期保存checkpoint
            if save_checkpoint and checkpoint_dir and (epoch + 1) % checkpoint_interval == 0:
                checkpoint_path = os.path.join(checkpoint_dir, f"epoch_{epoch+1}.pt")
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_mrr': best_mrr,
                    'best_acc': best_acc,
                    'acc': acc,
                    'mrr': mrr,
                    'loss': avg_loss,
                    'args': vars(args)
                }, checkpoint_path)
                print(f"[Checkpoint] 定期保存: {checkpoint_path}")
        print(log_msg)

    # Export embeddings（使用最佳模型）
    if save_checkpoint and checkpoint_dir and best_epoch > 0:
        # 如果保存了最佳模型，加载最佳模型进行导出
        best_checkpoint_path = os.path.join(checkpoint_dir, f"best_epoch_{best_epoch}.pt")
        if os.path.exists(best_checkpoint_path):
            print(f"[导出] 加载最佳模型 (epoch {best_epoch}, MRR={best_mrr:.3f}) 进行导出...")
            checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
    
    model.eval()
    with torch.no_grad():
        # 导出时确保 dtype 一致：将输入转换为 float32，避免 dtype 不匹配错误
        # 这是因为模型参数通常是 float32，即使训练时使用了混合精度
        x_export = x.float() if x.dtype == torch.float16 else x
        
        # 处理 edge_attr 的 dtype
        if edge_attr is not None:
            if isinstance(edge_attr, torch.Tensor):
                edge_attr_export = edge_attr.float() if edge_attr.dtype == torch.float16 else edge_attr
            else:
                # 稀疏存储的 edge_attr，在 forward 中会动态构建，使用 x_export 的 dtype
                edge_attr_export = edge_attr
        else:
            edge_attr_export = None
        
        # 使用 float32 进行导出（更稳定，避免 dtype 不匹配）
        # 准备时间嵌入（如果启用）
        ent_time_emb_export = None
        if use_time and ent_time_emb is not None:
            ent_time_emb_export = torch.from_numpy(ent_time_emb).float().to(device)
        z = model(x_export, edge_index, edge_attr=edge_attr_export,
                 time_emb=ent_time_emb_export,
                 time_span_index=time_span_index if use_time else None).cpu().numpy()
    np.savetxt(out_path, z, fmt="%.6f")
    print(f"Saved semantic structure embedding to {out_path}, shape={z.shape}")
    if best_epoch > 0:
        print(f"  (使用最佳模型: epoch {best_epoch}, MRR={best_mrr:.3f})")
    
    # 训练结束前强制清理GPU显存，确保子进程退出后显存被释放
    if torch.cuda.is_available():
        try:
            # 删除模型和数据，释放显存
            del model, x, edge_index, z
            if 'edge_attr' in locals() and edge_attr is not None:
                del edge_attr
            # 同步CUDA操作，确保所有操作完成
            torch.cuda.synchronize()
            # 清空CUDA缓存
            torch.cuda.empty_cache()
            # 再次同步，确保缓存清空完成
            torch.cuda.synchronize()
            print("[显存清理] 训练完成，已清理GPU显存")
        except Exception as e:
            print(f"[显存清理警告] 清理显存时出错: {e}")
            # 即使出错也尝试清空缓存
            try:
                torch.cuda.empty_cache()
            except:
                pass


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Train GAT-based semantic structure embeddings with InfoNCE. "
            "默认配置：conv-transformer, epochs=40, lr=0.001, bs=256, wd=0.0, heads=2, hop=1, "
            "self_loop=True, use_amp=True, use_directed=True, gradient_accumulation_steps=16, "
            "monitor_memory=True, save_checkpoint=True, remove_url_prefix=True"
        )
    )
    parser.add_argument("--data", type=str, required=True, help="Dataset name under data/ directory, e.g., icews_wiki")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to use, e.g., cuda:0 or cpu")
    parser.add_argument("--epochs", type=int, default=40, help="Training epochs (default: 40)")
    # 默认学习率与最优组合一致：lr=0.001
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 0.001)")
    # 默认 weight decay：wd=0.0
    parser.add_argument("--wd", type=float, default=0.0, help="Weight decay (default: 0.0)")
    # 默认 batch size：bs=256
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size (pairs, default: 256)")
    parser.add_argument("--tau", type=float, default=0.07, help="Temperature for InfoNCE")
    parser.add_argument(
        "--conv_type",
        type=str,
        default="transformer",
        choices=["gat", "gatv2", "transformer", "gated"],
        help="Graph encoder type: default transformer, or gat / gatv2 / gated (GatedGraphConv)",
    )
    # 默认 attention heads 与最优组合一致：heads=2
    parser.add_argument("--heads", type=int, default=2, help="Number of attention heads (ignored for gated, default: 2)")
    parser.add_argument("--hidden_dim", type=int, default=64, help="Hidden dimension")
    # 默认 dropout 与最优组合一致：dropout=0.1
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout rate (default: 0.1)")
    parser.add_argument(
        "--use_gau_gate",
        action="store_true",
        help="Enable Qwen-style GAU gating after attention (concat with x when residual is enabled).",
    )
    parser.add_argument(
        "--gate_hidden_dim",
        type=int,
        default=None,
        help="Hidden dimension inside GAU gate (default: same as hidden_dim).",
    )
    # 默认 hop 数与最优组合一致：neighbor_hops=1
    parser.add_argument("--neighbor_hops", type=int, default=1, help="Use k-hop neighbors when building the graph (default: 1).")
    parser.add_argument("--self_loop", action="store_true", default=True, help="Add self-loops (default: True)")
    parser.add_argument("--no_self_loop", dest="self_loop", action="store_false", help="Disable self-loops")
    parser.add_argument("--no_residual", action="store_true", help="Disable residual connection")
    parser.add_argument("--eval_interval", type=int, default=5, help="Evaluate every N epochs")
    parser.add_argument("--no_eval", action="store_true", help="Disable dev evaluation")
    parser.add_argument(
        "--name_model",
        type=str,
        default=None,
        help="【必须指定】名称嵌入所用的预训练模型标签（与 process_name_embedding.py 的 --model 一致），例如 albert-base-v2, BAAI/bge-m3。",
    )
    parser.add_argument(
        "--name_language",
        type=str,
        default="en",
        help="名称嵌入的语言后缀（与 process_name_embedding.py 的 --language 一致），默认 en。",
    )
    parser.add_argument(
        "--use_whitened_emb",
        action="store_true",
        default=True,
        help="使用白化降维后的名称嵌入（64维，经过PCA白化+标准化）。默认: True",
    )
    parser.add_argument(
        "--no_whitened_emb",
        dest="use_whitened_emb",
        action="store_false",
        help="不使用白化降维，直接使用原始768维名称嵌入",
    )
    parser.add_argument(
        "--remove_url_prefix",
        action="store_true",
        default=True,
        help="使用去除URL前缀的名称嵌入（与 process_name_embedding.py 的 --remove_url_prefix 一致）。默认: True",
    )
    parser.add_argument(
        "--no_remove_url_prefix",
        dest="remove_url_prefix",
        action="store_false",
        help="不使用去除URL前缀的名称嵌入",
    )
    parser.add_argument("--sup_only", action="store_true", help="Use only original sup_pairs without expansion (default: expand to node_size like Simple-HHEA).")
    parser.add_argument("--eval_languages", type=str, default="en",
                        help="评估语言，可选: en, zh, ko, 或 all（三种都评估）。多个语言用逗号分隔，如 'en,zh,ko'。默认 en")
    parser.add_argument(
        "--use_edge_attr",
        action="store_true",
        help="Use relation embeddings as edge attributes (requires relation embeddings generated by process_relation_embedding.py). Only supported for gatv2 and transformer conv types.",
    )
    parser.add_argument(
        "--edge_attr_dim",
        type=int,
        default=32,
        help="Dimension of relation embeddings (default: 32). Must match the dimension used in process_relation_embedding.py.",
    )
    parser.add_argument(
        "--relation_model",
        type=str,
        default=None,
        help="指定关系嵌入所用的预训练模型标签（与 process_relation_embedding.py 的 --model 一致）。默认与 --name_model 相同。",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=16,
        help="梯度累积步数。当使用边嵌入导致显存不足时，可以增大此值（如2或4）来减少显存占用，但会增加训练时间。默认: 16",
    )
    parser.add_argument(
        "--monitor_memory",
        action="store_true",
        default=True,
        help="监控GPU显存使用情况（会在关键步骤打印显存占用）。默认: True",
    )
    parser.add_argument(
        "--no_monitor_memory",
        dest="monitor_memory",
        action="store_false",
        help="禁用GPU显存监控",
    )
    parser.add_argument(
        "--use_directed",
        action="store_true",
        default=True,
        help="使用有向图（只存储原始方向），可以减少约一半的边数和显存占用。默认: True",
    )
    parser.add_argument(
        "--no_use_directed",
        dest="use_directed",
        action="store_false",
        help="使用无向图（存储双向边）",
    )
    parser.add_argument(
        "--use_amp",
        action="store_true",
        default=True,
        help="启用混合精度训练 (FP16)，可以显著减少显存占用（约50%），但可能略微影响数值精度。默认: True",
    )
    parser.add_argument(
        "--no_use_amp",
        dest="use_amp",
        action="store_false",
        help="禁用混合精度训练",
    )
    parser.add_argument(
        "--save_checkpoint",
        action="store_true",
        default=True,
        help="训练时保存checkpoint（最佳模型 + 定期保存）。默认: True",
    )
    parser.add_argument(
        "--no_save_checkpoint",
        dest="save_checkpoint",
        action="store_false",
        help="不保存checkpoint",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default=None,
        help="Checkpoint保存目录。如果未指定，将使用 data/{data}/checkpoints_semantic_gat/{exp_name}",
    )
    parser.add_argument(
        "--checkpoint_interval",
        type=int,
        default=10,
        help="定期保存checkpoint的间隔（epoch数，默认10）",
    )
    parser.add_argument(
        "--candidate_mode",
        type=str,
        default="full",
        choices=["restricted", "full"],
        help="候选集模式（默认: full，与 main_SimpleHHEA.py 一致）。"
             "restricted: 受限候选集（与论文一致，只在对齐对中的实体中评估，候选集大小 = 对齐对数量）。"
             "full: 完整候选集（在所有 KG2 实体中评估，更严格，候选集大小 = 所有 KG2 实体数量）。",
    )
    parser.add_argument(
        "--csls",
        type=int,
        default=10,
        help="CSLS k值（默认: 10，与 main_SimpleHHEA.py 一致）。用于评估时的相似度计算。",
    )
    parser.add_argument(
        "--num_threads",
        type=int,
        default=1,
        help="评估时使用的线程数（默认: 1）。可以设置为更大的值以加速评估。",
    )
    # 时序信息融合参数
    parser.add_argument(
        "--use_time",
        action="store_true",
        help="启用时序信息融合。在GraphEncoder输出后融合时序特征。",
    )
    parser.add_argument(
        "--time_weight",
        type=float,
        default=0.1,
        help="时序特征权重（默认: 0.1）。控制时序特征在最终输出中的影响程度。仅在 --use_time 启用时使用。",
    )
    # 新增：实验2 - name_emb降维
    parser.add_argument(
        "--name_emb_dim",
        type=int,
        default=64,
        help="名称嵌入维度（默认: 64）。用于加载不同维度的名称嵌入文件。",
    )
    # 新增：实验3 - 特征融合方式
    parser.add_argument(
        "--fusion_type",
        type=str,
        default="weighted",
        choices=["weighted", "gated", "concat"],
        help="特征融合方式（默认: weighted）。weighted: 加权融合, gated: 门控融合, concat: 拼接融合。仅在 --use_time 启用时使用。",
    )
    # 新增：实验4 - 损失函数类型
    parser.add_argument(
        "--loss_type",
        type=str,
        default="infonce",
        choices=["infonce", "soft_infonce", "triplet"],
        help="损失函数类型（默认: infonce）。infonce: InfoNCE损失, soft_infonce: Soft-InfoNCE损失, triplet: Triplet损失。",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=1.0,
        help="Triplet loss的margin参数（默认: 1.0）。仅在 --loss_type triplet 时使用。",
    )
    parser.add_argument(
        "--soft_weight_alpha",
        type=float,
        default=1.3,
        help="Soft-InfoNCE权重计算超参数α（默认: 1.3）。仅在 --loss_type soft_infonce 时使用。",
    )
    parser.add_argument(
        "--soft_weight_beta",
        type=float,
        default=0.7,
        help="Soft-InfoNCE权重计算超参数β（默认: 0.7）。仅在 --loss_type soft_infonce 时使用。",
    )
    # 掩码噪声参数（与 main_SimpleHHEA.py 保持一致）
    parser.add_argument(
        "--add_noise",
        action="store_true",
        help="对名称嵌入添加掩码噪声（用于消融实验）。随机将部分维度置为0，测试模型在名称信息部分缺失时的表现。",
    )
    parser.add_argument(
        "--noise_ratio",
        type=float,
        default=0.3,
        help="掩码噪声比例（默认: 0.3）。表示要掩码的维度比例，范围[0,1]。仅在 --add_noise 启用时使用。",
    )
    args = parser.parse_args()
    
    # 如果没有指定checkpoint_dir但启用了save_checkpoint，自动生成目录名
    if args.save_checkpoint and args.checkpoint_dir is None:
        # 生成实验名称（基于关键参数）
        exp_name_parts = [
            f"conv-{args.conv_type}",
            f"lr{args.lr}",
            f"bs{args.batch_size}",
            f"do{args.dropout}",
            f"wd{args.wd}",
            f"heads{args.heads}",
            f"hop{args.neighbor_hops}",
        ]
        if args.use_edge_attr:
            exp_name_parts.append("edge")
        exp_name = "_".join(exp_name_parts)
        args.checkpoint_dir = os.path.join("data", args.data, "checkpoints_semantic_gat", exp_name)
    
    train_loop(args)


if __name__ == "__main__":
    main()

