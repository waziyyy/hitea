import os
import argparse
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel, logging
logging.set_verbosity_warning()
import numpy as np
import pandas as pd


class BertEmbedding:
    def __init__(self, model_name="xlm-roberta-base", device="cpu"):
        """通用文本编码器，支持任意 HuggingFace 模型名称。

        - 默认使用 mean pooling；保持与原流程一致的输出形状。
        - device 可选 cpu / cuda:0 等。
        """
        print(f"正在加载模型: {model_name} (device={device})")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name).to(device)
        self.tokenizer = tokenizer
        self.model = model
        self.model_name = model_name
        self.device = device
        print(f"✓ 模型加载成功: {model_name}")

    def embed_new(self, sentences):
        inputs = self.tokenizer(sentences, return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs).last_hidden_state.mean(dim=1)
        return outputs.cpu()

def process_id_features(data_dir, file_name, output_name):
    id_features = []
    with open(os.path.join(data_dir, file_name), "r", encoding="utf-8") as fr:
        for line in fr.readlines():
            eid, name = line.strip().split("\t")
            name = name.split("/")[-1].replace("_", " ").replace(u'\xa0', '')
            id_features.append((eid, name))
    with open(os.path.join(data_dir, output_name), "w", encoding="utf-8") as fw:
        for eid, name in id_features:
            fw.write(f"{eid}\t{name}\n")

def init_embedding_encoder(data_dir, file_name, model_name="xlm-roberta-base", device="cpu", model_tag=None, remove_url_prefix=False):
    """
    生成实体名称嵌入

    Args:
        data_dir: 数据目录
        file_name: 实体文件名（如 ent_ids_1）
        model_name: 预训练模型名称
        device: 设备
        model_tag: 模型标签（用于文件名，如 "BAAI-bge-m3"），如果为None则从model_name生成
        remove_url_prefix: 是否去除URL前缀
    """
    if model_tag is None:
        model_tag = model_to_tag(model_name)
    
    extractor = BertEmbedding(model_name=model_name, device=device)
    # 使用模型标签命名中间文件，避免不同模型共用
    # 如果去除URL前缀，在文件名中添加 _noprefix 后缀以区分
    prefix_suffix = "_noprefix" if remove_url_prefix else ""
    emb_file_name = f"{file_name}_emb_{model_tag}{prefix_suffix}"
    emb_file_path = os.path.join(data_dir, emb_file_name)
    emb_file = open(emb_file_path, "w", encoding = "utf-8")
    with open(os.path.join(data_dir, file_name), "r", encoding = "utf-8") as fr:
        for line in tqdm(fr.readlines(), desc=f"{file_name} init"):
            line = line.replace("\n", "").split("\t")
            ent_id = line[0]
            ent_name = line[1]
            ent_emb = np.array(now_extractor(ent_name, extractor, remove_url_prefix=remove_url_prefix)) #生成768维的embedding
            str_ent_emb = ""
            ent_emb_list = [("%.8f" % i) for i in ent_emb.tolist()]
            for item in ent_emb_list:
                str_ent_emb += (str(item) + ",")
            str_ent_emb = str_ent_emb[: -1]
            final_str = ent_id + "\t" + str_ent_emb + "\n"
            emb_file.write(final_str)
    emb_file.close()
    prefix_info = "（已去除URL前缀）" if remove_url_prefix else ""
    print(f"✓ 已生成 {emb_file_name} (使用模型: {model_name}){prefix_info}")
    return emb_file_name


def preprocess_entity_name(name, remove_url_prefix=False):
    """
    预处理实体名称
    
    Args:
        name: 原始实体名称
        remove_url_prefix: 是否去除URL前缀（如 https://en.wikipedia.org/wiki/）
    
    Returns:
        预处理后的实体名称
    """
    import urllib.parse
    
    # 去除制表符
    name = name.replace("\t", "")
    
    # 如果启用去除URL前缀
    if remove_url_prefix:
        # 去除 http:// 或 https:// 前缀
        if name.startswith("http://") or name.startswith("https://"):
            # 提取URL路径的最后一部分（通常是实体名称）
            name = name.split("/")[-1]
        
        # URL解码（处理 %C3%AD 等编码）
        try:
            name = urllib.parse.unquote(name)
        except:
            pass  # 如果解码失败，使用原始名称
    
    # 统一处理：替换下划线和斜杠为空格
    name = name.replace("_", " ").replace("/", " ")
    
    return name

def now_extractor(text, extractor, remove_url_prefix=False):
    # 进行字符串预处理，以及特征生成
    ent_name = preprocess_entity_name(text, remove_url_prefix=remove_url_prefix)
    emb = extractor.embed_new([ent_name])  # [1, hidden]
    emb = emb.squeeze(0).numpy().astype(np.float32)  # [hidden]
    return emb


def model_to_tag(model_name: str) -> str:
    """将模型名转换为适合文件名的短标签。"""
    safe = model_name.replace("/", "-").replace(":", "-")
    return safe

def compute_kernel_bias(vecs, n_components=256):
    """计算kernel和bias
    vecs.shape = [num_samples, embedding_size]，
    最后的变换：y = (x + bias).dot(kernel)
    """
    mu = vecs.mean(axis=0, keepdims=True)
    cov = np.cov(vecs.T)
    u, s, vh = np.linalg.svd(cov)
    W = np.dot(u, np.diag(1 / np.sqrt(s)))
    return W[:, :n_components], -mu


def transform_and_normalize(vecs, kernel=None, bias=None):
    """ 最终向量标准化
    """
    if not (kernel is None or bias is None):
        vecs = (vecs + bias).dot(kernel)
    return vecs / (vecs**2).sum(axis=1, keepdims=True)**0.5

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成多语言实体名称嵌入")
    parser.add_argument("--data", type=str, default="icews_wiki",
                        help="数据集名称")
    parser.add_argument("--model", type=str, default="albert-base-v2",
                        help="预训练模型名称（默认 albert-base-v2；可改为任意 HuggingFace 模型，如 BAAI/bge-m3, sentence-transformers/LaBSE）")
    parser.add_argument("--dim", type=int, default=64,
                        help="PCA降维后的嵌入维度 (默认: 64)")
    parser.add_argument("--language", type=str, default=None,
                        choices=["en", "zh", "ko", "ja"],
                        help="使用哪种语言的实体名称生成嵌入（单语言模式，与 --languages 互斥）")
    parser.add_argument("--languages", type=str, default=None,
                        help="逗号分隔的语言列表，例如 'en,zh,ko'（多语言模式，与 --language 互斥）")
    parser.add_argument("--device", type=str, default=0,
                        help="编码设备，cpu / cuda:0 等；默认自动选择")
    parser.add_argument("--overwrite", action="store_true",
                        help="若指定则覆盖已有降维后的嵌入文件（最终 ent_*_emb_*.txt）。"
                             "注意：所有中间文件和最终文件都使用模型标签命名，不同模型不会共用。")
    parser.add_argument("--remove_url_prefix", action="store_true",
                        help="去除URL前缀（如 https://en.wikipedia.org/wiki/）和URL编码。"
                             "启用后，文件名会添加 _noprefix 后缀以区分。")
    args = parser.parse_args()

    # 确定要处理的语言列表
    if args.languages:
        languages = [lang.strip() for lang in args.languages.split(",")]
        if args.language:
            print("[warn] 同时指定了 --language 和 --languages，将忽略 --language，使用 --languages")
    elif args.language:
        languages = [args.language]
    else:
        languages = ["en"]  # 默认英文

    # 验证语言列表
    valid_languages = ["en", "zh", "ko", "ja"]
    for lang in languages:
        if lang not in valid_languages:
            raise ValueError(f"不支持的语言: {lang}，支持的语言: {valid_languages}")

    data_dir = os.path.join("data", args.data)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # 循环处理每种语言
    for lang_idx, language in enumerate(languages):
        print(f"\n{'='*80}")
        print(f"处理语言 {lang_idx + 1}/{len(languages)}: {language}")
        print(f"{'='*80}")

        # 根据语言选择实体文件
        if language == "en":
            file_1, file_2 = "ent_ids_1", "ent_ids_2"
            use_val_only = False  # 英文：所有实体
        else:
            file_1 = "ent_ids_1"  # ICEWS只有英文
            file_2 = f"ent_ids_2_{language}"  # Wikipedia有多语言
            use_val_only = True  # 中文/韩文：仅验证集实体使用多语言，其他回退到英文

        print(f"\n配置信息:")
        print(f"  数据集: {args.data}")
        print(f"  模型: {args.model}")
        print(f"  语言: {language}")
        print(f"  降维维度: {args.dim}")
        print(f"  KG1文件: {file_1}")
        print(f"  KG2文件: {file_2}")

        # 检查文件是否存在
        file_2_path = os.path.join(data_dir, file_2)
        if not os.path.exists(file_2_path):
            print(f"[warn] KG2文件不存在: {file_2_path}，跳过此语言")
            continue
        
        # 如果是多语言，加载验证集实体ID（仅验证集中的KG2实体使用多语言名称）
        val_kg2_ids = set()
        if use_val_only:
            ref_pairs_path = os.path.join(data_dir, "ref_pairs")
            if os.path.exists(ref_pairs_path):
                with open(ref_pairs_path, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            parts = line.strip().split("\t")
                            if len(parts) >= 2:
                                kg1_id = int(parts[0])
                                kg2_id = int(parts[1])
                                # ref_pairs中的kg2_id可能是全局索引（>=ent1_len）或相对索引
                                # 我们需要判断并转换为相对索引
                                val_kg2_ids.add(kg2_id)
                print(f"  [多语言] 加载验证集KG2实体: {len(val_kg2_ids)}个")
                if len(val_kg2_ids) == 0:
                    print(f"  [警告] 验证集为空，将使用英文回退")
            else:
                print(f"  [警告] 未找到 ref_pairs 文件，将使用英文回退")

        # 使用模型标签命名所有中间文件，避免不同模型共用或覆盖
        model_tag = model_to_tag(args.model)
        # 如果去除URL前缀，在文件名中添加 _noprefix 后缀以区分
        prefix_suffix = "_noprefix" if args.remove_url_prefix else ""
        emb_file_1 = f"{file_1}_emb_{model_tag}{prefix_suffix}"
        emb_file_2 = f"{file_2}_emb_{model_tag}{prefix_suffix}"
        
        emb_file_1_path = os.path.join(data_dir, emb_file_1)
        emb_file_2_path = os.path.join(data_dir, emb_file_2)

        # 生成768维的原始嵌入（使用模型标签命名，避免不同模型共用或覆盖）
        print(f"\n步骤1: 生成KG1实体嵌入 ({file_1})... 使用模型: {args.model}")
        if os.path.exists(emb_file_1_path):
            if args.overwrite:
                os.remove(emb_file_1_path)
                print(f"  [删除旧文件] {emb_file_1}")
                init_embedding_encoder(data_dir, file_1, model_name=args.model, device=device, model_tag=model_tag, remove_url_prefix=args.remove_url_prefix)
            else:
                print(f"  [跳过] {emb_file_1} 已存在，如需重新生成请使用 --overwrite")
        else:
            init_embedding_encoder(data_dir, file_1, model_name=args.model, device=device, model_tag=model_tag, remove_url_prefix=args.remove_url_prefix)

        print(f"\n步骤2: 生成KG2实体嵌入 ({file_2})... 使用模型: {args.model}")
        
        # 如果是多语言模式，需要混合使用英文和多语言名称（仅验证集实体使用多语言）
        if use_val_only and len(val_kg2_ids) > 0:
            print(f"  [多语言模式] KG2实体中，{len(val_kg2_ids)}个验证集实体使用{language}名称，其他使用英文名称")
            # 读取英文和多语言名称文件
            ent_ids_2_en_path = os.path.join(data_dir, "ent_ids_2")
            ent_ids_2_lang_path = os.path.join(data_dir, file_2)
            
            # 加载实体名称映射
            en_names = {}  # {ent_id: name}
            lang_names = {}  # {ent_id: name}
            
            with open(ent_ids_2_en_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        parts = line.strip().split("\t", 1)
                        if len(parts) == 2:
                            en_names[int(parts[0])] = parts[1]
            
            with open(ent_ids_2_lang_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        parts = line.strip().split("\t", 1)
                        if len(parts) == 2:
                            lang_names[int(parts[0])] = parts[1]
            
            # 生成混合名称（验证集用多语言，其他用英文）
            # 需要处理ref_pairs中的kg2_id可能是全局索引的情况
            # 读取KG1数量
            ent_ids_1_path = os.path.join(data_dir, "ent_ids_1")
            n_ent1 = 0
            if os.path.exists(ent_ids_1_path):
                with open(ent_ids_1_path, "r", encoding="utf-8") as f:
                    n_ent1 = len([l for l in f if l.strip()])
            
            # 判断val_kg2_ids中的ID是全局索引还是相对索引
            # 如果max_id >= n_ent1，说明是全局索引，需要转换为相对索引
            max_kg2_id = max(val_kg2_ids) if val_kg2_ids else 0
            is_global_index = max_kg2_id >= n_ent1
            
            # 转换验证集ID为KG2相对索引（如果需要）
            val_kg2_ids_relative = set()
            for kg2_id in val_kg2_ids:
                if is_global_index:
                    # 全局索引，转换为相对索引
                    val_kg2_ids_relative.add(kg2_id - n_ent1)
                else:
                    # 已经是相对索引
                    val_kg2_ids_relative.add(kg2_id)
            
            print(f"  [索引转换] KG1实体数: {n_ent1}, 最大KG2_ID: {max_kg2_id}, 索引类型: {'全局' if is_global_index else '相对'}")
            
            # 生成混合名称列表（按实体ID顺序）
            mixed_names = []
            for ent_id in sorted(en_names.keys()):
                if ent_id in val_kg2_ids_relative and ent_id in lang_names:
                    # 验证集实体，使用多语言名称
                    mixed_names.append((ent_id, lang_names[ent_id]))
                else:
                    # 非验证集实体，使用英文名称
                    mixed_names.append((ent_id, en_names[ent_id]))
            
            print(f"  [混合名称] 总实体数: {len(mixed_names)}, 使用{language}的实体: {len([x for x in mixed_names if x[0] in val_kg2_ids_relative])}")
            
            # 生成嵌入
            if os.path.exists(emb_file_2_path):
                if args.overwrite:
                    os.remove(emb_file_2_path)
                    print(f"  [删除旧文件] {emb_file_2}")
                else:
                    print(f"  [跳过] {emb_file_2} 已存在，如需重新生成请使用 --overwrite")
                    continue
            
            extractor = BertEmbedding(model_name=args.model, device=device)
            emb_file = open(emb_file_2_path, "w", encoding="utf-8")
            for ent_id, ent_name in tqdm(mixed_names, desc=f"KG2混合嵌入 ({language})"):
                ent_emb = np.array(now_extractor(ent_name, extractor, remove_url_prefix=args.remove_url_prefix))
                str_ent_emb = ""
                ent_emb_list = [("%.8f" % i) for i in ent_emb.tolist()]
                for item in ent_emb_list:
                    str_ent_emb += (str(item) + ",")
                str_ent_emb = str_ent_emb[:-1]
                final_str = f"{ent_id}\t{str_ent_emb}\n"
                emb_file.write(final_str)
            emb_file.close()
            print(f"✓ 已生成 {emb_file_2} (使用模型: {args.model}, 混合模式)")
        else:
            # 英文模式或没有验证集，直接使用原始逻辑
            if os.path.exists(emb_file_2_path):
                if args.overwrite:
                    os.remove(emb_file_2_path)
                    print(f"  [删除旧文件] {emb_file_2}")
                    init_embedding_encoder(data_dir, file_2, model_name=args.model, device=device, model_tag=model_tag, remove_url_prefix=args.remove_url_prefix)
                else:
                    print(f"  [跳过] {emb_file_2} 已存在，如需重新生成请使用 --overwrite")
            else:
                init_embedding_encoder(data_dir, file_2, model_name=args.model, device=device, model_tag=model_tag, remove_url_prefix=args.remove_url_prefix)

        # PCA降维
        print(f"\n步骤3: PCA降维 (768维 -> {args.dim}维)...")
        dim = args.dim

        df = pd.read_table(emb_file_1_path, sep="\t", header=None)
        df_multi = df[1].str.split(",", expand=True).astype(float)
        n_ent1 = len(df_multi)

        df = pd.read_table(emb_file_2_path, sep="\t", header=None)
        data = df[1].str.split(",", expand=True).astype(float)
        n_ent2 = len(data)

        data = pd.concat([df_multi, data],axis=0)
        data = np.array(data.values)

        kernel, bias = compute_kernel_bias(data, dim)
        v_data = transform_and_normalize(data, kernel=kernel, bias = bias)

        ent_1_emb, ent_2_emb = v_data[:n_ent1,:], v_data[n_ent1:,:]
        print(f"  KG1嵌入形状: {ent_1_emb.shape}")
        print(f"  KG2嵌入形状: {ent_2_emb.shape}")

        # 保存降维后的嵌入（包含语言后缀 + 模型标签 + URL前缀标识）
        # 只保存带模型标签的版本，避免不同模型覆盖
        suffix = f"_{language}" if language != "en" else ""
        output_file_1 = f"ent_1_emb_{dim}_{model_tag}{prefix_suffix}{suffix}.txt"
        output_file_2 = f"ent_2_emb_{dim}_{model_tag}{prefix_suffix}{suffix}.txt"
        
        output_path_1 = os.path.join(data_dir, output_file_1)
        output_path_2 = os.path.join(data_dir, output_file_2)
        
        if args.overwrite and os.path.exists(output_path_1):
            os.remove(output_path_1)
        if args.overwrite and os.path.exists(output_path_2):
            os.remove(output_path_2)
        np.savetxt(output_path_1, ent_1_emb)
        np.savetxt(output_path_2, ent_2_emb)
        print(f"  ✓ 已保存: {output_file_1}")
        print(f"  ✓ 已保存: {output_file_2}")

    # 生成id_features文件（仅处理一次，使用英文版本）
    print(f"\n{'='*80}")
    print("步骤4: 生成id_features文件（使用英文版本）...")
    process_id_features(data_dir, "ent_ids_1", "id_features_1")
    process_id_features(data_dir, "ent_ids_2", "id_features_2")
    print("  ✓ 已保存: id_features_1")
    print("  ✓ 已保存: id_features_2")

    print(f"\n{'='*80}")
    print(f"✓ 名称嵌入生成完成！")
    print(f"  模型: {args.model}")
    print(f"  处理的语言: {', '.join(languages)}")
    print(f"  维度: 768 -> {args.dim}")
    print(f"{'='*80}\n")
