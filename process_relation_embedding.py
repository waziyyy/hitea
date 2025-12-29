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


def now_extractor(text, extractor):
    # 进行字符串预处理，以及特征生成
    rel_name = (text).replace("\t", "").replace("_", " ").replace("/", " ")
    emb = extractor.embed_new([rel_name])  # [1, hidden]
    emb = emb.squeeze(0).numpy().astype(np.float32)  # [hidden]
    return emb


def init_relation_embedding_encoder(data_dir, file_name, model_name="xlm-roberta-base", device="cpu"):
    """
    生成关系名称嵌入

    Args:
        data_dir: 数据目录
        file_name: 关系文件名（如 rel_ids_1）
        model_name: 预训练模型名称
    """
    extractor = BertEmbedding(model_name=model_name, device=device)
    emb_file = open(os.path.join(data_dir, file_name + "_emb"), "w+", encoding="utf-8")
    with open(os.path.join(data_dir, file_name), "r", encoding="utf-8") as fr:
        for line in tqdm(fr.readlines(), desc=f"{file_name} init"):
            line = line.replace("\n", "").split("\t")
            if len(line) < 2:
                continue
            rel_id = line[0]
            rel_name = line[1]
            rel_emb = np.array(now_extractor(rel_name, extractor))  # 生成768维的embedding
            str_rel_emb = ""
            rel_emb_list = [("%.8f" % i) for i in rel_emb.tolist()]
            for item in rel_emb_list:
                str_rel_emb += (str(item) + ",")
            str_rel_emb = str_rel_emb[:-1]
            final_str = rel_id + "\t" + str_rel_emb + "\n"
            emb_file.write(final_str)
    emb_file.close()
    print(f"✓ 已生成 {file_name}_emb (使用模型: {model_name})")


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
    parser = argparse.ArgumentParser(description="生成关系名称嵌入")
    parser.add_argument("--data", type=str, default="icews_wiki",
                        help="数据集名称")
    parser.add_argument("--model", type=str, default="albert-base-v2",
                        help="预训练模型名称（默认 albert-base-v2；可改为任意 HuggingFace 模型）")
    parser.add_argument("--dim", type=int, default=32,
                        help="PCA降维后的嵌入维度 (默认: 32，关系嵌入通常比实体嵌入维度小)")
    parser.add_argument("--device", type=str, default=None,
                        help="编码设备，cpu / cuda:0 等；默认自动选择")
    parser.add_argument("--overwrite", action="store_true",
                        help="若指定则覆盖已有嵌入文件")
    args = parser.parse_args()

    data_dir = os.path.join("data", args.data)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    file_1, file_2 = "rel_ids_1", "rel_ids_2"

    print(f"\n{'='*60}")
    print(f"配置信息:")
    print(f"  数据集: {args.data}")
    print(f"  模型: {args.model}")
    print(f"  降维维度: {args.dim}")
    print(f"  KG1关系文件: {file_1}")
    print(f"  KG2关系文件: {file_2}")
    print(f"{'='*60}\n")

    # 生成768维的原始嵌入
    emb_file_1 = file_1 + "_emb"
    emb_file_2 = file_2 + "_emb"

    if args.overwrite and os.path.exists(os.path.join(data_dir, emb_file_1)):
        os.remove(os.path.join(data_dir, emb_file_1))
    if not os.path.exists(os.path.join(data_dir, emb_file_1)):
        print(f"步骤1: 生成KG1关系嵌入 ({file_1})... 使用模型: {args.model}")
        init_relation_embedding_encoder(data_dir, file_1, model_name=args.model, device=device)
    else:
        print(f"步骤1: 跳过（{emb_file_1}已存在，使用 --overwrite 可重算）")

    if args.overwrite and os.path.exists(os.path.join(data_dir, emb_file_2)):
        os.remove(os.path.join(data_dir, emb_file_2))
    if not os.path.exists(os.path.join(data_dir, emb_file_2)):
        print(f"\n步骤2: 生成KG2关系嵌入 ({file_2})... 使用模型: {args.model}")
        init_relation_embedding_encoder(data_dir, file_2, model_name=args.model, device=device)
    else:
        print(f"\n步骤2: 跳过（{emb_file_2}已存在，使用 --overwrite 可重算）")

    # PCA降维
    print(f"\n步骤3: PCA降维 (768维 -> {args.dim}维)...")
    dim = args.dim

    df = pd.read_table(os.path.join(data_dir, emb_file_1), sep="\t", header=None)
    df_multi = df[1].str.split(",", expand=True).astype(float)
    n_rel1 = len(df_multi)

    df = pd.read_table(os.path.join(data_dir, emb_file_2), sep="\t", header=None)
    data = df[1].str.split(",", expand=True).astype(float)
    n_rel2 = len(data)

    data = pd.concat([df_multi, data], axis=0)
    data = np.array(data.values)

    kernel, bias = compute_kernel_bias(data, dim)
    v_data = transform_and_normalize(data, kernel=kernel, bias=bias)

    rel_1_emb, rel_2_emb = v_data[:n_rel1, :], v_data[n_rel1:, :]
    print(f"  KG1关系嵌入形状: {rel_1_emb.shape}")
    print(f"  KG2关系嵌入形状: {rel_2_emb.shape}")

    # 保存降维后的嵌入（包含模型标签）
    model_tag = model_to_tag(args.model)
    output_file_1 = f"rel_1_emb_{dim}_{model_tag}.txt"
    output_file_2 = f"rel_2_emb_{dim}_{model_tag}.txt"

    if args.overwrite and os.path.exists(os.path.join(data_dir, output_file_1)):
        os.remove(os.path.join(data_dir, output_file_1))
    if args.overwrite and os.path.exists(os.path.join(data_dir, output_file_2)):
        os.remove(os.path.join(data_dir, output_file_2))
    np.savetxt(os.path.join(data_dir, output_file_1), rel_1_emb)
    np.savetxt(os.path.join(data_dir, output_file_2), rel_2_emb)
    print(f"  ✓ 已保存: {output_file_1}")
    print(f"  ✓ 已保存: {output_file_2}")

    # 同时维护默认文件名版本
    default_file_1 = f"rel_1_emb_{dim}.txt"
    default_file_2 = f"rel_2_emb_{dim}.txt"
    if args.overwrite or (not os.path.exists(os.path.join(data_dir, default_file_1))):
        np.savetxt(os.path.join(data_dir, default_file_1), rel_1_emb)
        print(f"  ✓ 已更新默认文件: {default_file_1}")
    else:
        print(f"  ✓ 保留已有默认文件: {default_file_1}")
    if args.overwrite or (not os.path.exists(os.path.join(data_dir, default_file_2))):
        np.savetxt(os.path.join(data_dir, default_file_2), rel_2_emb)
        print(f"  ✓ 已更新默认文件: {default_file_2}")
    else:
        print(f"  ✓ 保留已有默认文件: {default_file_2}")

    print(f"\n{'='*60}")
    print(f"✓ 关系嵌入生成完成！")
    print(f"  模型: {args.model}")
    print(f"  维度: 768 -> {dim}")
    print(f"  输出文件: {output_file_1}, {output_file_2}")
    print(f"{'='*60}\n")

