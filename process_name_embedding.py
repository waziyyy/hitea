import os
import argparse
import torch
from tqdm import tqdm
# 修改：使用XLM-RoBERTa替代ALBERT以支持多语言（中英韩）
from transformers import XLMRobertaTokenizer
from transformers import XLMRobertaModel
from transformers import logging
logging.set_verbosity_warning()
import numpy as np
import pandas as pd


class BertEmbedding:
    def __init__(self, model_name="xlm-roberta-base"):
        """
        初始化预训练语言模型

        Args:
            model_name: 预训练模型名称，支持：
                - "xlm-roberta-base": 多语言XLM-RoBERTa（默认，支持中英韩100种语言）
                - "albert-base-v2": 英文ALBERT（原始基线模型）
                - "bert-base-multilingual-cased": 多语言BERT
        """
        print(f"正在加载模型: {model_name}")

        if "albert" in model_name.lower():
            from transformers import AlbertTokenizer, AlbertModel
            tokenizer = AlbertTokenizer.from_pretrained(model_name)
            model = AlbertModel.from_pretrained(model_name).cuda()
        elif "xlm-roberta" in model_name.lower():
            from transformers import XLMRobertaTokenizer, XLMRobertaModel
            tokenizer = XLMRobertaTokenizer.from_pretrained(model_name)
            model = XLMRobertaModel.from_pretrained(model_name).cuda()
        elif "bert" in model_name.lower():
            from transformers import BertTokenizer, BertModel
            tokenizer = BertTokenizer.from_pretrained(model_name)
            model = BertModel.from_pretrained(model_name).cuda()
        else:
            raise ValueError(f"不支持的模型: {model_name}\n"
                           f"支持的模型: xlm-roberta-base, albert-base-v2, bert-base-multilingual-cased")

        self.tokenizer = tokenizer
        self.model = model
        self.model_name = model_name
        print(f"✓ 模型加载成功: {model_name}")

    def embed_new(self, sentences):
        inputs = self.tokenizer(sentences, return_tensors="pt")
        for key in inputs.keys():
            inputs[key] = inputs[key].cuda()
        outputs = torch.mean(self.model(**inputs).last_hidden_state, dim=1)
        return outputs[0].detach()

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

def init_embedding_encoder(data_dir, file_name, model_name="xlm-roberta-base"):
    """
    生成实体名称嵌入

    Args:
        data_dir: 数据目录
        file_name: 实体文件名（如 ent_ids_1）
        model_name: 预训练模型名称
    """
    extractor = BertEmbedding(model_name=model_name)
    emb_file = open(os.path.join(data_dir, file_name + "_emb"), "w+", encoding = "utf-8")
    with open(os.path.join(data_dir, file_name), "r", encoding = "utf-8") as fr:
        for line in tqdm(fr.readlines(), desc=f"{file_name} init"):
            line = line.replace("\n", "").split("\t")
            ent_id = line[0]
            ent_name = line[1]
            ent_emb = np.array(now_extractor(ent_name, extractor)) #生成768维的embedding
            str_ent_emb = ""
            ent_emb_list = [("%.8f" % i) for i in ent_emb.tolist()]
            for item in ent_emb_list:
                str_ent_emb += (str(item) + ",")
            str_ent_emb = str_ent_emb[: -1]
            final_str = ent_id + "\t" + str_ent_emb + "\n"
            emb_file.write(final_str)
    emb_file.close()
    print(f"✓ 已生成 {file_name}_emb (使用模型: {model_name})")


def now_extractor(text, extractor):
    # 进行字符串预处理，以及特征生成
    ent_name = (text).replace("\t", "").replace("_", " ").replace("/", " ")
    ent_emb = np.array(extractor.embed_new(ent_name).cpu())
    news_embed = ent_emb.astype(np.float32)
    return news_embed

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
    parser.add_argument("--model", type=str, default="xlm-roberta-base",
                        choices=["xlm-roberta-base", "albert-base-v2", "bert-base-multilingual-cased"],
                        help="预训练模型名称 (默认: xlm-roberta-base)")
    parser.add_argument("--dim", type=int, default=64,
                        help="PCA降维后的嵌入维度 (默认: 64)")
    parser.add_argument("--language", type=str, default="en",
                        choices=["en", "zh", "ko", "ja"],
                        help="使用哪种语言的实体名称生成嵌入 (默认: en)")
    args = parser.parse_args()

    data_dir = os.path.join("data", args.data)

    # 根据语言选择实体文件
    if args.language == "en":
        file_1, file_2 = "ent_ids_1", "ent_ids_2"
    else:
        file_1 = "ent_ids_1"  # ICEWS只有英文
        file_2 = f"ent_ids_2_{args.language}"  # Wikipedia有多语言

    print(f"\n{'='*60}")
    print(f"配置信息:")
    print(f"  数据集: {args.data}")
    print(f"  模型: {args.model}")
    print(f"  语言: {args.language}")
    print(f"  降维维度: {args.dim}")
    print(f"  KG1文件: {file_1}")
    print(f"  KG2文件: {file_2}")
    print(f"{'='*60}\n")

    # 生成768维的原始嵌入
    emb_file_1 = file_1 + "_emb"
    emb_file_2 = file_2 + "_emb"

    if not os.path.exists(os.path.join(data_dir, emb_file_1)):
        print(f"步骤1: 生成KG1实体嵌入 ({file_1})...")
        init_embedding_encoder(data_dir, file_1, model_name=args.model)
    else:
        print(f"步骤1: 跳过（{emb_file_1}已存在）")

    if not os.path.exists(os.path.join(data_dir, emb_file_2)):
        print(f"\n步骤2: 生成KG2实体嵌入 ({file_2})...")
        init_embedding_encoder(data_dir, file_2, model_name=args.model)
    else:
        print(f"\n步骤2: 跳过（{emb_file_2}已存在）")

    # PCA降维
    print(f"\n步骤3: PCA降维 (768维 -> {args.dim}维)...")
    dim = args.dim

    df = pd.read_table(os.path.join(data_dir, emb_file_1), sep="\t", header=None)
    df_multi = df[1].str.split(",", expand=True).astype(float)
    n_ent1 = len(df_multi)

    df = pd.read_table(os.path.join(data_dir, emb_file_2), sep="\t", header=None)
    data = df[1].str.split(",", expand=True).astype(float)
    n_ent2 = len(data)

    data = pd.concat([df_multi, data],axis=0)
    data = np.array(data.values)

    kernel, bias = compute_kernel_bias(data, dim)
    v_data = transform_and_normalize(data, kernel=kernel, bias = bias)

    ent_1_emb, ent_2_emb = v_data[:n_ent1,:], v_data[n_ent1:,:]
    print(f"  KG1嵌入形状: {ent_1_emb.shape}")
    print(f"  KG2嵌入形状: {ent_2_emb.shape}")

    # 保存降维后的嵌入（包含语言后缀）
    suffix = f"_{args.language}" if args.language != "en" else ""
    output_file_1 = f"ent_1_emb_{dim}{suffix}.txt"
    output_file_2 = f"ent_2_emb_{dim}{suffix}.txt"

    np.savetxt(os.path.join(data_dir, output_file_1), ent_1_emb)
    np.savetxt(os.path.join(data_dir, output_file_2), ent_2_emb)
    print(f"  ✓ 已保存: {output_file_1}")
    print(f"  ✓ 已保存: {output_file_2}")

    # 生成id_features文件
    print("\n步骤4: 生成id_features文件...")
    process_id_features(data_dir, "ent_ids_1", "id_features_1")
    process_id_features(data_dir, "ent_ids_2", "id_features_2")
    print("  ✓ 已保存: id_features_1")
    print("  ✓ 已保存: id_features_2")

    print(f"\n{'='*60}")
    print(f"✓ 名称嵌入生成完成！")
    print(f"  模型: {args.model}")
    print(f"  语言: {args.language}")
    print(f"  维度: 768 -> {dim}")
    print(f"  输出文件: {output_file_1}, {output_file_2}")
    print(f"{'='*60}\n")
