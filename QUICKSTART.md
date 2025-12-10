# 多语言实体对齐快速使用指南

## 📦 依赖安装

```bash
pip install SPARQLWrapper
```

## 🚀 完整工作流程

### 步骤1：为Wikipedia实体添加多语言名称

使用 Wikidata API 为现有的 Wikipedia 实体（KG2）添加中文和韩文名称：

```bash
# 测试模式（仅查询前50个实体，约5分钟）
python scripts/enrich_multilingual_names.py \
  --data data/icews_wiki \
  --kg 2 \
  --languages zh,ko \
  --max_queries 50 \
  --delay 0.5

# 正式模式（查询所有实体，约2-3小时）
python scripts/enrich_multilingual_names.py \
  --data data/icews_wiki \
  --kg 2 \
  --languages zh,ko \
  --delay 1.0
```

**输出文件：**
- `ent_ids_2_en` - 英文实体名称
- `ent_ids_2_zh` - 中文实体名称
- `ent_ids_2_ko` - 韩文实体名称
- `ent_ids_2_qids` - Wikidata QID

---

### 步骤2：生成跨语言对齐对

基于 Wikidata QID 生成训练集和测试集对齐对：

```bash
python scripts/generate_multilingual_alignments.py \
  --data data/icews_wiki \
  --train_ratio 0.3
```

**输出文件：**
- `sup_pairs` - 训练集对齐对（30%）
- `ref_pairs` - 测试集对齐对（70%）
- `ref_ent_ids` - 所有对齐实体的ID

---

### 步骤3：生成名称嵌入

#### 3.1 英文基线（使用ALBERT）

```bash
python process_name_embedding.py \
  --data icews_wiki \
  --model albert-base-v2 \
  --language en \
  --dim 64
```

#### 3.2 英文多语言模型对比（使用XLM-RoBERTa）

```bash
python process_name_embedding.py \
  --data icews_wiki \
  --model xlm-roberta-base \
  --language en \
  --dim 64
```

#### 3.3 中文名称嵌入

```bash
python process_name_embedding.py \
  --data icews_wiki \
  --model xlm-roberta-base \
  --language zh \
  --dim 64
```

#### 3.4 韩文名称嵌入

```bash
python process_name_embedding.py \
  --data icews_wiki \
  --model xlm-roberta-base \
  --language ko \
  --dim 64
```

**输出文件：**
- 英文：`ent_1_emb_64.txt`, `ent_2_emb_64.txt`
- 中文：`ent_1_emb_64_zh.txt`, `ent_2_emb_64_zh.txt`
- 韩文：`ent_1_emb_64_ko.txt`, `ent_2_emb_64_ko.txt`

---

### 步骤4：生成结构嵌入

```bash
cd feature_perprocessing

# 预处理（只需运行一次）
python preproccess.py --l icews_wiki

# 生成Node2Vec嵌入
python longterm/main.py \
  --input ../data/icews_wiki/deepwalk.data \
  --output ../data/icews_wiki/longterm.vec

# 提取实体嵌入
python get_deep_emb.py --path ../data/icews_wiki/

cd ..
```

---

### 步骤5：训练和评估模型

#### 5.1 英文基线实验

```bash
python main_SimpleHHEA.py \
  --data icews_wiki \
  --lr 0.01 \
  --epochs 1500
```

#### 5.2 中文实验（需要修改main_SimpleHHEA.py支持语言参数）

```bash
# TODO: 需要在main_SimpleHHEA.py中添加--language参数
# 临时方案：手动修改utils.py中的嵌入文件名
python main_SimpleHHEA.py \
  --data icews_wiki \
  --lr 0.01 \
  --epochs 1500
```

---

## 🔬 对比实验矩阵

| 实验 | 模型 | 语言 | 命令 |
|-----|------|------|------|
| E1 | ALBERT | EN | `--model albert-base-v2 --language en` |
| E2 | XLM-RoBERTa | EN | `--model xlm-roberta-base --language en` |
| E3 | XLM-RoBERTa | ZH | `--model xlm-roberta-base --language zh` |
| E4 | XLM-RoBERTa | KO | `--model xlm-roberta-base --language ko` |
| E5 | mBERT | ZH | `--model bert-base-multilingual-cased --language zh` |

---

## 📊 评估指标

模型训练完成后会输出：
- **Hits@1**: Top-1命中率
- **Hits@5**: Top-5命中率
- **Hits@10**: Top-10命中率
- **MRR**: 平均倒数排名

---

## 🐛 常见问题

### 1. Wikidata查询速率限制

**问题**: 查询过快收到429错误

**解决方案**:
```bash
# 增加查询间隔
python scripts/enrich_multilingual_names.py \
  --data data/icews_wiki \
  --kg 2 \
  --delay 2.0  # 增加到2秒
```

### 2. GPU内存不足

**问题**: CUDA out of memory

**解决方案**:
- 使用CPU模式：修改 `process_name_embedding.py` 删除 `.cuda()` 调用
- 或者分批处理实体

### 3. 部分实体缺少中文/韩文名称

**现象**: 某些实体只有英文名称

**说明**: 这是正常的，代码会自动使用英文名称作为后备

---

## 📁 生成的文件结构

```
data/icews_wiki/
├── ent_ids_1                  # ICEWS实体（英文）
├── ent_ids_2                  # Wikipedia实体（英文）
├── ent_ids_2_en               # Wikipedia实体（英文）★新增★
├── ent_ids_2_zh               # Wikipedia实体（中文）★新增★
├── ent_ids_2_ko               # Wikipedia实体（韩文）★新增★
├── ent_ids_2_qids             # Wikidata QID★新增★
├── ent_1_emb_64.txt           # KG1名称嵌入（英文）
├── ent_2_emb_64.txt           # KG2名称嵌入（英文）
├── ent_1_emb_64_zh.txt        # KG1名称嵌入（中文）★新增★
├── ent_2_emb_64_zh.txt        # KG2名称嵌入（中文）★新增★
├── ent_1_emb_64_ko.txt        # KG1名称嵌入（韩文）★新增★
├── ent_2_emb_64_ko.txt        # KG2名称嵌入（韩文）★新增★
├── sup_pairs                  # 训练集对齐对
├── ref_pairs                  # 测试集对齐对
└── ref_ent_ids                # 对齐实体ID
```

---

## 🔍 下一步

1. **验证数据质量**: 检查生成的多语言名称是否准确
2. **运行对比实验**: 比较不同模型和语言的性能
3. **分析结果**: 生成性能报告，分析跨语言对齐的挑战

---

**更多信息**: 详见 `DEVELOPMENT_GUIDE.md`
