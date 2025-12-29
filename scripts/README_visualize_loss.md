# 向量分布对比可视化工具

## 功能说明

`visualize_loss_comparison.py` 用于对比两种不同loss函数（triplet和infonce）训练后的向量分布效果。

### 生成的可视化图表

1. **向量范数分布对比** (`norm_distribution.png`)
   - 直方图对比两种loss的向量范数分布
   - 箱线图展示范数统计信息

2. **相似度分布对比** (`similarity_distribution.png`)
   - 正样本对和负样本对的余弦相似度分布
   - 分别展示triplet和infonce两种loss的效果

3. **PCA降维可视化** (`pca_visualization.png`)
   - 使用PCA将高维向量降维到2维
   - 展示两种loss下向量的空间分布

4. **t-SNE降维可视化** (`tsne_visualization.png`)
   - 使用t-SNE进行非线性降维
   - 更好地展示局部结构（仅在向量数量≤5000时生成）

5. **统计信息文本** (`statistics.txt`)
   - 详细的数值统计信息

## 使用方法

### 基本用法

```bash
cd Simple-HHEA
python scripts/visualize_loss_comparison.py \
    --data icews_wiki \
    --checkpoint_triplet checkpoints/triplet/icews_wiki_best_epoch_3.pt \
    --checkpoint_infonce checkpoints/infonce/icews_wiki_best_epoch_3.pt \
    --name_model albert-base-v2
```

### 完整参数示例

```bash
python scripts/visualize_loss_comparison.py \
    --data icews_wiki \
    --checkpoint_triplet checkpoints/triplet/icews_wiki_best_epoch_3.pt \
    --checkpoint_infonce checkpoints/infonce/icews_wiki_best_epoch_3.pt \
    --name_model albert-base-v2 \
    --name_language en \
    --structure_type semantic \
    --structure_model albert-base-v2 \
    --output_dir data/icews_wiki/loss_comparison \
    --device cuda:0 \
    --sample_size 5000
```

### 参数说明

- `--data`: **必需**。数据集名称（在`data/`目录下）
- `--checkpoint_triplet`: **必需**。Triplet loss训练的模型checkpoint路径
- `--checkpoint_infonce`: **必需**。InfoNCE loss训练的模型checkpoint路径
- `--name_model`: **必需**。名称模型标签（与训练时使用的`--name_model`一致）
- `--output_dir`: 输出目录（默认：`data/<data>/loss_comparison/`）
- `--device`: 设备（默认：`cuda:0`）
- `--name_language`: 名称语言（默认：`en`）
- `--structure_type`: 结构类型，`deepwalk`或`semantic`（默认：`deepwalk`）
- `--structure_model`: 结构模型标签（默认与`name_model`相同）
- `--no_structure`: 不使用结构特征
- `--no_time`: 不使用时间特征
- `--sample_size`: 可视化采样数量（默认：5000，向量太多时会采样）

## 输出文件

所有输出文件保存在 `--output_dir` 指定的目录中：

- `norm_distribution.png`: 向量范数分布对比图
- `similarity_distribution.png`: 相似度分布对比图
- `pca_visualization.png`: PCA降维可视化
- `tsne_visualization.png`: t-SNE降维可视化（如果向量数量允许）
- `statistics.txt`: 详细统计信息

## 注意事项

1. **模型一致性**: 确保两个checkpoint使用相同的模型配置（除了loss函数）
2. **数据路径**: checkpoint路径可以是绝对路径或相对路径（相对于项目根目录）
3. **显存要求**: 如果向量数量很大，可能需要较大的显存
4. **t-SNE计算**: t-SNE计算较慢，如果向量数量>5000会自动跳过

## 示例输出

运行脚本后，会在输出目录生成多个可视化图表和统计信息文件，可以用于：
- 分析不同loss函数对向量分布的影响
- 理解模型学习到的表示空间
- 评估训练效果


