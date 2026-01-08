# 掩码比例对比脚本使用说明

## 功能

`compare_noise_ratio.py` 用于对比不同掩码比例（0.0-1.0）下的性能指标，并自动生成对比图表。

## 安装依赖

```bash
# 基础依赖（已在项目中）
pip install pandas

# 绘图功能（可选）
pip install matplotlib
```

## 使用方法

### 1. 训练模式（推荐）

对每个掩码比例进行训练和评估：

```bash
python scripts/compare_noise_ratio.py \
  --data icews_wiki \
  --epochs 40 \
  --name_model albert-base-v2 \
  --name_language en \
  --eval_languages en \
  --candidate_mode restricted \
  --train_base_args "--lr 0.001 --batch_size 256 --conv_type transformer --heads 2 --hidden_dim 64 --dropout 0.1 --neighbor_hops 1 --self_loop" \
  --plot
```

### 2. 自定义掩码比例范围

```bash
# 测试特定掩码比例
python scripts/compare_noise_ratio.py \
  --data icews_wiki \
  --epochs 40 \
  --name_model albert-base-v2 \
  --noise_ratios "0.0,0.2,0.4,0.6,0.8,1.0" \
  --train_base_args "..." \
  --plot

# 使用自定义步长
python scripts/compare_noise_ratio.py \
  --data icews_wiki \
  --epochs 40 \
  --name_model albert-base-v2 \
  --noise_step 0.2 \
  --train_base_args "..." \
  --plot
```

### 3. 快速测试（较少epochs）

如果想快速测试效果，可以使用较少的epochs：

```bash
python scripts/compare_noise_ratio.py \
  --data icews_wiki \
  --epochs 10 \
  --eval_interval 5 \
  --name_model albert-base-v2 \
  --train_base_args "..." \
  --plot
```

## 参数说明

### 必需参数
- `--data`: 数据集名称（如 `icews_wiki`）
- `--name_model`: 名称模型标签（如 `albert-base-v2`）

### 训练相关
- `--epochs`: 训练轮数（训练模式必需）
- `--eval_interval`: 评估间隔（默认5）
- `--train_base_args`: 额外的训练参数（字符串形式）

### 掩码相关
- `--noise_ratios`: 掩码比例列表（逗号分隔，如 `"0.0,0.2,0.4"`）
- `--noise_step`: 掩码比例步长（默认0.1，即测试0.0, 0.1, ..., 1.0）

### 评估相关
- `--eval_languages`: 评估语言（默认 `en`）
- `--candidate_mode`: 候选集模式（`restricted` 或 `full`，默认 `restricted`）
- `--remove_url_prefix`: 是否去除URL前缀

### 输出相关
- `--output_dir`: 输出目录（默认 `result/`）
- `--plot`: 自动生成对比图表（需要matplotlib）
- `--verbose`: 打印详细输出

## 输出文件

脚本会在 `result/` 目录下生成：

1. **JSON文件**: `{data}_noise_ratio_comparison_{timestamp}.json`
   - 包含完整的实验配置和结果
   - 便于程序读取和进一步分析

2. **CSV文件**: `{data}_noise_ratio_comparison_{timestamp}.csv`
   - 表格格式，便于Excel或Python分析
   - 包含列：`noise_ratio`, `hits@1`, `hits@5`, `hits@10`, `mrr`, `mr`

3. **图表文件**: `{data}_noise_ratio_comparison_{timestamp}.png`（如果使用 `--plot`）
   - 自动生成对比折线图
   - 包含4个子图：hits@1, hits@5, hits@10, MRR

## 结果示例

```
汇总统计:
   noise_ratio  hits@1  hits@5  hits@10   mrr
0          0.0   85.23   92.15    95.67  0.892
1          0.1   84.56   91.78    95.12  0.887
2          0.2   83.21   90.45    94.23  0.879
...
```

## 使用已保存的结果绘制图表

如果只想对已有结果绘制图表：

```python
from scripts.compare_noise_ratio import plot_noise_ratio_comparison

plot_noise_ratio_comparison(
    'result/icews_wiki_noise_ratio_comparison_20240101_120000.csv'
)
```

## 注意事项

1. **训练时间**: 训练模式需要较长时间，建议先用较小的epochs测试
2. **显存占用**: 每个掩码比例都会重新训练，注意显存管理
3. **结果一致性**: 不同掩码比例的随机性可能导致结果波动
4. **评估模式**: 目前主要支持训练模式，评估模式功能有限

## 故障排除

1. **找不到模块**: 确保在项目根目录运行，或使用 `PYTHONPATH` 环境变量
2. **无法绘图**: 安装matplotlib: `pip install matplotlib`
3. **内存不足**: 减少batch_size或使用梯度累积
4. **结果为空**: 检查输出日志，确认评估是否正确执行

