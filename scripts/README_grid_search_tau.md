# Tau参数网格搜索脚本

## 功能说明

`grid_search_tau.py` 用于对 `main_SimpleHHEA.py` 进行 tau 参数的网格搜索，自动测试多个 tau 值并比较结果。

## 使用方法

### 基本用法（使用默认tau值列表）

```bash
cd Simple-HHEA
python scripts/grid_search_tau.py
```

默认会搜索以下tau值：`0.01, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2`

### 自定义tau值列表

```bash
python scripts/grid_search_tau.py --tau_values 0.05,0.07,0.1,0.12,0.15
```

### 完整参数示例

```bash
python scripts/grid_search_tau.py \
    --tau_values 0.01,0.03,0.05,0.07,0.1 \
    --data icews_wiki \
    --cuda 0 \
    --gradient_accumulation_steps 1 \
    --epochs 1500
```

## 参数说明

- `--tau_values`: tau参数值列表，用逗号分隔（默认: `0.01,0.03,0.05,0.07,0.1,0.15,0.2`）
- `--data`: 数据集名称（默认: `icews_wiki`）
- `--cuda`: GPU设备编号（默认: `0`）
- `--gradient_accumulation_steps`: 梯度累积步数（默认: `1`）
- `--epochs`: 训练轮数（默认: `1500`）
- `--no_save_checkpoint`: 不保存checkpoint（默认会保存）
- `--checkpoint_base_dir`: checkpoint基础目录（默认: `checkpoints`）
- `--output_file`: 结果输出JSON文件名（默认: 自动生成，格式为 `grid_search_tau_{data}_{timestamp}.json`）

## 输出

### 1. 控制台输出

脚本会实时显示：
- 每个tau值的训练进度
- 每个tau值的训练结果（hits@[1,5,10] 和 MRR）
- 最终的结果汇总（按MRR排序）
- 最佳结果

### 2. Checkpoint文件

如果启用保存checkpoint（默认启用），每个tau值的模型会保存到：
```
checkpoints/tau_{tau值}/
```

例如：
- `checkpoints/tau_0.050/icews_wiki_best_epoch_3.pt`
- `checkpoints/tau_0.070/icews_wiki_best_epoch_3.pt`

### 3. JSON结果文件

结果会保存到 `result/` 目录下的JSON文件，包含：
- 搜索参数
- 每个tau值的详细结果
- 最佳结果
- 时间戳

文件名格式：`grid_search_tau_{data}_{timestamp}.json`

## 示例输出

```
================================================================================
开始网格搜索: tau参数
数据集: icews_wiki
tau值列表: [0.01, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2]
梯度累积步数: 1
训练轮数: 1500
================================================================================

[1/7] 当前tau值: 0.01
...
[结果] tau=0.010: hits@[1,5,10]=[0.xxx, 0.xxx, 0.xxx], MRR=0.xxx

...

================================================================================
网格搜索完成！结果汇总:
================================================================================

排名     tau        Hits@1     Hits@5     Hits@10    MRR        状态      
--------------------------------------------------------------------------------
1        0.070     0.xxx      0.xxx      0.xxx      0.xxx      成功      
2        0.050     0.xxx      0.xxx      0.xxx      0.xxx      成功      
...

结果已保存到: result/grid_search_tau_icews_wiki_20250115_120000.json

================================================================================
最佳结果:
  tau = 0.070
  hits@[1, 5, 10] = [0.xxx, 0.xxx, 0.xxx]
  MRR = 0.xxx
================================================================================
```

## 注意事项

1. **训练时间**: 网格搜索会依次运行多个训练任务，总时间 = 单个训练时间 × tau值数量
2. **显存占用**: 确保GPU有足够显存，或使用 `--gradient_accumulation_steps` 参数
3. **中断恢复**: 如果中途中断，可以手动删除已完成的tau值，然后重新运行
4. **结果查看**: 可以通过查看JSON文件获取详细结果，或查看 `result/{data}_result_file_mlp.txt`

## 快速测试

如果想快速测试脚本是否正常工作，可以使用较少的epochs：

```bash
python scripts/grid_search_tau.py \
    --tau_values 0.05,0.07 \
    --epochs 10 \
    --no_save_checkpoint
```

## 与main_SimpleHHEA.py的关系

脚本会自动调用 `main_SimpleHHEA.py`，并设置以下参数：
- `--loss_type infonce` (必须)
- `--tau {当前搜索的tau值}` (必须)
- `--gradient_accumulation_steps {指定值}` (如果指定)
- 其他所有参数使用 `main_SimpleHHEA.py` 的默认值

