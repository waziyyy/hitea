#!/bin/bash
# 阶段一优化训练脚本
# 快速测试用

cd "$(dirname "$0")/.."

# 默认参数
DATA=${DATA:-icews_wiki}
CUDA=${CUDA:-0}
EPOCHS=${EPOCHS:-20}
TAU=${TAU:-0.12}
WARMUP=${WARMUP:-2}
LR=${LR:-0.01}
NAME_MODEL=${NAME_MODEL:-albert-base-v2}

echo "=========================================="
echo "阶段一优化训练"
echo "=========================================="
echo "数据集: $DATA"
echo "训练轮数: $EPOCHS"
echo "温度参数: $TAU"
echo "Warmup轮数: $WARMUP"
echo "学习率: $LR"
echo "名称模型: $NAME_MODEL"
echo "=========================================="
echo ""

python scripts/train_stage1_optimized.py \
    --data $DATA \
    --cuda $CUDA \
    --epochs $EPOCHS \
    --tau $TAU \
    --warmup_epochs $WARMUP \
    --lr $LR \
    --name_model $NAME_MODEL \
    --loss_type infonce \
    --save_checkpoint \
    --checkpoint_dir checkpoints/stage1_optimized

echo ""
echo "训练完成！"

