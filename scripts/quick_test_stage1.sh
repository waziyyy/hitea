#!/bin/bash
# 快速测试阶段一训练（使用较少的epoch进行快速验证）

cd "$(dirname "$0")/.."

echo "=========================================="
echo "阶段一优化训练 - 快速测试"
echo "=========================================="
echo "使用参数："
echo "  - 训练轮数: 10 (快速测试)"
echo "  - 温度参数: 0.12"
echo "  - Warmup: 2"
echo "=========================================="
echo ""

python scripts/train_stage1_optimized.py \
    --data icews_wiki \
    --cuda 0 \
    --name_model albert-base-v2 \
    --epochs 10 \
    --tau 0.12 \
    --warmup_epochs 2 \
    --lr 0.01 \
    --loss_type infonce \
    --save_checkpoint \
    --checkpoint_dir checkpoints/stage1_quick_test

echo ""
echo "快速测试完成！"
