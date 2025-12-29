#!/bin/bash
# 生成结构嵌入的完整流程
# 用法：
#   bash scripts/run_structure_embedding.sh icews_wiki           # 仅生成结构嵌入
#   bash scripts/run_structure_embedding.sh icews_wiki --train   # 生成嵌入并训练模型

set -e  # 遇到错误立即退出

DATASET=${1:-icews_wiki}
TRAIN_FLAG=${2}

echo "开始为数据集 ${DATASET} 生成结构嵌入..."

# 确保在项目根目录
cd "$(dirname "$0")/.."

# 检查结构嵌入是否已存在
if [ -f "data/${DATASET}/deep_emb.txt" ]; then
    echo "✓ 检测到已存在的结构嵌入文件: data/${DATASET}/deep_emb.txt"
    FILE_SIZE=$(du -h "data/${DATASET}/deep_emb.txt" | cut -f1)
    FILE_DATE=$(ls -lh "data/${DATASET}/deep_emb.txt" | awk '{print $6, $7, $8}')
    echo "  文件大小: ${FILE_SIZE}, 生成时间: ${FILE_DATE}"
    echo "  跳过结构嵌入生成步骤（如需重新生成，请先删除该文件）"
    echo ""
else
    echo "未找到结构嵌入文件，开始生成..."
    echo ""

    # 步骤1：预处理，生成 deepwalk.data
    echo "步骤 1/3: 预处理数据..."
    python feature_perprocessing/preproccess.py --l ${DATASET}

    # 步骤2：运行 Node2Vec
    echo ""
    echo "步骤 2/3: 运行 Node2Vec（这可能需要几分钟）..."
    python feature_perprocessing/longterm/main.py \
      --input data/${DATASET}/deepwalk.data \
      --output data/${DATASET}/longterm.vec \
      --node2rel data/${DATASET}/node2rel \
      --q 0.7

    # 步骤3：提取结构嵌入
    echo ""
    echo "步骤 3/3: 提取结构嵌入..."
    python feature_perprocessing/get_deep_emb.py --path data/${DATASET}/

    echo ""
    echo "✓ 结构嵌入生成完成！"
    echo "输出文件: data/${DATASET}/deep_emb.txt"
fi

# 如果指定了 --train 参数，继续训练模型
if [ "$TRAIN_FLAG" = "--train" ]; then
    echo ""
    echo "="*60
    echo "开始训练 Simple-HHEA 模型..."
    echo "="*60

    # 默认训练参数
    CUDA=${CUDA:-0}
    LR=${LR:-0.01}
    WD=${WD:-0.001}
    GAMMA=${GAMMA:-1.0}
    EPOCHS=${EPOCHS:-1500}

    echo "训练参数："
    echo "  数据集: ${DATASET}"
    echo "  GPU: ${CUDA}"
    echo "  学习率: ${LR}"
    echo "  权重衰减: ${WD}"
    echo "  Gamma: ${GAMMA}"
    echo "  训练轮数: ${EPOCHS}"
    echo ""

    python main_SimpleHHEA.py \
        --data ${DATASET} \
        --cuda ${CUDA} \
        --lr ${LR} \
        --wd ${WD} \
        --gamma ${GAMMA} \
        --epochs ${EPOCHS}

    echo ""
    echo "✓ 训练完成！"
    echo "结果保存在: result/${DATASET}_result_file_mlp.txt"
fi

