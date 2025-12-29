#!/bin/bash
# 检查LLM提取进度

LOG_FILE="logs/distractor_llm_full.log"

if [ ! -f "$LOG_FILE" ]; then
    echo "日志文件不存在: $LOG_FILE"
    exit 1
fi

echo "=== 当前进度 ==="
tail -5 "$LOG_FILE"

echo ""
echo "=== 已处理的实体数 ==="
grep -c "提取了.*个三元组" "$LOG_FILE" 2>/dev/null || echo "0"

echo ""
echo "=== 最近的提取信息 ==="
grep "提取了.*个三元组" "$LOG_FILE" | tail -5

echo ""
echo "=== 错误信息 ==="
grep -i "error\|warning\|失败" "$LOG_FILE" | tail -5

echo ""
echo "=== 实时监控（按Ctrl+C退出）==="
tail -f "$LOG_FILE"




