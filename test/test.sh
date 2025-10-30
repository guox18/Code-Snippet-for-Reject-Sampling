#!/bin/bash

# 拒绝采样推理测试示例
# 使用前请修改以下配置

cd "$(dirname "$0")/.."

# ============================================================================
# 配置区域 - 根据实际情况修改
# ============================================================================

# 输入文件路径（修改为你的数据路径）
INPUT_FILE="your/input/data.jsonl"

# 输出目录
OUTPUT_DIR="./test/output"
mkdir -p "$OUTPUT_DIR"

# 模型名称（需要在 inference_snippet.py 的 MODEL_CONFIG 中配置）
MODEL_NAME="qwen2_7b"

# Judge 配置
JUDGE_MODULE="judge.llm_judge_snippet"
JUDGE_FUNCTION="llm_as_judge_function"

# 采样配置
NUM_SAMPLES=8
MAX_WORKERS=64

# ============================================================================
# 测试示例
# ============================================================================

echo "=========================================="
echo "拒绝采样推理测试"
echo "=========================================="
echo "输入文件: $INPUT_FILE"
echo "输出目录: $OUTPUT_DIR"
echo "模型: $MODEL_NAME"
echo "采样次数: $NUM_SAMPLES"
echo "=========================================="

# 示例 1: 启用 early stopping（推荐）
echo ""
echo "运行测试..."
python inference_snippet.py \
    --model_name "$MODEL_NAME" \
    --input_file "$INPUT_FILE" \
    --output_sft "${OUTPUT_DIR}/sft.jsonl" \
    --output_dpo "${OUTPUT_DIR}/dpo.jsonl" \
    --num_samples "$NUM_SAMPLES" \
    --early_stopping \
    --judge_module "$JUDGE_MODULE" \
    --judge_function "$JUDGE_FUNCTION" \
    --max_workers "$MAX_WORKERS"

echo ""
echo "=========================================="
echo "测试完成！"
echo "=========================================="

# 检查输出
if [ -f "${OUTPUT_DIR}/sft.jsonl" ]; then
    sft_count=$(wc -l < "${OUTPUT_DIR}/sft.jsonl")
    echo "✅ SFT 数据: $sft_count 条"
else
    echo "❌ SFT 数据未生成"
fi

if [ -f "${OUTPUT_DIR}/dpo.jsonl" ]; then
    dpo_count=$(wc -l < "${OUTPUT_DIR}/dpo.jsonl")
    echo "✅ DPO 数据: $dpo_count 条"
else
    echo "❌ DPO 数据未生成"
fi

echo ""
echo "输出文件位置: $OUTPUT_DIR"

# ============================================================================
# 其他测试场景（可选）
# ============================================================================

# 禁用 early stopping（固定采样次数）
: <<'COMMENT'
python inference_snippet.py \
    --model_name "$MODEL_NAME" \
    --input_file "$INPUT_FILE" \
    --output_sft "${OUTPUT_DIR}/sft_no_early.jsonl" \
    --output_dpo "${OUTPUT_DIR}/dpo_no_early.jsonl" \
    --num_samples "$NUM_SAMPLES" \
    --no_early_stopping \
    --judge_module "$JUDGE_MODULE" \
    --judge_function "$JUDGE_FUNCTION" \
    --max_workers "$MAX_WORKERS"
COMMENT

# 启用断点保存（大规模任务）
: <<'COMMENT'
python inference_snippet.py \
    --model_name "$MODEL_NAME" \
    --input_file "$INPUT_FILE" \
    --output_sft "${OUTPUT_DIR}/sft_large.jsonl" \
    --output_dpo "${OUTPUT_DIR}/dpo_large.jsonl" \
    --num_samples "$NUM_SAMPLES" \
    --early_stopping \
    --judge_module "$JUDGE_MODULE" \
    --judge_function "$JUDGE_FUNCTION" \
    --max_workers "$MAX_WORKERS" \
    --save-frequency 50
COMMENT
