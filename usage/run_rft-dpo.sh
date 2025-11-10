#!/bin/bash
# 测试 RFT-DPO 拒绝采样推理

set -e

echo "=========================================="
echo "测试 RFT-DPO 拒绝采样推理"
echo "=========================================="

# ============================================================================
# 配置参数
# ============================================================================
MODEL_NAME="qwen2_7b"
INPUT_FILE="/mnt/shared-storage-user/songdemin/user/guoxu/workspace/budget_assign/data_sample/data/nemo2/stem_parsed.jsonl"

output_dir="/mnt/shared-storage-user/songdemin/user/guoxu/workspace/budget_assign/data_sample/results/qwen2_7b"

# Judge 配置
JUDGE_MODULE="judge_llms.llm_judge_snippet"
JUDGE_FUNCTION="llm_as_judge_function"

# 数据处理器配置（可选，如果不设置则使用默认值）
DATA_PROCESSOR_MODULE="tools.data_extractors"              # 数据处理函数所在模块
PROMPT_EXTRACTOR="extract_prompt_from_prompt_field"        # 提取 prompt 的函数
GROUND_TRUTH_EXTRACTOR="extract_ground_truth_dict"         # 提取 ground_truth 的函数

# 采样配置
NUM_SAMPLES=8
MAX_WORKERS=64

# 清理旧的输出目录（可选：如果需要从头开始）
if [ -d "$output_dir" ]; then
    echo "⚠️  检测到已存在的输出目录: $output_dir"
    read -p "是否删除并重新开始？(y/n): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "🗑️  删除旧的输出目录..."
        rm -rf "$output_dir"
        echo "✅ 已删除"
    else
        echo "⏭️  保留现有目录，继续执行..."
    fi
fi

# 确保输出目录存在
mkdir -p "$output_dir"
OUTPUT_SFT="${output_dir}/sft.jsonl"
OUTPUT_DPO="${output_dir}/dpo.jsonl"

# ============================================================================
# 运行拒绝采样推理
# ============================================================================
echo ""
echo "输入文件: $INPUT_FILE"
echo "输出目录: $output_dir"
echo "模型: $MODEL_NAME"
echo "采样次数: $NUM_SAMPLES"
echo "=========================================="
echo ""
echo "运行测试..."

cd /mnt/shared-storage-user/songdemin/user/guoxu/workspace/budget_assign/data_sample/Code-Snippet-for-Reject-Sampling/scripts/
python ../inference_RFT-DPO_snippet.py \
    --model_name "$MODEL_NAME" \
    --input_file "$INPUT_FILE" \
    --output_sft "$OUTPUT_SFT" \
    --output_dpo "$OUTPUT_DPO" \
    --num_samples "$NUM_SAMPLES" \
    --early_stopping \
    --judge_module "$JUDGE_MODULE" \
    --judge_function "$JUDGE_FUNCTION" \
    --data_processor_module "$DATA_PROCESSOR_MODULE" \
    --prompt_extractor "$PROMPT_EXTRACTOR" \
    --ground_truth_extractor "$GROUND_TRUTH_EXTRACTOR" \
    --max_workers "$MAX_WORKERS"

echo ""
echo "=========================================="
echo "测试完成！"
echo "=========================================="
echo ""

# 显示结果
if [ -f "$OUTPUT_SFT" ]; then
    sft_count=$(wc -l < "$OUTPUT_SFT")
    echo "✅ SFT 数据: $OUTPUT_SFT (共 $sft_count 条)"
    if [ $sft_count -gt 0 ]; then
        echo "示例："
        head -n 1 "$OUTPUT_SFT" | python -m json.tool
    fi
else
    echo "❌ SFT 数据未生成"
fi

echo ""

if [ -f "$OUTPUT_DPO" ]; then
    dpo_count=$(wc -l < "$OUTPUT_DPO")
    echo "✅ DPO 数据: $OUTPUT_DPO (共 $dpo_count 条)"
    if [ $dpo_count -gt 0 ]; then
        echo "示例："
        head -n 1 "$OUTPUT_DPO" | python -m json.tool
    fi
else
    echo "⚠️  DPO 数据未生成"
fi

echo ""
