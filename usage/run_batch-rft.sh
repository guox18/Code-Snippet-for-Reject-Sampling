#!/bin/bash
# 测试 batch-RFT

set -e

echo "=========================================="
echo "测试 batch-RFT"
echo "=========================================="

# ==================== 配置参数 ====================
# 基本路径配置
MODEL_NAME="gptoss"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# 使用相对路径配置（相对于项目根目录）
INPUT_FILE="${PROJECT_ROOT}/../data/nemo2/stem_parsed.jsonl"
output_dir="${PROJECT_ROOT}/../results/gptoss"


# # Python脚本参数配置
# NUM_PROMPTS=30000                   # 处理的prompt数量
# MAX_SUCCESSFUL_OUTPUTS=10           # 每个prompt需要的成功输出数量
# RESPONSES_PER_PROMPT=2              # 每次生成的响应数量
# MAX_ATTEMPTS=8                     # 最大尝试次数
# EARLY_STOP_ATTEMPTS=2              # 早停尝试次数
# BATCH_SIZE=100                    # 批处理大小
# SAVE_FREQUENCY=2000                 # 保存频率
# MAX_WORKERS=256                     # 最大工作线程数

# 快速测试
NUM_PROMPTS=30000                   # 处理的prompt数量
MAX_SUCCESSFUL_OUTPUTS=10           # 每个prompt需要的成功输出数量
RESPONSES_PER_PROMPT=2              # 每次生成的响应数量
MAX_ATTEMPTS=8                     # 最大尝试次数
EARLY_STOP_ATTEMPTS=2              # 早停尝试次数
BATCH_SIZE=20                    # 批处理大小
SAVE_FREQUENCY=2000                 # 保存频率
MAX_WORKERS=256                     # 最大工作线程数

# Judge配置
JUDGE_MODULE="judge_llms.llm_judge_snippet"
JUDGE_FUNCTION="llm_as_judge_function"

# 数据处理器配置（可选，如果不设置则使用默认值）
DATA_PROCESSOR_MODULE="tools.data_extractors"              # 数据处理函数所在模块
PROMPT_EXTRACTOR="extract_prompt_from_messages"            # 提取 prompt 的函数
GROUND_TRUTH_EXTRACTOR="extract_ground_truth_dict"       # 提取 ground_truth 的函数

# 其他标志
CLEAR_CHECKPOINT="--clear_checkpoint"  # 设置为空字符串则不清除checkpoint
# ================================================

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
OUTPUT_FILE="${output_dir}/nemo2_stem_parsed.jsonl"
PARTIAL_FILE="${output_dir}/nemo2_stem_parsed_partial.jsonl"

# 切换到 usage 目录（脚本所在目录）
cd "$SCRIPT_DIR"
python ../inference_batch-RFT_snippet.py \
    --model_name $MODEL_NAME \
    --input_file $INPUT_FILE \
    --output_file $OUTPUT_FILE \
    --partial_output_file $PARTIAL_FILE \
    --num_prompts $NUM_PROMPTS \
    --max_successful_outputs $MAX_SUCCESSFUL_OUTPUTS \
    --responses_per_prompt $RESPONSES_PER_PROMPT \
    --max_attempts $MAX_ATTEMPTS \
    --early_stop_attempts $EARLY_STOP_ATTEMPTS \
    --batch_size $BATCH_SIZE \
    --save_frequency $SAVE_FREQUENCY \
    --max_workers $MAX_WORKERS \
    --judge_module $JUDGE_MODULE \
    --judge_function $JUDGE_FUNCTION \
    --data_processor_module $DATA_PROCESSOR_MODULE \
    --prompt_extractor $PROMPT_EXTRACTOR \
    --ground_truth_extractor $GROUND_TRUTH_EXTRACTOR \
    $CLEAR_CHECKPOINT

echo ""
echo "=========================================="
echo "测试完成！"
echo "=========================================="
echo ""

# 显示结果
if [ -f $OUTPUT_FILE ]; then
    complete_count=$(wc -l < $OUTPUT_FILE)
    echo "✅ 完整结果: $OUTPUT_FILE (共 $complete_count 条)"
    echo "示例："
    head -n 1 $OUTPUT_FILE | python -m json.tool
else
    echo "⚠️  没有完整结果"
fi

echo ""

if [ -f $PARTIAL_FILE ]; then
    partial_count=$(wc -l < $PARTIAL_FILE)
    echo "⚠️  部分/失败结果: $PARTIAL_FILE (共 $partial_count 条)"
    if [ $partial_count -gt 0 ]; then
        echo "示例："
        head -n 1 $PARTIAL_FILE | python -m json.tool
    fi
else
    echo "✅ 没有部分/失败结果"
fi

echo ""
