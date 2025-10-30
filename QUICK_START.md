# 拒绝采样快速上手指南

拒绝采样推理 = 对每个问题采样多次 + Judge 判断正确性 + 输出 SFT/DPO 数据

## 快速开始（3 步）

### 1. 修改数据提取函数

编辑 `inference_snippet.py`：

```python
def extract_prompt_from_input(item: Dict[str, Any]) -> str:
    return item["question"]  # 改成你的字段名

def extract_ground_truth(item: Dict[str, Any]) -> Any:
    return {
        "origin_question": item["question"],  # 改成你的字段名
        "gold_target": item["answer"]         # 改成你的字段名
    }
```

### 2. 修改 Judge 配置

编辑 `judge/llm_judge_snippet.py`：

```python
JUDGE_MODEL_CONFIG = {
    "api_url": "http://your-api:port/v1",  # 修改
    "model_name": "model",
    "api_key": "your-key",                 # 修改
    "max_tokens": 1024,
    "temperature": 0.0,
}
```

可选修改：
- Judge 提示词：编辑 `judge/judge_template.j2`
- Judge 输出解析：修改 `parse_judge_output()` 函数
- 模型输出裁剪：修改 `clip_thinking()` 函数

### 3. 运行

```bash
python inference_snippet.py \
    --model_name qwen2_7b \
    --input_file input.jsonl \
    --output_sft output_sft.jsonl \
    --output_dpo output_dpo.jsonl \
    --num_samples 8 \
    --early_stopping \
    --judge_module judge.llm_judge_snippet \
    --judge_function llm_as_judge_function
```

## 参数说明

### 必需参数
- `--model_name`: 模型名称
- `--input_file`: 输入 JSONL 文件
- `--output_sft`: SFT 输出文件
- `--output_dpo`: DPO 输出文件
- `--judge_module`: judge 模块（固定 `judge.llm_judge_snippet`）
- `--judge_function`: judge 函数（固定 `llm_as_judge_function`）

### 可选参数
- `--num_samples N`: 每个问题采样次数（默认 8）
- `--early_stopping`: 启用早停（获得正确/错误答案后立即停止，默认）
- `--no_early_stopping`: 禁用早停，固定采样 N 次
- `--max_workers N`: 并发数（默认 256）
- `--save-frequency N`: 每 N 条保存断点

## 输出格式

**SFT 数据**（至少 1 个正确）：
```json
{
  "instruction": "问题",
  "input": "",
  "output": "第一个正确答案",
  "max_retries": 3  // 或 "passrate": 0.75
}
```

**DPO 数据**（既有正确又有错误）：
```json
{
  "instruction": "问题",
  "input": "",
  "chosen": "第一个正确答案",
  "rejected": "第一个错误答案",
  "max_retries": 4  // 或 "passrate": 0.5
}
```

## 常见场景

### 不使用 LLM Judge

创建 `my_judge.py`：

```python
def rule_based_judge(model_output: str, ground_truth: dict) -> tuple:
    expected = ground_truth.get("gold_target", "")
    is_correct = expected in model_output
    return (1.0 if is_correct else 0.0), {"method": "rule"}
```

运行：
```bash
--judge_module my_judge --judge_function rule_based_judge
```


### 大规模任务 （启用断点）

```bash
python inference_snippet.py \
    --input_file large.jsonl \
    --save-frequency 50 \
    ...
```

## 故障排查

## Judge 函数要求

- 输入：`(model_output: str, ground_truth: dict)`
- 输出：`(float, dict)` 或 `bool`
  - float > 0.5 视为正确
  - float ≤ 0.5 视为错误

就这么简单！🚀
