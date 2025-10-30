# 拒绝采样推理 Snippet

用于生成 SFT 和 DPO 训练数据的拒绝采样的样板代码。

## 特性

- ✅ 拒绝采样：对每个问题采样多次，自动筛选正确/错误答案
- ✅ 自动生成 SFT 和 DPO 格式数据
- ✅ 支持自定义 Judge 逻辑（LLM Judge 或规则 Judge）
- ✅ 断点续传：处理中断后可继续
- ✅ 高并发：支持 256+ 并发推理
- ✅ Early Stopping：获得满足条件的样本后提前停止

## 快速开始

### 1. 修改数据提取（`inference_snippet.py` 第 77-110 行）

```python
def extract_prompt_from_input(item: Dict[str, Any]) -> str:
    return item["你的问题字段"]

def extract_ground_truth(item: Dict[str, Any]) -> Any:
    return {
        "origin_question": item["你的问题字段"],
        "gold_target": item["你的答案字段"]
    }
```

### 2. 配置 Judge（`judge/llm_judge_snippet.py` 第 26-33 行）

```python
JUDGE_MODEL_CONFIG = {
    "api_url": "http://your-judge-api:port/v1",
    "model_name": "model",
    "api_key": "your-key",
    ...
}
```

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

## 输出格式

**SFT 数据**（至少 1 个正确）:
```json
{
  "instruction": "问题",
  "input": "",
  "output": "正确答案",
  "max_retries": 3
}
```

**DPO 数据**（既有正确又有错误）:
```json
{
  "instruction": "问题",
  "input": "",
  "chosen": "正确答案",
  "rejected": "错误答案",
  "max_retries": 4
}
```

## 文件结构

```
.
├── inference_snippet.py      # 主程序
├── judge/
│   ├── llm_judge_snippet.py           # Judge 实现
│   └── judge_template.j2      # Judge 提示词
├── test/
│   └── test.sh                # 测试示例
├── QUICK_START.md             # 详细使用指南
└── README.md                  # 本文件
```

## 自定义 Judge

### 使用规则 Judge

创建 `my_judge.py`:

```python
def rule_judge(model_output: str, ground_truth: dict) -> tuple:
    """规则判断"""
    expected = ground_truth.get("gold_target", "")
    is_correct = expected in model_output
    reward = 1.0 if is_correct else 0.0
    return reward, {}
```

运行时指定:
```bash
--judge_module my_judge \
--judge_function rule_judge
```

### 使用正则 Judge

```python
import re

def regex_judge(model_output: str, ground_truth: dict) -> tuple:
    """使用正则提取答案"""
    pattern = r'答案[是为]?\s*[：:]?\s*([A-D])'
    match = re.search(pattern, model_output)
    
    if not match:
        return 0.0, {"error": "no_match"}
    
    predicted = match.group(1)
    expected = ground_truth.get("gold_target", "")
    is_correct = predicted == expected
    
    return 1.0 if is_correct else 0.0, {}
```

## 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--model_name` | 推理模型名称 | 必需 |
| `--input_file` | 输入 JSONL 文件 | 必需 |
| `--output_sft` | SFT 输出文件 | 必需 |
| `--output_dpo` | DPO 输出文件 | 必需 |
| `--num_samples` | 每题采样次数 | 8 |
| `--early_stopping` | 启用早停 | True |
| `--no_early_stopping` | 禁用早停 | - |
| `--max_workers` | 并发数 | 256 |
| `--save-frequency` | 断点保存频率 | -1（禁用）|
| `--judge_module` | Judge 模块 | 必需 |
| `--judge_function` | Judge 函数 | 必需 |

## 详细文档

查看 [QUICK_START.md](QUICK_START.md) 获取更详细的使用说明。

## License

MIT

## 贡献

欢迎提 Issue 和 PR！

