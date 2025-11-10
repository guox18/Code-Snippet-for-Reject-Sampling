# Code-Snippet-for-Reject-Sampling

用于生成 SFT 和 DPO 训练数据的拒绝采样推理工具。

## 📋 目录

- [核心功能](#核心功能)
- [项目结构](#项目结构)
- [快速启动](#快速启动)
- [配置说明](#配置说明)
- [使用示例](#使用示例)

## ✨ 核心功能

- **拒绝采样**：对每个问题采样多次，根据 judge 函数判断正确性
- **Early Stopping**：获得满足条件的样本后可提前停止
- **自动生成 SFT 和 DPO 格式数据**：支持监督微调和偏好学习
- **断点续传**：处理中断后可以从上次位置继续
- **并行推理**：支持高并发多线程处理
- **统计信息**：详细的采样和 API 调用统计
- **可配置数据处理器**：支持不同数据格式的灵活适配

## 📁 项目结构

```
Code-Snippet-for-Reject-Sampling/
├── inference_RFT-DPO_snippet.py      # 拒绝采样推理主脚本 (RFT + DPO)
├── inference_batch-RFT_snippet.py    # 批量拒绝采样推理主脚本 (Batch RFT)
│
├── config/                            # 配置模块
│   ├── __init__.py
│   └── model_config.py               # 模型和推理参数配置
│
├── common/                            # 通用工具模块
│   ├── __init__.py
│   ├── api_agent.py                  # API 调用代理
│   ├── base_judge.py                 # Judge 基类
│   ├── checkpoint_manager.py         # 断点管理器
│   ├── data_processor_adapter.py     # 数据处理适配器
│   ├── judge_adapter.py              # Judge 函数适配器
│   └── multiprocess_handler.py       # 多进程处理器
│
├── tools/                             # 工具函数模块
│   ├── __init__.py
│   ├── data_extractors.py            # 数据提取函数
│   └── utils.py                      # 通用工具函数
│
├── judge_llms/                        # LLM Judge 模块
│   ├── __init__.py
│   ├── llm_judge_snippet.py          # LLM 作为 Judge 的实现
│   └── judge_template.j2             # Judge 提示词模板
│
├── judge_scripts/                     # 自定义 Judge 脚本
│   ├── __init__.py
│   └── mcq_verifier.py               # 多选题验证器
│
├── usage/                             # 使用示例和脚本
│   ├── run_rft-dpo.sh                # RFT-DPO 运行脚本
│   └── run_batch-rft.sh              # Batch RFT 运行脚本
│
├── logs/                              # 日志文件目录
├── docs/                              # 文档目录
└── LICENSE                            # 许可证文件
```

## 🚀 快速启动

### 1. 环境准备

#### 安装依赖

```bash
# 确保已安装 Python 3.8+
pip install -r requirements.txt
```

#### 配置模型

编辑 `config/model_config.py`，配置你的推理模型和 Judge 模型：

```python
MODEL_CONFIG = {
    "your_model": {
        "api_url": "http://your-api-url/v1",
        "model_name": "your-model-name",
        "max_tokens": 8192,
        "temperature": 0.8,
    },
}

JUDGE_MODEL_CONFIG = {
    "api_url": "http://your-judge-api-url/v1",
    "model_name": "judge-model-name",
    "api_key": "your-api-key",
    "max_tokens": 200,
    "temperature": 0.0,
}
```

### 2. 准备数据

#### 检查输入数据格式

确保你的输入数据是 JSONL 格式，每行一个 JSON 对象。支持的数据格式示例：

**格式 1：带 `prompt` 字段**
```json
{
  "prompt": "问题内容",
  "ground_truth": "参考答案"
}
```

**格式 2：带 `messages` 字段（OpenAI 格式）**
```json
{
  "messages": [
    {"role": "user", "content": "问题内容"}
  ],
  "ground_truth": {"answer": "参考答案"}
}
```

#### 自定义数据提取器（可选）

如果你的数据格式不同，可以在 `tools/data_extractors.py` 中添加自定义提取函数：

```python
def extract_your_prompt(item: Dict[str, Any]) -> str:
    """从你的数据格式中提取 prompt"""
    return item["your_prompt_field"]

def extract_your_ground_truth(item: Dict[str, Any]) -> Any:
    """从你的数据格式中提取 ground_truth"""
    return item["your_ground_truth_field"]
```

### 3. 创建运行脚本

#### 选项 A：RFT-DPO 模式（同时生成 SFT 和 DPO 数据）

复制并修改 `usage/run_rft-dpo.sh`：

```bash
# 创建你的运行脚本
mkdir -p scripts
cp usage/run_rft-dpo.sh scripts/run_my_task.sh
```

编辑 `scripts/run_my_task.sh`，修改以下关键参数：

```bash
# 基本配置
MODEL_NAME="your_model"                    # 对应 config/model_config.py 中的模型名
INPUT_FILE="/path/to/your/input.jsonl"    # 输入数据路径
output_dir="/path/to/your/output"         # 输出目录

# Judge 配置
JUDGE_MODULE="judge_llms.llm_judge_snippet"
JUDGE_FUNCTION="llm_as_judge_function"

# 数据处理器配置
DATA_PROCESSOR_MODULE="tools.data_extractors"
PROMPT_EXTRACTOR="extract_prompt_from_prompt_field"        # 根据你的数据格式选择
GROUND_TRUTH_EXTRACTOR="extract_ground_truth_dict"         # 根据你的数据格式选择

# 采样配置
NUM_SAMPLES=8          # 每个问题最多采样次数
MAX_WORKERS=64         # 并发线程数
```

#### 选项 B：Batch-RFT 模式（批量生成多个响应）

复制并修改 `usage/run_batch-rft.sh`：

```bash
# 创建你的运行脚本
mkdir -p scripts
cp usage/run_batch-rft.sh scripts/run_my_batch_task.sh
```

编辑 `scripts/run_my_batch_task.sh`，修改关键参数：

```bash
# 基本配置
MODEL_NAME="your_model"
INPUT_FILE="/path/to/your/input.jsonl"
output_dir="/path/to/your/output"

# 采样配置
NUM_PROMPTS=1000                   # 处理的prompt数量
MAX_SUCCESSFUL_OUTPUTS=10          # 每个prompt需要的成功输出数量
RESPONSES_PER_PROMPT=2             # 每次生成的响应数量
MAX_ATTEMPTS=8                     # 最大尝试次数
```

### 4. 运行推理

```bash
cd scripts
chmod +x run_my_task.sh
./run_my_task.sh
```

### 5. 检查输出

#### RFT-DPO 模式输出

```bash
# SFT 格式数据
{
  "instruction": "问题内容",
  "input": "",
  "output": "正确答案",
  "max_retries": 2          # 或 "passrate": 0.75
}

# DPO 格式数据
{
  "instruction": "问题内容",
  "input": "",
  "chosen": "正确答案",
  "rejected": "错误答案",
  "max_retries": 3          # 或 "passrate": 0.75
}
```

#### 查看统计信息

```bash
# 脚本执行完成后会显示详细统计
📊 拒绝采样统计:
   满足 SFT 条件 (至少1个正确): 950 条
   满足 DPO 条件 (既有正确又有错误): 850 条
   总采样次数: 5120
   平均每个问题采样: 5.12 次

📊 API 统计:
   总请求数: 5120
   成功: 5100
   失败: 20
   平均延迟: 1.23s
   总 tokens: 12,345,678
```

## ⚙️ 配置说明

### 推理参数配置

在 `config/model_config.py` 中的 `INFERENCE_CONFIG` 部分：

```python
INFERENCE_CONFIG = {
    "max_retries": 3,              # API 调用失败重试次数
    "max_workers": 128,            # 并发线程数
    "timeout": 600,                # 请求超时时间（秒）
    "save_frequency": -1,          # 断点保存频率（-1 表示只在最后保存）
    "save_failed_items": False,    # 是否保存失败的项
    "auto_resume": True,           # 是否自动从断点恢复
}
```

### 数据处理器选择

根据你的数据格式选择合适的提取器（在 `tools/data_extractors.py` 中）：

| 提取器函数 | 适用场景 |
|-----------|---------|
| `extract_prompt_from_messages` | 数据格式为 OpenAI messages 风格 |
| `extract_prompt_from_prompt_field` | 数据格式包含 `prompt` 字段 |
| `extract_ground_truth_str` | ground_truth 是字符串 |
| `extract_ground_truth_dict` | ground_truth 是字典（用于 LLM Judge） |

### Judge 函数配置

#### 使用内置 LLM Judge

```bash
JUDGE_MODULE="judge_llms.llm_judge_snippet"
JUDGE_FUNCTION="llm_as_judge_function"
```

#### 使用自定义 Judge

在 `judge_scripts/` 目录下创建你的 judge 函数：

```python
def my_custom_judge(response: str, ground_truth: Any) -> bool:
    """
    自定义 judge 函数
    
    Args:
        response: 模型生成的响应
        ground_truth: 参考答案
    
    Returns:
        bool: True 表示正确，False 表示错误
    """
    # 实现你的判断逻辑
    return response.strip() == ground_truth.strip()
```

然后在运行脚本中指定：

```bash
JUDGE_MODULE="judge_scripts.my_judge"
JUDGE_FUNCTION="my_custom_judge"
```

## 📝 使用示例

### 示例 1：基础 RFT-DPO 推理

```bash
python inference_RFT-DPO_snippet.py \
    --model_name qwen2_7b \
    --input_file data/input.jsonl \
    --output_sft results/sft.jsonl \
    --output_dpo results/dpo.jsonl \
    --num_samples 8 \
    --early_stopping \
    --judge_module judge_llms.llm_judge_snippet \
    --judge_function llm_as_judge_function \
    --data_processor_module tools.data_extractors \
    --prompt_extractor extract_prompt_from_prompt_field \
    --ground_truth_extractor extract_ground_truth_dict \
    --max_workers 64
```

### 示例 2：禁用 Early Stopping

```bash
python inference_RFT-DPO_snippet.py \
    --model_name qwen2_7b \
    --input_file data/input.jsonl \
    --output_sft results/sft.jsonl \
    --output_dpo results/dpo.jsonl \
    --num_samples 8 \
    --no_early_stopping \
    --judge_module judge_llms.llm_judge_snippet \
    --judge_function llm_as_judge_function
```

### 示例 3：断点续传

如果推理中断，只需重新运行相同的命令，程序会自动从断点恢复：

```bash
# 自动从断点恢复
python inference_RFT-DPO_snippet.py \
    --model_name qwen2_7b \
    --input_file data/input.jsonl \
    --output_sft results/sft.jsonl \
    --output_dpo results/dpo.jsonl \
    ...
```

如果想从头开始，添加 `--clear-checkpoint` 参数：

```bash
# 清除断点从头开始
python inference_RFT-DPO_snippet.py \
    --clear-checkpoint \
    ...
```

### 示例 4：Batch RFT 推理

```bash
python inference_batch-RFT_snippet.py \
    --model_name gptoss \
    --input_file data/input.jsonl \
    --output_file results/output.jsonl \
    --partial_output_file results/output_partial.jsonl \
    --num_prompts 1000 \
    --max_successful_outputs 10 \
    --responses_per_prompt 2 \
    --max_attempts 8 \
    --batch_size 100 \
    --judge_module judge_llms.llm_judge_snippet \
    --judge_function llm_as_judge_function
```

## 🔧 高级功能

### 定期保存断点

处理大量数据时，可以设置定期保存断点：

```bash
python inference_RFT-DPO_snippet.py \
    --save-frequency 100 \
    ...
```

这会每处理 100 条数据保存一次断点。

### 保存失败项

如果需要记录失败的项目以便后续分析：

在 `config/model_config.py` 中设置：
```python
INFERENCE_CONFIG = {
    "save_failed_items": True,
}
```

失败的项目会保存到 `<output_file>_failed.jsonl`。

## 📊 输出数据格式

### SFT 格式

```json
{
  "instruction": "解决以下数学问题：2+2=?",
  "input": "",
  "output": "2+2=4",
  "max_retries": 1
}
```

### DPO 格式

```json
{
  "instruction": "解决以下数学问题：2+2=?",
  "input": "",
  "chosen": "2+2=4",
  "rejected": "2+2=5",
  "max_retries": 2
}
```

## ⚠️ 注意事项

1. **API 配置**：确保 `config/model_config.py` 中的 API URL 和模型名称正确
2. **数据格式**：根据你的数据格式选择合适的数据提取器
3. **并发数**：根据你的 API 服务能力调整 `max_workers` 参数
4. **断点文件**：断点文件保存在输出目录，文件名为 `<output_file>_checkpoint.json`
5. **资源清理**：推理完成后会自动清理资源和临时文件

## 📄 许可证

详见 [LICENSE](LICENSE) 文件。

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

---

**Happy Sampling! 🎉**

