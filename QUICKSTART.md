# 🚀 快速开始指南

本指南帮助你在 5 分钟内开始使用拒绝采样工具。

## 📦 1. 克隆项目

```bash
git clone https://github.com/your-username/Code-Snippet-for-Reject-Sampling.git
cd Code-Snippet-for-Reject-Sampling
```

## 🔧 2. 配置环境

### 安装依赖

```bash
pip install -r requirements.txt
```

### 配置模型

编辑 `config/model_config.py`：

```python
MODEL_CONFIG = {
    "your_model": {
        "api_url": "http://your-api-url/v1",
        "model_name": "your-model-name",
        # ... 其他配置
    },
}
```

## 📝 3. 准备数据

将你的数据文件放在合适的位置，例如：

```bash
mkdir -p ../data
# 将你的数据文件复制到 ../data/input.jsonl
```

数据格式示例：

```json
{"prompt": "你的问题", "ground_truth": "参考答案"}
```

## 🎯 4. 配置并运行

### 复制模板脚本

```bash
mkdir -p scripts
cp usage/run_rft-dpo.sh scripts/my_task.sh
```

### 修改配置

编辑 `scripts/my_task.sh`，主要修改以下几处：

```bash
# 1. 模型名称（对应 config/model_config.py 中的配置）
MODEL_NAME="your_model"

# 2. 输入文件路径
INPUT_FILE="${PROJECT_ROOT}/../data/input.jsonl"

# 3. 输出目录
output_dir="${PROJECT_ROOT}/../results/output"

# 4. 根据你的数据格式选择提取器
PROMPT_EXTRACTOR="extract_prompt_from_prompt_field"
GROUND_TRUTH_EXTRACTOR="extract_ground_truth_dict"
```

### 运行脚本

```bash
cd scripts
chmod +x my_task.sh
./my_task.sh
```

## 📊 5. 查看结果

运行完成后，在输出目录中会生成：

- `sft.jsonl` - SFT 训练数据
- `dpo.jsonl` - DPO 训练数据

## 💡 路径配置说明

脚本中的路径变量：

- `SCRIPT_DIR` - 脚本所在目录（自动识别）
- `PROJECT_ROOT` - 项目根目录（自动识别）
- `INPUT_FILE` - 输入文件路径（需要配置）
- `output_dir` - 输出目录（需要配置）

### 路径配置示例

**示例 1: 数据在项目外部**（推荐，避免污染项目目录）

```bash
INPUT_FILE="${PROJECT_ROOT}/../data/input.jsonl"
output_dir="${PROJECT_ROOT}/../results/output"
```

**示例 2: 数据在项目内部**

```bash
INPUT_FILE="${PROJECT_ROOT}/data/input.jsonl"
output_dir="${PROJECT_ROOT}/results/output"
```

**示例 3: 使用绝对路径**

```bash
INPUT_FILE="/path/to/your/data/input.jsonl"
output_dir="/path/to/your/results/output"
```

## 🔍 常见问题

### Q1: 脚本提示找不到文件

**A:** 检查 `INPUT_FILE` 路径是否正确。可以使用绝对路径来确保路径正确：

```bash
INPUT_FILE="/绝对路径/到/你的/数据文件.jsonl"
```

### Q2: 如何从断点恢复？

**A:** 直接重新运行相同的脚本即可自动恢复。如果要从头开始，在脚本中添加：

```bash
CLEAR_CHECKPOINT="--clear_checkpoint"
```

### Q3: 如何调整并发数？

**A:** 修改脚本中的 `MAX_WORKERS` 参数：

```bash
MAX_WORKERS=32  # 根据你的 API 服务能力调整
```

### Q4: 数据格式不匹配怎么办？

**A:** 在 `tools/data_extractors.py` 中添加自定义提取函数，然后在脚本中指定：

```bash
PROMPT_EXTRACTOR="your_custom_extractor"
GROUND_TRUTH_EXTRACTOR="your_ground_truth_extractor"
```

## 📚 更多信息

详细使用说明请参考 [README.md](README.md)

---

**祝使用愉快！如有问题欢迎提 Issue。** 🎉

