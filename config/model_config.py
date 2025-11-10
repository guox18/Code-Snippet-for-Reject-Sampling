"""
模型配置

统一管理所有模型的配置信息
用户可根据需要修改此文件
"""

# ============================================================================
# 推理模型配置
# ============================================================================

MODEL_CONFIG = {
    # "qwen2_7b": {
    #     "api_url": "http://10.102.243.44:30011/v1",
    #     "model_name": "model",
    #     "max_tokens": 8192,
    #     "temperature": 0.8,  # 拒绝采样推荐使用非零温度
    # },
    # "llama3_1_8b": {
    #     "api_url": "http://10.102.243.44:30012/v1",
    #     "model_name": "model",
    #     "max_tokens": 8192,
    #     "temperature": 0.8,
    # },
    "gptoss": {
        "api_url": "http://100.101.34.45:21001/v1",
        "model_name": "gptoss-120b",
        "max_tokens": 8192,
        "temperature": 0.8,
        "reasoning_effort": "high",  # oss 模型特有参数
    },
    "qwen2_5_32b": {
        "api_url": "http://100.101.130.19:21001/v1",
        "model_name": "qwen2_5_32b",
        "max_tokens": 8192,
        "temperature": 0.8,
    },
    # "r1": {
    #     "api_url": "https://10.140.213.96:1020/dsr1/v1/",
    #     "model_name": "deepseek",
    #     "max_tokens": 8192,
    #     "temperature": 0.8,
    # },
}

# ============================================================================
# 推理参数配置
# ============================================================================

INFERENCE_CONFIG = {
    "max_retries": 3,
    "max_workers": 128,
    "api_key": "token-abc123",
    "timeout": 600,
    "save_frequency": -1,  # 每处理多少条保存一次（-1 表示禁用定期保存，只在最终保存）
    "save_failed_items": False,  # 是否保存失败的项
    "auto_resume": True,  # 默认自动从断点恢复（如果存在）
}

# ============================================================================
# Judge 模型配置
# ============================================================================

JUDGE_MODEL_CONFIG = {
    "api_url": "http://10.102.240.50:30002/v1",
    "model_name": "qwen",
    "api_key": "empty",
    "max_tokens": 200,
    "temperature": 0.0,
    "timeout": 120,
}
