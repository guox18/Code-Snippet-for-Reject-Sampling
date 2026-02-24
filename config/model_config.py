"""
模型配置

统一管理所有模型的配置信息
用户可根据需要修改此文件
"""

# ============================================================================
# 推理模型配置
# ============================================================================

MODEL_CONFIG = {
    # "gptoss": {
    #     "api_url": "http://10.102.250.84:30120/v1",
    #     "model_name": "gptoss-120b",
    #     "max_tokens": 8192,
    #     "temperature": 0.8,
    #     "reasoning_effort": "high",  # oss 模型特有参数
    # },
    "qwen2_5_32b": {
        "api_url": "http://100.100.157.69:8004/v1",
        "model_name": "qwen2_5_32b",
        "max_tokens": 8192,
        "temperature": 0.8,
    },
    "dv31": {
        "api_url": "http://10.102.250.84:21001/v1",
        "model_name": "dv31",
        "max_tokens": 8192,
        "temperature": 1.2,
    },
    "dv31_local": {
        "api_url": "http://127.0.0.1:30001/v1",
        "model_name": "dv31",
        "max_tokens": 8192,
        "temperature": 1.2,
    },
    # "r1": {
    #     "api_url": "https://10.140.213.96:1020/dsr1/v1/",
    #     "model_name": "deepseek",
    #     "max_tokens": 8192,
    #     "temperature": 0.8,
    # },
}

# ============================================================================
# Judge 模型配置
# ============================================================================

JUDGE_MODEL_CONFIG = {
    "api_url": "http://100.100.157.69:8004/v1",
    "api_key": "token-abc123",  # 添加 API key
    "model_name": "qwen2_5_32b",
    "max_tokens": 8192,
    "temperature": 0.8,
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
