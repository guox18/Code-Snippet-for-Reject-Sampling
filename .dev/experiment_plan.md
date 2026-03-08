# 合成数据传导效率实验方案

## 0. 研究目标

固定信息源（教师模型 dv31 + SuperGPQA 种子题），通过不同的合成数据范式，画 scaling curve，回答：
1. **天花板**：合成数据的收益上限在哪？
2. **尺子**：不同合成范式的传导效率有什么差异？

---

## 1. 实验总览

| 编号 | 方法 | 核心变量 | 数据来源 | Scaling 维度 |
|------|------|----------|----------|--------------|
| **M0** | RFT (T=1.2) | baseline | 已有 | r1→r32 (response 数/题) |
| **M1** | RFT (T=0.6) | 采样温度↓ | 重跑 RFT | r1→r32 |
| **M2** | Embedding 精选 (from M0-r32) | 多样性选择 | M0 后处理 | 等效 r4, r8, r16 |
| **M3** | Persona-driven RFT (T=1.2) | persona 注入 | 重跑 RFT | r1→r32 |
| **M4** | Evol-Instruct + RFT (T=1.2) | 问题端扩展 | 先 evolve 再 RFT | 问题倍数 × response 数 |

### 共同设定

| 维度 | 值 |
|------|-----|
| 领域 | **mathematics**, **law** |
| 教师模型 | dv31_local (`http://10.102.250.84:21001/v1`, temperature 按方法指定) |
| 学生模型 | **qwen2_7b_none**, **llama3_1_8b_none** |
| Judge 模型 | qwen2_5_32b (`http://100.100.157.69:8004/v1`, temperature=0.8) |
| 评测 | gbench (pass@1, mean@8, pass@8, all@8) |
| 训练 | xpuyu, CHAT_TEMPLATE=None, epoch=8, 中间 checkpoint 保存 |
| r 级别 | r1, r2, r4, r8, r16, r32 |

### 种子数据

来自 `data/supergpqa/{mathematics,law}/rft_train.jsonl`。

| 领域 | train 题数 |
|------|-----------|
| mathematics | 1833 |
| law | ~600 (待确认) |

---

## 2. M0 — RFT Baseline (T=1.2)

**状态**：已完成。数据在 `results/supergpqa/{mathematics,law}/dv31_local/`。

### 参数

| 参数 | 值 |
|------|-----|
| MODEL_NAME | dv31_local |
| temperature | 1.2 |
| RESPONSES_PER_PROMPT | 32 (目标每题收集 32 条正确 response) |
| MAX_ATTEMPTS | 64+ |
| RESPONSE_COUNTS | 1,2,4,8,16,32 |

### 产出

- `results/supergpqa/{domain}/dv31_local/rft/complete.jsonl`
- `results/supergpqa/{domain}/dv31_local/sft_sets/r{1,2,4,8,16,32}/train.jsonl`

---

## 3. M1 — RFT 低温 (T=0.6)

### 动机

温度控制采样多样性。高温 (1.2) 产出多样但可能含更多噪声的 response；低温 (0.6) 产出更集中但更确定的 response。比较两者的 scaling curve 可以回答：**采样多样性对传导效率是正面还是负面的？**

### 实现

在 `config/model_config.py` 中新增配置：

```python
"dv31_local_t06": {
    "api_url": "http://10.102.250.84:21001/v1",
    "model_name": "dv31",
    "max_tokens": 8192,
    "temperature": 0.6,
},
```

其余与 M0 完全一致：同样的种子数据、同样的 RESPONSES_PER_PROMPT=32、同样的 judge。

### 输出路径

```
results/supergpqa/{domain}/dv31_local_t06/rft/complete.jsonl
results/supergpqa/{domain}/dv31_local_t06/sft_sets/r{1,2,4,8,16,32}/train.jsonl
```

### 预期代价

- RFT 推理：与 M0 相当（低温可能正确率更高，尝试次数更少）
- 训练：2 领域 × 2 模型 × 6 r 级别 = 24 次训练
- 评测：24 次 gbench

---

## 4. M2 — Embedding 精选 (从 M0-r32 池中筛选)

### 动机

核心问题：**同等数据量下，从大池子精选 vs 随机采样，哪种传导效率更高？**

对比方式：
- M0 的 r4 = 每题取前 4 条 response（随机/顺序采样）
- M2 的等效 r4 = 从 r32 池中用 embedding 去重筛选，平均每题保留 ~4 条最多样的 response

### 实现步骤

#### Step 1：对 M0 的 r32 complete.jsonl 计算 embedding

对每条 response 文本用 sentence embedding 模型（如 `bge-large-zh-v1.5` 或 `e5-large-v2`）编码。

输入：`results/supergpqa/{domain}/dv31_local/rft/complete.jsonl`
输出：`results/supergpqa/{domain}/dv31_local/embeddings/response_embeddings.npy` + index 映射

#### Step 2：按阈值去重

对每个问题的 response 集合（最多 32 条），做 **贪心去重**：
1. 初始化保留集 S = {第 1 条 response}
2. 遍历剩余 response，如果与 S 中所有已选 response 的 cosine similarity 均 < threshold，则加入 S
3. 否则跳过

不同阈值产出不同精选子集。

#### Step 3：阈值预分析

先做一轮预分析（不需要训练）：
- 在 threshold = [0.80, 0.85, 0.90, 0.95, 0.98] 下，统计每题平均保留 response 数
- 画 "threshold vs avg_responses_per_question" 曲线
- 选择 3 个阈值点，使平均保留数分别接近 ~4, ~8, ~16（即等效 r4, r8, r16）

#### Step 4：转换为 SFT 数据

对选定阈值的精选子集，调用现有的 convert 逻辑生成 SFT 训练集。注意：
- 每题保留的 response 数量不均匀（这是预期行为）
- 记录每题实际保留数的分布统计（均值、中位数、min、max）

#### 输出路径

```
results/supergpqa/{domain}/dv31_local/embedding_select/
    response_embeddings.npy
    threshold_analysis.json          # 预分析结果
    t{threshold}/
        selected_complete.jsonl      # 精选后的 complete 数据
        stats.json                   # 每题保留数统计
        sft_sets/train.jsonl         # SFT 训练数据（无 r 级别，直接用全部精选数据）
```

### 对比逻辑

| M0 | M2 | 等效数据量 | 差异 |
|----|-----|-----------|------|
| r4 (随机前 4 条/题) | t=T1 (精选后平均 ~4 条/题) | ~相同 | 精选 vs 随机 |
| r8 (随机前 8 条/题) | t=T2 (精选后平均 ~8 条/题) | ~相同 | 精选 vs 随机 |
| r16 (随机前 16 条/题) | t=T3 (精选后平均 ~16 条/题) | ~相同 | 精选 vs 随机 |

### 预期代价

- Embedding 计算：一次性，几分钟
- 训练：2 领域 × 2 模型 × 3 阈值 = 12 次训练
- 评测：12 次 gbench
- **无 RFT 推理成本**

---

## 5. M3 — Persona-driven RFT (T=1.2)

### 动机

用 persona 注入增加 response 多样性的另一个轴：不是通过温度（随机性），而是通过视角（结构化多样性）。**结构化多样性 vs 随机多样性，谁的传导效率更高？**

### Persona 来源

使用 PersonaHub 数据集：`proj-persona/PersonaHub`，子集 `elite_persona`（约 200k 条 persona 描述）。

从 HuggingFace 下载后，每次 RFT 调用随机采样一个 persona。

### Prompt 改造

当前 M0 的 prompt 结构（无 system prompt）：

```
messages = [
    {"role": "user", "content": "<MCQ prompt>"}
]
```

M3 改为加入 system prompt：

```
messages = [
    {"role": "system", "content": "You are {persona_description}. Answer the following question based on your expertise."},
    {"role": "user", "content": "<MCQ prompt>"}
]
```

每次采样不同的 persona，使得同一题的多条 response 来自不同"视角"。

### 实现

1. 下载 PersonaHub `elite_persona` 到 `data/persona_hub/elite_persona.jsonl`
2. 修改 RFT 推理脚本，支持 `--persona-file` 参数：
   - 加载 persona 列表
   - 每次 API 调用前随机采样一个 persona
   - 注入 system prompt
3. 其余参数与 M0 完全一致（T=1.2, RESPONSES_PER_PROMPT=32, 同一 judge）

### 输出路径

```
results/supergpqa/{domain}/dv31_local_persona/rft/complete.jsonl
results/supergpqa/{domain}/dv31_local_persona/sft_sets/r{1,2,4,8,16,32}/train.jsonl
```

### 预期代价

- RFT 推理：与 M0 相当（每次 API 调用多一个 system message，token 开销略增）
- 训练：2 领域 × 2 模型 × 6 r 级别 = 24 次训练
- 评测：24 次 gbench

---

## 6. M4 — Evol-Instruct + RFT (T=1.2)

### 动机

M0/M1/M3 都是固定题目集合、在 response 端扩展。M4 在**问题端**扩展——通过进化原始种子题目生成新问题，再对所有问题做 RFT。

核心对比：**同等总样本量下，"少题多解" vs "多题少解"，哪个传导效率更高？**

### 两阶段流程

#### Phase 1：问题进化（Evolve Questions）

**输入**：`data/supergpqa/{domain}/rft_train.jsonl` 中的种子题目

**进化方法**：对每个种子题，调用教师模型生成相关但不同的新题目。

进化 Prompt（简化版）：

```
Given the following multiple-choice question from the domain of {field}:

---
{original_question_with_options}
---

Generate a NEW multiple-choice question that:
- Tests a related but DIFFERENT knowledge point within the same subfield ({subfield})
- Has the same difficulty level ({difficulty})
- Has {num_options} options with exactly one correct answer
- Is NOT a paraphrase of the original question

Output format:
Question: <your new question>
Options:
A. <option A>
B. <option B>
...
Answer: <correct option letter>
Explanation: <brief explanation of why the answer is correct>
```

**去重**：对每个生成的问题，用教师模型做 LLM judge 判断是否与原始题目过于相似。如果相似则丢弃，最多重试 3 次。

去重 Judge Prompt：

```
Are the following two questions testing essentially the same knowledge point?

Question 1: {original_question}
Question 2: {generated_question}

Answer "YES" if they are essentially the same question (just rephrased), "NO" if they test different knowledge points.
```

**问题倍数**：
- 1x：原始种子题（= M0 的种子集）
- 2x：原始种子题 + 每题进化 1 个新题
- 4x：原始种子题 + 每题进化 3 个新题

#### Phase 2：对所有题目做 RFT

对 1x/2x/4x 三个题目集，分别跑 RFT（与 M0 参数一致），每题收集 8 条正确 response。

注意：这里 response 数上限设为 8（不是 32），因为问题数量已经扩展了，总样本量 = 问题数 × response 数。

#### Scaling 矩阵

| 问题倍数 | response/题 | 等效总样本量（以 math 为例，~1833 种子题） |
|----------|------------|-------------------------------------------|
| 1x (1833题) | r1,r2,r4,r8 | 1833, 3666, 7332, 14664 |
| 2x (3666题) | r1,r2,r4,r8 | 3666, 7332, 14664, 29328 |
| 4x (7332题) | r1,r2,r4,r8 | 7332, 14664, 29328, 58656 |

关键等量对比：
- **1x × r8** vs **4x × r2**（总样本量 ~14664）——同量，一个在回答端扩展，一个在问题端扩展
- **1x × r4** vs **2x × r2**（总样本量 ~7332）——同上

### 输出路径

```
results/supergpqa/{domain}/evol_instruct/
    evolved_questions_2x.jsonl       # 进化后的题目集（2x）
    evolved_questions_4x.jsonl       # 进化后的题目集（4x）
    evolve_log.json                  # 进化过程日志（生成数、去重数、重试数）
    
results/supergpqa/{domain}/dv31_local_evol_{multiplier}x/
    rft/complete.jsonl
    sft_sets/r{1,2,4,8}/train.jsonl
```

### 预期代价

- Phase 1（问题进化）：每题 1-3 次教师调用 × 种子题数 × 2 领域。以 math 1833 题、4x 为例，需要 ~5500 次教师调用 + ~5500 次 judge 调用
- Phase 2（RFT）：3 个倍数 × 2 领域 = 6 次 RFT run
- 训练：3 倍数 × 4 r 级别 × 2 模型 × 2 领域 = 48 次训练
- 评测：48 次 gbench
- **代价最高的方法**

---

## 7. 实验优先级与执行顺序

| 优先级 | 方法 | 理由 |
|--------|------|------|
| **P0** | M2 (Embedding 精选) | 无推理成本，基于已有数据后处理 |
| **P0** | M1 (低温 RFT) | 只改一个参数，直接回答"多样性 vs 确定性" |
| **P1** | M3 (Persona RFT) | 需改 prompt + 重跑，但方法经典 |
| **P2** | M4 (Evol-Instruct) | 最贵，但"问题端 vs 回答端"的对比故事价值最高 |

建议执行顺序：
1. **立即做** M2（只需跑 embedding + 阈值分析 + 训练/评测）
2. **同时启动** M1 的 RFT 推理（只需改温度配置）
3. M1 推理完成后，启动 M1 的训练/评测
4. **接着做** M3（需要下载 PersonaHub + 改 prompt + 重跑 RFT）
5. **最后做** M4（需要先写问题进化脚本 + 跑进化 + 跑 RFT + 训练/评测）

---

## 8. 分析与预期产出

### 8.1 Scaling Curve 对比图

对每个 (领域, 学生模型) 组合，画一张图：
- X 轴：等效总样本量（或 response/题）
- Y 轴：mean@8 (或 pass@1)
- 5 条线：M0, M1, M2, M3, M4

### 8.2 传导效率表

| 方法 | math Δmean@8 (origin→r32) | law Δmean@8 (origin→r32) | 相对 M0 效率 |
|------|---------------------------|--------------------------|-------------|
| M0 | 基准 | 基准 | 1.00x |
| M1 | ? | ? | ?x |
| M2 | (等效 r 对比) | (等效 r 对比) | ?x |
| M3 | ? | ? | ?x |
| M4 | (问题端对比) | (问题端对比) | ?x |

### 8.3 关键发现预测

- M1 (低温)：可能在低 r 时更好（确定性答案质量高），在高 r 时不如 M0（多样性不足导致饱和更早）
- M2 (精选)：如果精选有效，则 "精选版 r8" > "随机版 r8"，说明多样性过滤提升了传导效率
- M3 (Persona)：如果 persona 有效，则 M3 的 scaling curve 在高 r 区间高于 M0，说明结构化多样性 > 随机多样性
- M4 (Evol)：如果 "4x题 × r2" > "1x题 × r8"（同总量），说明问题端扩展 > 回答端扩展，即扩展信息源（新问题）比深挖已有信息源（同题多解）更有效

---

## 9. 资源需求估算

| 方法 | RFT 推理量 | 训练次数 | gbench 次数 |
|------|-----------|---------|-------------|
| M0 | 0 (已有) | 0 (已有) | 0 (已有) |
| M1 | 2 领域 × 1 次 RFT | 24 | 24 |
| M2 | 0 (后处理) | 12 | 12 |
| M3 | 2 领域 × 1 次 RFT | 24 | 24 |
| M4 | 2 领域 × 3 次 RFT + evolve | 48 | 48 |
| **合计** | ~10 次 RFT run | **108** | **108** |

---

## 10. 文件结构约定

```
results/supergpqa/{domain}/
    dv31_local/                          # M0: RFT T=1.2 (已有)
    dv31_local_t06/                      # M1: RFT T=0.6
    dv31_local/embedding_select/         # M2: Embedding 精选 (基于 M0 数据)
    dv31_local_persona/                  # M3: Persona-driven RFT
    evol_instruct/                       # M4: 进化后的题目
    dv31_local_evol_2x/                  # M4: 2x 题目的 RFT
    dv31_local_evol_4x/                  # M4: 4x 题目的 RFT
```
