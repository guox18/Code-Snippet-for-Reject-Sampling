# 📋 GitHub 上传前检查清单

在将项目上传到 GitHub 之前，请确保完成以下检查：

## ✅ 必须检查项

### 1. 敏感信息清理

- [ ] 检查所有配置文件，确保没有 API 密钥、token 等敏感信息
- [ ] 检查 `config/model_config.py` 中没有硬编码的密钥
- [ ] 检查脚本中没有个人的绝对路径（已完成 ✓）
- [ ] 检查日志文件中是否包含敏感信息（日志文件已被 .gitignore 忽略 ✓）

### 2. 路径配置检查

- [x] 所有脚本使用相对路径（已完成 ✓）
- [x] 脚本中包含清晰的路径配置说明（已完成 ✓）
- [x] 移除了所有硬编码的个人路径（已完成 ✓）

### 3. .gitignore 检查

- [x] `.gitignore` 文件存在且配置正确（已完成 ✓）
- [x] 确保以下目录/文件被忽略：
  - [x] `results/` - 输出结果
  - [x] `logs/` - 日志文件
  - [x] `scripts/` - 个人运行脚本
  - [x] `*.jsonl` - 数据文件
  - [x] `__pycache__/` - Python 缓存
  - [x] `.vscode/`, `.idea/` - IDE 配置

### 4. 文档完整性

- [x] `README.md` 包含完整的使用说明（已完成 ✓）
- [x] `QUICKSTART.md` 提供快速开始指南（已完成 ✓）
- [ ] `LICENSE` 文件正确配置
- [ ] 更新 GitHub 仓库 URL（在 QUICKSTART.md 中）

## 📝 推荐检查项

### 5. 代码质量

- [ ] 移除调试用的 print 语句
- [ ] 检查是否有未使用的导入
- [ ] 确保所有函数都有适当的文档字符串

### 6. 依赖管理

- [ ] 确保 `requirements.txt` 包含所有必要的依赖
- [ ] 检查依赖版本是否合理

### 7. 示例数据

- [ ] 考虑提供少量示例数据（可选）
- [ ] 在 README 中说明示例数据的使用方法

## 🚀 上传步骤

完成以上检查后，按以下步骤上传：

### 1. 初始化 Git（如果还没有）

```bash
cd Code-Snippet-for-Reject-Sampling
git init
```

### 2. 添加文件

```bash
# 查看将要添加的文件
git status

# 添加所有文件（.gitignore 会自动排除不需要的文件）
git add .

# 查看已添加的文件
git status
```

### 3. 提交

```bash
git commit -m "Initial commit: Reject sampling inference tool"
```

### 4. 关联远程仓库

```bash
# 在 GitHub 上创建一个新仓库，然后执行：
git remote add origin https://github.com/your-username/Code-Snippet-for-Reject-Sampling.git
```

### 5. 推送到 GitHub

```bash
git branch -M main
git push -u origin main
```

## 🔒 上传后再次检查

上传完成后，在 GitHub 网页上检查：

- [ ] 没有敏感信息泄露
- [ ] 没有大文件（数据文件、日志文件等）
- [ ] README 在仓库首页正确显示
- [ ] 所有文档链接正常工作

## 📢 建议的 GitHub 仓库设置

### Repository 描述

```
用于生成 SFT 和 DPO 训练数据的拒绝采样推理工具，支持断点续传、并行推理和自定义 Judge 函数
```

### Topics (标签)

```
machine-learning, nlp, reject-sampling, dpo, sft, training-data, 
inference, llm, fine-tuning, reinforcement-learning
```

### README Badges（可选）

可以添加一些徽章来提升项目专业度：

```markdown
![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
```

## 💡 其他建议

1. **创建 CONTRIBUTING.md**：如果希望其他人贡献代码
2. **添加 CHANGELOG.md**：记录版本变更
3. **配置 GitHub Actions**：自动化测试和代码检查（可选）
4. **创建 Issue 模板**：方便用户报告问题
5. **添加项目 Wiki**：提供更详细的文档

---

**完成上述检查后，你就可以安全地将项目上传到 GitHub 了！** 🎉

