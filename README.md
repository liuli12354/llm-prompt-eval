# llm-prompt-eval — 大模型 Prompt 与输出质量自动化评测工具

面向常见业务场景（客服工单信息抽取、用户评价情感分类、售后规则问答）的大模型自动化评测工具。支持批量并发调用 DeepSeek API、基于 Pydantic 自动校验结构化 JSON 输出、统计多版本 Prompt 的格式合规率与准确率，并通过 Streamlit 看板排查 Bad Case。

## 核心能力

- **60 条业务评测集**：内置 `datasets/eval_samples.xlsx`（`extract` 20 条、`classify` 20 条、`qa` 20 条），包含无订单号防编造、反讽差评等边界样本
- **多维度自动断言**：
  - 区分**严格 JSON 合规率**（原始回复直接 `json.loads`）与**Schema 通过率**（剥离 Markdown 代码块后经 Pydantic 校验）
  - 统计核心字段/情感标签准确率与问答关键词命中率，并自动归因错误类型（`FORMAT_ERROR` / `SCHEMA_ERROR` / `CONTENT_WRONG` / `FENCE_WRAPPED` / `KEYWORD_MISS` / `API_ERROR`）
- **稳定批跑机制**：固定 `temperature=0` 降低评测波动；支持限流并发、指数退避重试，并逐条追加写入 JSONL 防止中途中断丢失数据
- **可视化对比与回归联动**：提供 Streamlit 对比看板与 Excel 导出；同步输出简明 CSV，可直接用 `dqcheck` 比对两版评测的回归差异

## 快速开始（Windows PowerShell）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. 运行本地单元测试（无需 API Key，14 条用例覆盖评分器、汇总逻辑与完整执行链路）
pytest -v

# 2. 配置 DeepSeek API Key（.env 已被 .gitignore 忽略，不要提交到仓库）
Copy-Item .env.example .env
notepad .env

# 3. 跑完 v1 与 v2 两轮真实评测
python -m core.runner --prompt-version v1
python -m core.runner --prompt-version v2

# 4. 导出对比 Excel，或启动 Streamlit 对比看板
python -m core.runner --export-compare outputs/eval_v1.jsonl outputs/eval_v2.jsonl
streamlit run app.py
```

如需用 `dqcheck` 查看两版评测的逐样本回归差异：

```powershell
dqcheck outputs/eval_v1_brief.csv outputs/eval_v2_brief.csv --key sample_id --report outputs/regression_diff.html
```

## 目录结构

```text
llm-prompt-eval/
├── config/
│   └── prompts.yaml           # Prompt v1（基线）与 v2（Schema + Few-shot 优化版）
├── datasets/
│   └── eval_samples.xlsx      # 60 条评测样本（可由 scripts/build_dataset.py 重建）
├── scripts/
│   └── build_dataset.py       # 评测集生成脚本
├── core/
│   ├── schemas.py             # Pydantic 结构化输出校验模型
│   ├── llm_client.py          # DeepSeek API 客户端（重试、耗时与 Token 统计）
│   ├── evaluator.py           # 评分器、错误归因与指标汇总
│   └── runner.py              # 批量并发评测入口与 Excel 对比导出
├── tests/
│   └── test_evaluator.py      # 14 条 Pytest 单元测试与模拟客户端端到端测试
├── outputs/                   # 评测结果 JSONL、简明 CSV 与汇总 Excel
├── app.py                     # Streamlit 评测对比看板
└── .github/workflows/ci.yml   # GitHub Actions 单元测试 CI
```

## 设计说明

1. **避免模板渲染坑**：Prompt v2 中包含 JSON 示例花括号，因此 `render_prompt` 使用 `str.replace("{input_text}", ...)` 而非 `str.format`，避免花括号冲突。
2. **分母口径严格隔离**：`qa` 任务输出为自然语言，汇总 `strict_json_rate` 和 `schema_pass_rate` 时自动排除 `qa` 样本，仅按结构化任务计算合规率。
3. **两层格式判定**：当模型答对了内容但外层包了 ```` ```json ```` 代码块时，`raw_json_valid` 记为 `False` 且归类为 `FENCE_WRAPPED`，便于量化 Prompt 约束对下游程序解析的影响。
