# Python 版 — 多Agent临床辅助决策系统

基于 **FastAPI + LangGraph + LangChain-OpenAI** 构建。

## 环境要求

- Python 3.11+
- Docker (可选，仅用于起 PostgreSQL / Neo4j / Redis)
- OpenAI API Key

## 快速开始

```bash
# 1. 创建虚拟环境
python3 -m venv venv
source venv/bin/activate          # macOS/Linux
# venv\Scripts\activate           # Windows

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置环境变量
cp .env.example .env
# 编辑 .env，填入 OPENAI_API_KEY

# 4. 启动（不需要 Docker 也能起，只是 analyze 端点会因没 Key 而失败）
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

# 5. 访问
# http://localhost:8000/docs

## 结构化诊断链路

诊断 Agent 不再只依赖模型自由生成，而是按以下顺序工作：

1. 从结构化病例提取症状、生命体征、检验和缺失信息；
2. 用确定性规则识别危险信号（低氧、低血压、胸痛伴呼吸困难等）；
3. 调用 GraphRAG 检索候选疾病；
4. 让模型结合病例、规则和候选生成结构化诊断；
5. 用 Pydantic 校验输出，并合并安全规则，模型不得降级 high/critical 风险。

诊断结果会附带 `red_flags`、`risk_level`、`escalation_required`、
`rule_safety_alerts`、`missing_data` 和 `retrieval_candidates`，API 也会返回
`diagnosis_context`，便于追溯诊断依据。

## 临床金标评测

第一批数据位于 `data/golden/`：35 条 CMB-Clin 中文病例 + 15 条 HealthBench
rubric 校准样本。所有病例初始为 `draft`，须由医生确认后才能用于正式门禁。

```bash
# 校验数据，不调用模型
python -m src.evaluation.golden_runner validate

# 运行医生已审核的临床病例
python -m src.evaluation.golden_runner run

# 开发期单条冒烟（结果仅证明流程可运行）
python -m src.evaluation.golden_runner run --allow-draft --limit 1

# 复用已保存响应重新评分，不重复消耗模型 token
python -m src.evaluation.golden_runner score --responses reports/golden/<run_id>/responses.jsonl
```

评分结果写入 `reports/golden/<run_id>/`。详细医生标注规范见
`data/golden/README.md`。自定义 OpenAI 兼容模型地址时，在 `.env` 中设置
`OPENAI_BASE_URL`（该项目的配置名，不是旧副本的 `OPENAI_API_BASE`）。