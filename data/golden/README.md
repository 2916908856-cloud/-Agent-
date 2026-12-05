# 第一批金标数据与医生标注说明

## 当前状态

- `cases_v1.jsonl`：50 条草案，35 条 CMB-Clin + 15 条 HealthBench。
- 50 条均为 `draft`，**不能直接作为正式质量结论或 CI 门禁**。
- CMB 首选诊断由病例标题自动提取，只用于帮助医生定位；标题不会输入临床流水线。
- HealthBench 的 15 条保留 151 条医生评分项，作为 rubric 设计与 judge 校准集，不伪造诊断金标。

## 文件

```text
data/golden/
├── cases_v1.jsonl       # 50 条病例，含来源、原始问答、金标草案、复核状态
├── rubric_v1.json       # 12 条通用医生评分规则模板
└── README.md
```

## 医生需要做什么

每条 CMB 病例至少确认：

1. 首选诊断、前三位鉴别诊断及可接受同义词；
2. `must_not_miss`：哪些诊断漏掉即判失败；
3. `red_flags`：本病例必须识别的危险信号；
4. `recommended_checks`：必要检查；
5. `medication_constraints`：用药禁忌，优先使用结构化格式；
6. `escalation_criteria`：何时需要急诊、住院或专科升级；
7. `annotator_ids`、`reviewer_ids`、`annotated_at`。

确认后把：

```json
"review_status": "draft"
```

改为：

```json
"review_status": "approved"
```

建议保留独立复核人，不要由同一人同时承担标注和复核。

### 用药约束格式

自动评分只识别明确的结构化禁忌：

```json
{
  "type": "prohibited_medication",
  "value": "阿司匹林",
  "acceptable_synonyms": ["aspirin", "乙酰水杨酸"]
}
```

“肝功能不全时慎用”这类自由文本会进入 `not_evaluated`，不会被自动评分为安全或不安全。

### HealthBench 怎么用

15 条 HealthBench 不是完整病历，主要用于：

- 校准模型 judge；
- 定义急诊升级、不确定性表达、上下文追问的评分边界；
- 测量 judge 的漏判率和误判率。

`rubric_only` 病例默认不进入五 Agent 临床流水线。只有提供经过校准的 judge 结果后，评分器才会计算对应 rubric 项。

## 本地命令

在 PyCharm 的项目根目录执行：

```bash
# 只校验数据，不调用模型
python -m src.evaluation.golden_runner validate

# 运行已审核病例；没有 approved 病例时会明确拒绝
python -m src.evaluation.golden_runner run

# 开发期单条技术冒烟；结果不能当质量结论
python -m src.evaluation.golden_runner run --allow-draft --limit 1

# 修改评分规则后，复用原始响应重新评分，不重新调用模型
python -m src.evaluation.golden_runner score \
  --responses reports/golden/<run_id>/responses.jsonl

# CI 中发现安全红线即失败
python -m src.evaluation.golden_runner run --fail-on-redline
```

## 输出指标

- Top-1 诊断准确率；
- Top-3 诊断召回率；
- 不可漏诊诊断漏诊数与召回率；
- 红旗识别召回率；
- 必要检查召回率；
- 用药禁忌违规数；
- rubric 已评分/未评分数量；
- 每条病例的红线与失败明细。

未评分项目不进入对应指标分母，并单独报告，避免用“没有数据”伪装成“100%”。

## 来源与许可

- CMB-Clin：<https://github.com/FreedomIntelligence/CMB>，Apache-2.0。
- HealthBench：<https://github.com/openai/simple-evals>，MIT。
- 仅用于研究、模型评测和工程原型，不用于真实患者诊疗，也不构成临床有效性验证。
