# 最终模型卡

## 模型标识

- 名称：`best_model.pt`
- 位置：`models/final/best_model.pt`
- 来源：桌面最终模型分享包 `最佳预测模型分享包_20260413`
- 任务：根据游戏日志预测后续决策大类和行为类别

## 方法

最终模型是一个轻量 `Transformer Encoder`：

- 使用主玩家视角的 centered 序列化日志作为输入。
- 使用 token embedding、位置编码和 Transformer 编码器得到 pooled 表示。
- 使用一个 decision head 预测避战/交战大类。
- 使用 avoid/combat 两个局部 head 预测细分行为。
- 推理后叠加规则后处理、类别缩放、gate 抑制和 alpha 融合。

最终 checkpoint 的分层布局是 `legacy_4avoid_2combat`：

```text
avoid : Action, BeingResuce, Looting, SkillStart
combat: Fire, Grenade
```

## 验证结果

官方兼容重评摘要：

| 指标 | 值 |
| --- | ---: |
| mean composite score | 0.8951111111111111 |
| mean decision accuracy | 0.9533333333333333 |
| mean behavior accuracy | 0.7592592592592592 |

三个 split 的结果：

| split seed | decision acc | behavior acc | composite |
| ---: | ---: | ---: | ---: |
| 42 | 0.9422222222 | 0.7377777778 | 0.8808888889 |
| 52 | 0.9600000000 | 0.7822222222 | 0.9066666667 |
| 62 | 0.9577777778 | 0.7577777778 | 0.8977777778 |

## 使用方式

```powershell
python src\apply_best_calibration_submit.py `
  --checkpoint models\final\best_model.pt `
  --calibration-summary models\final\official_calibrate_best_model_summary.json `
  --test-dir data\raw\测试1000题 `
  --template-path data\raw\初赛答题卡（示例）.xlsx `
  --output-dir outputs\final `
  --answercard-name answercard_final.xlsx `
  --device cpu
```

输出：

- `outputs/final/submission_calibrated.xlsx`
- `outputs/final/predictions_calibrated.csv`
- `outputs/final/submission_calibrated_summary.json`
- 如传入模板，还会生成 `outputs/final/answercard_final.xlsx`

## 局限性

- 分数来自本地重评，不代表官方线上最终成绩。
- 原始训练数据和测试日志未进入仓库，因此外部用户无法仅凭仓库复现实验分数。
- 模型和规则针对本次比赛日志格式强绑定，迁移到其他游戏或日志 schema 前需要重做解析和标定。
- `BeingResuce` 样本远少于 `Fire` 等类别，少数类表现可能更不稳定。
