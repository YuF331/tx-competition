# 模型迭代日志

本页从原始运行目录的 summary JSON 和最终模型分享包整理而来。原始训练缓存、日志和中间 checkpoint 未进入仓库。

## 迭代路线

| 时间 | 阶段 | 关键目录/脚本 | 结果摘要 |
| --- | --- | --- | --- |
| 2026-04-10 | 基础 Transformer | `train.py`, `predict.py`, `game_ai_baseline/` | 建立 `20 秒日志 -> 分类结果` 的最小训练/预测链路 |
| 2026-04-10 | 结构化序列化 | `full_centered_train.py` | `full_centered_full_gpu_submit` 本地 composite 约 `0.7419` |
| 2026-04-11 | 断点续训与均衡采样 | `resume_balanced_full_v2` | composite 提升到约 `0.7897` |
| 2026-04-11 | 分层分类 | `hierarchical_centered_train.py` | `hierarchical_step1_full` composite 约 `0.7999` |
| 2026-04-11 | 交战专家模型 | `combat_specialist_rerank.py` | `combat_step2_full` composite 约 `0.8012` |
| 2026-04-12 | 决策二分类与困难样本 | `decision_binary_train.py`, `decision_hardcase_finetune.py` | 决策二分类 rule accuracy 约 `0.8033`，困难样本微调稳定在 `0.8018` 左右 |
| 2026-04-13 | 多 split 标定 | `calibrate_best_model.py` | 旧本地口径 mean composite 约 `0.8130` |
| 2026-04-13 | 官方口径兼容标定 | `official_calibrate_best_model_compat.py` | 官方兼容重评 mean composite `0.8951`，作为最终版本 |

## 关键实验

### 1. 基础版本

最初版本使用简单分词器和 `Transformer Encoder + 主类别头 + Action 子头`。代码主要在 `src/train.py`、`src/predict.py` 和 `src/game_ai_baseline/`。

这个阶段的价值是验证数据读取、label 解析、答题卡生成、checkpoint 保存这些工程链路。

### 2. full-centered 表示

`full_centered_train.py` 将日志围绕主玩家重写，减少无关玩家 id 对模型的干扰，并加入规则后处理。

`full_centered_full_gpu_submit/full_centered_summary.json` 的最佳摘要：

```text
base_behavior_acc = 0.6544
base_decision_acc = 0.7689
rule composite   = 0.7419
```

### 3. 续训与类别均衡

`resume_balanced_full_v2` 从已有 checkpoint 续训，启用 balanced sampler，缓解 `Fire` 样本远多于 `BeingResuce`、`Grenade` 等类别的问题。

```text
rule_behavior_acc = 0.7189
rule_decision_acc = 0.8200
rule composite    = 0.7897
```

### 4. 分层分类

`hierarchical_centered_train.py` 把任务拆为决策分支和行为分支，并按避战/交战两组细分类别建局部 head。

`hierarchical_step1_full` 的规则后处理结果：

```text
rule_behavior_acc = 0.7322
rule_decision_acc = 0.8289
rule composite    = 0.7999
```

### 5. 专家模型与重排

`combat_specialist_rerank.py` 对交战相关类别做专家模型，再与基础分层模型融合重排。

```text
base composite = 0.7999
rerank alpha   = 0.6
rerank score   = 0.8012
```

### 6. 决策二分类和困难样本

`decision_binary_train.py` 只做避战/交战二分类，用于校正主决策。`hierarchical_decision_finetune.py` 对困难样本继续微调。

`hierarchical_decision_safe_full` 保留为最终 checkpoint 来源：

```text
hard_sample_size = 14,415
finetune_size    = 28,830
rule composite   = 0.8018
```

### 7. 官方口径标定

最终阶段用 `official_calibrate_best_model_compat.py` 和 `apply_best_calibration_submit.py` 做官方口径兼容标定。

最优参数：

```json
{
  "behavior_alpha": 0.175,
  "decision_alpha": 0.35,
  "gate_factor": 0.15,
  "combat_scale": 1.08,
  "rescue_scale": 0.92,
  "action_scale": 0.92,
  "skill_scale": 1.02,
  "grenade_scale": 0.92
}
```

最终重评：

```text
mean_composite_score = 0.8951111111111111
mean_decision_acc    = 0.9533333333333333
mean_behavior_acc    = 0.7592592592592592
```
