# 2026 游戏安全 AI 初赛复盘项目

这是一次游戏安全 AI 方向初赛的学习型整理仓库，覆盖比赛任务理解、模型迭代过程、训练/推理代码、最终模型权重和最终预测输出。公开仓库默认不收录原始训练数据、测试日志压缩包、比赛提交压缩包和个人联系方式。

![任务拆解](docs/assets/task_tree.png)

## 任务概览

比赛输入是主玩家过去约 20 秒的对局状态日志，目标是预测后续短时间内的决策/动作。输出落在两列：

- `意图决策`：开火、搜、救援、放技能、丢雷等大类决策。
- `动作行为`：与具体行为类别对应的上报字段，例如 `Action`、`Fire`、`SkillStart`、`Grenade`、`Looting`、`BeingResuce`。

最终方案使用 `Transformer Encoder` 做日志序列编码，采用分层分类头区分避战类/交战类行为，并在推理阶段叠加规则后处理和参数标定。

## 最终结果

本地官方口径重评结果来自 `models/final/official_rule_reval_newcalib_compat.json`：

- `mean_composite_score`: `0.8951111111111111`
- `mean_decision_acc`: `0.9533333333333333`
- `mean_behavior_acc`: `0.7592592592592592`
- 评分公式：`0.7 * major-category accuracy + 0.3 * exact-action accuracy`

该结果是本地交叉验证/重评口径，不等同于官方线上榜单承诺。

## 仓库结构

```text
.
├── src/                       # 训练、评估、推理和标定脚本
│   └── game_ai_baseline/      # 基础数据读取、分词器、Transformer 模型
├── models/final/              # 最终 checkpoint 与标定摘要
├── submissions/final/         # 最终答题卡和预测明细
├── docs/                      # 比赛说明、迭代日志、模型卡
├── data/raw/                  # 本地原始数据占位，已被 .gitignore 排除
├── outputs/                   # 本地运行输出占位，已被 .gitignore 排除
└── requirements.txt
```

## 快速开始

```powershell
cd path\to\game-security-ai-competition-2026
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

把比赛数据放到 `data/raw/`，推荐布局见 [data/raw/README.md](data/raw/README.md)。

使用最终模型重新生成预测：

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

如果有 CUDA，把 `--device cpu` 改为 `--device cuda`。

## 文档入口

- [比赛内容整理](docs/competition.md)
- [模型迭代日志](docs/iteration_log.md)
- [最终模型卡](docs/model_card.md)
- [GitHub 发布清单](docs/github_publish.md)

## 公开注意事项

本项目仅用于个人学习复盘，如有侵权行为将立即删除。

这个仓库已经排除了约 691MB 的测试日志目录、71MB 原始压缩包、包含姓名学校手机号的提交 zip，以及训练过程产生的大缓存。发布到 GitHub 前，建议把下面第一行的占位符替换成你自己的真实敏感词后再执行检查；不要直接复制占位符原文当作最终检查。

```powershell
$privacyPattern = "<your-phone>|<your-name>|<your-school>|C:\\Users\\<your-user>|<local-contest-dir>|<your-git-email-or-user>"
rg -a -n $privacyPattern . --hidden --glob "!/.git/**" --glob "!README.md" --glob "!docs/github_publish.md"
git status --ignored --short
```

`rg` 没有输出表示未命中这些敏感词；`git status --ignored --short` 中被忽略文件会以 `!!` 开头，确认原始数据、缓存和中间模型没有被误加入 Git。
