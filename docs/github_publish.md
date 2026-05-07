# GitHub 发布清单

## 发布前检查

本项目仅用于个人学习复盘，如有侵权行为将立即删除。

```powershell
cd path\to\game-security-ai-competition-2026
$privacyPattern = "<your-phone>|<your-name>|<your-school>|C:\\Users\\<your-user>|<local-contest-dir>|<your-git-email-or-user>"
rg -a -n $privacyPattern . --hidden --glob "!/.git/**" --glob "!README.md" --glob "!docs/github_publish.md"
git status --ignored --short
```

第一行是模板，发布前需要替换成自己的真实姓名、学校、手机号、本机目录、Git 邮箱或用户名等敏感词。`rg` 没有输出才表示未命中；`git status --ignored --short` 中被忽略文件会以 `!!` 开头。

确认以下内容没有进入暂存区：

- 原始训练数据、测试日志目录、题目 zip。
- 包含姓名、学校、手机号的比赛提交 zip。
- 中间 checkpoint、缓存 jsonl、训练日志。
- 本机绝对路径或账号信息。

## 初始化并推送

```powershell
git init
git config user.name "<your-github-name>"
git config user.email "<your-github-noreply-email>"
git add .
git commit -m "整理 2026 游戏安全 AI 初赛学习项目"
git branch -M main
git remote add origin https://github.com/<your-name>/game-security-ai-competition-2026.git
git push -u origin main
```

如果要公开发布，建议先在 GitHub 上选择仓库可见性，并确认比赛资料是否允许再分发。本仓库当前只保留学习复盘、代码、最终小模型和预测产物。
