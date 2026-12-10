# Cranfield industrial anomaly detection

本项目基于 Cranfield Multiphase Flow Facility 数据集，实现工业时间序列异常检测与故障诊断。原检测模型包括随机森林、PCA、孤立森林和六类故障分类器。Agent 扩展复用这些模型输出，用 DeepSeek 对候选片段进行证据复核。

Agent 的架构、工具、评估口径、全量 API 测试结果和局限见 [docs/agent.md](docs/agent.md)。

## 环境

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

设置 API Key 后，可调用 DeepSeek。密钥仅保存在当前 PowerShell 会话中。

```powershell
$env:DEEPSEEK_API_KEY = "你的 DeepSeek API Key"
python src\agent_replay.py --api-episode-budget 20 --local-policy balanced --output-dir outputs\agent\v8-smoke
```

在同一目录续跑会复用配置和证据匹配的成功判断，补齐其余片段。最终 summary.json 的指标涵盖两轮结果，token 用量仅统计本轮请求。

```powershell
python src\agent_replay.py --all-unreviewed --local-policy balanced --output-dir outputs\agent\v8-smoke
```

`outputs/agent/` 下保存的 API 原始回放和评估结果由 Git 忽略。提交代码时不包含 API Key、逐条模型响应或本机运行输出。

## 验证

```powershell
python -m unittest discover -s cranfield_agent/tests -v
python -m unittest discover -s tests -v
python src\agent_replay.py --offline --local-policy balanced --output-dir outputs\agent\offline
```
