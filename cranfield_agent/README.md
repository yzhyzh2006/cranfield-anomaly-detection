# Cranfield 异常检测 Agent

该目录包含 DeepSeek 兼容的工具调用 Agent、只读证据工具和通用 JSONL 回放器。Agent 通过 OpenAI 兼容的 Chat Completions 接口工作，不依赖扣子等 Agent 平台。

课程项目的实际入口是仓库根目录的 `src/agent_replay.py`。它把现有检测器、故障分类器、Cranfield 原始信号和 Agent 证据工具连接起来。课程任务与复现命令见[项目 README](../README.md#agent)。

## 独立示例

在 PowerShell 当前会话设置 API Key 后，可以用示例窗口验证工具调用：

```powershell
$env:DEEPSEEK_API_KEY = "你的 DeepSeek API Key"
python -m cranfield_agent --input cranfield_agent/examples/window.json --output result.json
```

## 测试

```powershell
python -m unittest discover -s cranfield_agent/tests -v
```
