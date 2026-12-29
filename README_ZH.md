<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ygyang11/Arktor/main/docs/images/arktor-dark.svg">
    <img src="https://raw.githubusercontent.com/ygyang11/Arktor/main/docs/images/arktor.svg" alt="Arktor" width="320">
  </picture>
</p>

<p align="center"><strong>在终端使用 Agent，且可扩展它的 Harness。</strong></p>

<p align="center">
  <a href="https://ygyang11.github.io/Arktor/blog/"><img src="https://raw.githubusercontent.com/ygyang11/Arktor/main/docs/images/blog.svg" alt="Blog" height="28"></a>
  <a href="https://ygyang11.github.io/Arktor/docs/"><img src="https://raw.githubusercontent.com/ygyang11/Arktor/main/docs/images/documentation.svg" alt="Documentation" height="28"></a>
  <a href="https://github.com/ygyang11/Arktor/blob/main/README.md"><img src="https://raw.githubusercontent.com/ygyang11/Arktor/main/docs/images/english.svg" alt="English" height="28"></a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/ygyang11/Arktor/main/docs/images/rollouts.gif" width="100%" alt="Arktor 分析合成的 RL 评估轨迹。两个 checkpoint 相比，11 道题有改善，5 道题出现退化，其中 3 道在测试失败后反复重试，期间没有修改代码。">
</p>

## 主要特点

- **覆盖跨领域任务。** Arktor 集文件系统操作、终端执行、网页搜索和文献检索于一体，支持针对专业工作流程扩展工具。
- **持续推进长时程任务。** Arktor 可以拆分任务并委派给子 Agent，在多轮执行中管理上下文，对照目标跨轮推进。
- **按需介入执行。** 你可以实时了解进展，决定哪些操作需要审批，也可以在执行过程中调整方向或直接动手修改。
- **基于 Harness 开发。** 使用 Python SDK 开发自己的 Agent，研究和比较不同的 Harness 设计。

## 快速开始

```sh
curl -fsSL https://raw.githubusercontent.com/ygyang11/Arktor/main/scripts/install.sh | sh
```

### 交互模式

```sh
arktor
```

在 `~/.arktor/arktor.yaml` 的 `llm` 下填写模型名称和 API Key，然后重启 Arktor。

用 `@` 引用文件，用 `!` 执行 Shell 命令。输入 `/` 可查看管理会话、切换模型、规划任务等常用命令。

### Headless 模式

```sh
arktor -p "审查当前的代码改动，检查是否引入了回归问题。"
```

通过 `-p` 提交任务并获取最终回答，在脚本中也可以逐条读取 JSON 事件。

配置方式、CLI 参数和 Python 示例见[使用文档](https://ygyang11.github.io/Arktor/docs/)。

## 基于 Arktor 开发

### Python SDK

```sh
pip install 'arktor[app]'
```

```python
from agent_harness import HarnessConfig, ReActAgent
from agent_app.tools import BUILTIN_TOOLS

agent = ReActAgent(
    name="arktor",
    config=HarnessConfig.load("~/.arktor/arktor.yaml"),
    tools=BUILTIN_TOOLS,
)
result = await agent.run("Summarize the changes since the last release.")
print(result.output)
```

**Examples** · [Coding Agent](https://github.com/ygyang11/Arktor/blob/main/examples/features/coding_demo.py) · [Deep Research](https://github.com/ygyang11/Arktor/blob/main/examples/agents/deep_research.py) · [Multi-Agent](https://github.com/ygyang11/Arktor/blob/main/examples/agents/multi_agent_pipeline.py)

### 整体架构

在设计 Arktor 时，我们有意将核心 Harness、内置工具和 CLI 分为三层，便于开发独立修改和扩展每一层。

| 包 | 主要职责 |
| --- | --- |
| [`agent_harness`](https://github.com/ygyang11/Arktor/tree/main/src/agent_harness) | Agent 循环、上下文管理、工具执行、权限管理等 |
| [`agent_app`](https://github.com/ygyang11/Arktor/tree/main/src/agent_app) | 文件操作、终端执行、网页搜索、文献检索等内置工具 |
| [`agent_cli`](https://github.com/ygyang11/Arktor/tree/main/src/agent_cli) | 终端交互、命令处理、Headless 执行等 |

## 贡献

我们在日常开发和研究中使用 Arktor，也将长期维护它，持续探索和引入前沿的 Agent 技术。我们很想知道你用 Arktor 做了什么，以及使用过程中遇到了哪些问题。

欢迎反馈问题、提出想法，或一起讨论 Agent Harness 的设计。[Contributing](https://github.com/ygyang11/Arktor/blob/main/CONTRIBUTING.md) 里有我们的近期计划和可以参与的工作。

感谢每一位帮助我们改进 Arktor 的朋友！

[![Arktor 贡献者](https://contrib.rocks/image?repo=ygyang11/Arktor)](https://github.com/ygyang11/Arktor/graphs/contributors)

## 社区

扫码加入 Arktor 技术交流群，一起探讨 Agent Harness、Agent Evaluation 和 Agentic Training 等方向，分享研究进展与开发实践。

<a href="https://raw.githubusercontent.com/ygyang11/Arktor/main/docs/images/xiaohongshu.png">
  <img src="https://raw.githubusercontent.com/ygyang11/Arktor/main/docs/images/xiaohongshu.png" alt="Arktor 技术交流群二维码" width="256">
</a>

## 引用

如果你在研究中使用了 Arktor，欢迎引用设计文章 [Designing a General-Purpose Agent Harness](https://ygyang11.github.io/Arktor/blog/)。

```bibtex
@misc{ygyang2026arktor,
  author = {ygyang},
  title  = {{Designing a General-Purpose Agent Harness}},
  year   = {2026},
  month  = dec,
  url    = {https://ygyang11.github.io/Arktor/blog/}
}
```
