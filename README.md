<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ygyang11/Arktor/main/docs/images/arktor-dark.svg">
    <img src="https://raw.githubusercontent.com/ygyang11/Arktor/main/docs/images/arktor.svg" alt="Arktor" width="320">
  </picture>
</p>

<p align="center"><strong>An agent for your terminal, built on a harness you can develop further.</strong></p>

<p align="center">
  <a href="https://ygyang11.github.io/Arktor/blog/"><img src="https://raw.githubusercontent.com/ygyang11/Arktor/main/docs/images/blog.svg" alt="Blog" height="28"></a>
  <a href="https://ygyang11.github.io/Arktor/docs/"><img src="https://raw.githubusercontent.com/ygyang11/Arktor/main/docs/images/documentation.svg" alt="Documentation" height="28"></a>
  <a href="https://github.com/ygyang11/Arktor/blob/main/README_ZH.md"><img src="https://raw.githubusercontent.com/ygyang11/Arktor/main/docs/images/chinese.svg" alt="简体中文" height="28"></a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/ygyang11/Arktor/main/docs/images/rollouts.gif" width="100%" alt="Arktor compares synthetic RL evaluation rollouts. Eleven tasks improve and five regress. On three regressions, the later checkpoint retries failed tests without editing the code.">
</p>

## Highlights

- **Work across domains.** Arktor brings together file operations, terminal execution, web search, and literature search with extensible tools for specialized workflows.
- **Take on long-horizon tasks.** Arktor organizes subtasks, delegates work to subagents, manages context as sessions grow, and checks progress against your goal.
- **Stay in control.** Follow the agent’s progress in real time, decide which actions require approval, and step in to redirect the work or make changes yourself.
- **Build on the harness.** Develop your own agents and experiment with harness designs using the Python SDK.

## Quick Start

```sh
curl -fsSL https://raw.githubusercontent.com/ygyang11/Arktor/main/scripts/install.sh | sh
```

### Interactive

```sh
arktor
```

Set your model and API key under `llm` in `~/.arktor/arktor.yaml`, then restart Arktor.

Reference files with `@`, run shell commands with `!`, and use slash commands to manage sessions, switch models, plan tasks, and more.

### Headless

```sh
arktor -p "Review the current diff for regressions."
```

Use `-p` to run a task from a script and get the final answer or a stream of JSON events.

See the [Documentation](https://ygyang11.github.io/Arktor/docs/) for configuration, CLI options, and Python examples.

## Build with Arktor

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

### Architecture

Arktor is intentionally organized into three layers so you can modify and extend the core harness, built-in tools, and CLI independently.

| Package | Responsibilities |
| --- | --- |
| [`agent_harness`](https://github.com/ygyang11/Arktor/tree/main/src/agent_harness) | Agent loop, context management, tool execution, permissions, … |
| [`agent_app`](https://github.com/ygyang11/Arktor/tree/main/src/agent_app) | Built-in tools for file operations, terminal execution, web search, literature search, … |
| [`agent_cli`](https://github.com/ygyang11/Arktor/tree/main/src/agent_cli) | Terminal interaction, commands, headless execution, … |

## Citation

If you use Arktor in your research, please cite [Designing a General-Purpose Agent Harness](https://ygyang11.github.io/Arktor/blog/).

```bibtex
@misc{ygyang2026arktor,
  author = {ygyang},
  title  = {{Designing a General-Purpose Agent Harness}},
  year   = {2026},
  month  = dec,
  url    = {https://ygyang11.github.io/Arktor/blog/}
}
```
