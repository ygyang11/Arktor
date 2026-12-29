# Contributing to Arktor

Thanks for your interest in Arktor! We rely on the harness in our own development and research, and we're committed to maintaining it for the long term.

We use [Arktor-Bench](https://github.com/ygyang11/Arktor-Bench-SelfEvolution) to evaluate agents and trace failures back to the model or the harness. [ArktorSWE](https://github.com/ygyang11/rllm/tree/arktor-rl) integrates Arktor with rLLM for reinforcement learning on long-horizon software engineering tasks. In [WirelessRoboAgent](https://github.com/ygyang11/WirelessRoboAgent), we adapt the harness to wireless robotics.

For a closer look at our design decisions, see our blog [Designing a General-Purpose Agent Harness](https://ygyang11.github.io/Arktor/blog/).

## Roadmap & Contribution Opportunities

Whether you have an idea from your own work with Arktor or want to build on one of the directions below, we'd love to shape the roadmap with you.

### Bug Fixes & Maintenance

If something doesn't work as expected, [open an issue](https://github.com/ygyang11/Arktor/issues) with a short example. If you already have a focused fix, feel free to submit a pull request directly.

### Planned Improvements

- **Memory & Prompt Caching.** Improve prompt cache reuse when the memory index changes between turns.
- **Subagent Capabilities.** Let users grant terminal access to specific subagents or exclude individual tools from an inherited set.
- **Session Management.** Make it easier to group related sessions and manage when old sessions expire.
- **DeepSeek Web Search.** Add the [DeepSeek Search API](https://api-docs.deepseek.com/guides/search/) as a provider for `web_search`.

If you're interested in one of these improvements, a quick note on an existing or new issue helps us avoid duplicate work.

### Design Discussions

**Context Compaction.** A compaction agent could prepare summaries in advance, guided by a policy that considers task progress and remaining context.

**Goal Evaluation.** A goal evaluation agent could keep its own record of progress across turns and restate the objective only when needed, such as after compaction.

If you'd like to work on either direction, let's discuss the approach in an issue first.

## Getting Started

Fork Arktor, clone your fork, and create a branch from `main`. In a virtual environment with Python 3.11 or later, run these commands from the repository root.

```sh
python -m pip install -e ".[dev,cli,app,sandbox]"
arktor
```

See the [Documentation](https://ygyang11.github.io/Arktor/docs/) for model and API key configuration.

## Development Guidelines

### Architecture

| Package | Responsibilities |
| --- | --- |
| [`agent_harness`](https://github.com/ygyang11/Arktor/tree/main/src/agent_harness) | Agent loop, context management, tool execution, permissions, … |
| [`agent_app`](https://github.com/ygyang11/Arktor/tree/main/src/agent_app) | Built-in tools for file operations, terminal execution, web search, literature search, … |
| [`agent_cli`](https://github.com/ygyang11/Arktor/tree/main/src/agent_cli) | Terminal interaction, commands, headless execution, … |

Within `src/`, `agent_cli` can import from both other packages, and `agent_app` can import only from `agent_harness`. Keep `agent_harness` independent of both, even for type hints.

### Code Style

We want Arktor to stay easy to read and extend as it grows. Follow the structure, naming, and formatting of the surrounding code. Reuse existing abstractions where they fit, and keep unrelated refactoring out of the change. Please avoid automatic formatting and import rewrites.

AI-assisted development is welcome. Please review your changes and verify that they work as intended.

### Testing

When changing behavior, add a focused case alongside the existing tests for that module. The default suite runs without a live model API.

```sh
ruff check src tests scripts
mypy src
pytest
```

## Pull Requests

Open a focused PR against `main`. Use `<type>(<scope>): <message>` for commit messages and PR titles. Choose `harness`, `app`, or `cli` to match the affected layers, combining scopes when needed.

```text
fix(app): discover project skills before global skills
fix(harness, cli): preserve the last call when compaction is skipped
```

Briefly describe what prompted the change, how it works, and what you verified. Link any related issue and remove API keys or private data from examples and logs.
