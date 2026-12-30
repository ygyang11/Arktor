# Using Arktor

## Installation and configuration

Install or update the CLI and start Arktor in your project directory.

```sh
curl -fsSL https://raw.githubusercontent.com/ygyang11/Arktor/main/scripts/install.sh | sh
arktor
```

In `~/.arktor/arktor.yaml`, set `llm.provider` to `openai` for OpenAI or an OpenAI-compatible service, or to `anthropic` for Anthropic. Enter your `llm.model` and `llm.api_key`, then restart Arktor.

For project-specific settings, save a copy of the [configuration template](../../arktor.example.yaml) as `arktor.yaml` in your project directory. The CLI checks `ARKTOR_CONFIG` first, then `./arktor.yaml`, then `~/.arktor/arktor.yaml`.

## CLI

### Interactive

Run `arktor` to start a session, `arktor -c` to continue the latest one, or `arktor -r <id>` to resume a specific session. Resumption and `/resume` session listings are scoped to the current working directory. Older sessions without working-directory information remain accessible.

Reference files and directories with `@`, run shell commands with `!`, and type `/` to browse all available commands. Here are a few common ones.

| Task | Slash commands |
| --- | --- |
| Sessions | `/new` · `/resume <id>` |
| Model and reasoning effort | `/model <name>` · `/effort <level>` |
| Context and token usage | `/context` · `/usage` |
| Goals and background tasks | `/goal <objective>` · `/tasks` |
| Planning and permissions | `/plan` · `/permissions` |

Press `Shift+Tab` to switch modes.

- **Auto** applies permission rules and session grants, then asks about unmatched actions.
- **Ask** prompts for each tool call unless a rule denies it.
- **YOLO** (default) skips approval checks.
- **Plan** lets you discuss an approach before making changes.

### Headless

Pass a task with `-p` to run it from a script and print the final answer.

```sh
arktor -p "Summarize the changes since the last release."
```

With `/goal`, Arktor can work independently across multiple turns. It checks progress against your objective after each turn and continues until the task is complete or blocked.

```sh
arktor -p "/goal Fix the failing tests and verify the fixes." --max-turns 5
```

| Option | Behavior |
| --- | --- |
| `--max-steps N` | Limit the total number of agent steps across the task. |
| `--max-turns N` | Limit completed turns for a `/goal` run. A turn can include multiple steps. |
| `--output-format json` | Write one JSON event per line to standard output. |
| `--record-file PATH` | Save model calls, tool calls, and tool results to a new JSONL file. |

With JSON output, `step` events include tool calls and their results. A `/goal` run also emits `goal` events with a status and reason. Read the final `result` event for `output`, `is_error`, and `session_id`.

## Python SDK

### Installation

The SDK requires Python 3.11 or later.

| Install | Includes |
| --- | --- |
| `pip install arktor` | Core SDK, filesystem tools, and terminal execution |
| `pip install 'arktor[app]'` | SDK with the full set of built-in tools |
| `pip install 'arktor[cli,app,sandbox]'` | SDK, all built-in tools, CLI, and Docker sandbox support |

### Writing a custom tool

Decorate a Python function with `@tool` and pass it to `ReActAgent` in the `tools` list. Arktor uses the function’s type hints and docstring to generate the tool schema.

```python
from importlib.metadata import version

from agent_harness import HarnessConfig, ReActAgent, tool


@tool
def package_version(package: str) -> str:
    """Return the installed version of a Python package."""
    return version(package)


agent = ReActAgent(
    name="assistant",
    config=HarnessConfig.load("~/.arktor/arktor.yaml"),
    tools=[package_version],
)
result = await agent.run("Which version of Arktor is installed?")
print(result.output)
```

`await agent.run(prompt)` returns an `AgentResult` with the final answer in `output`, tool calls and observations in `steps`, and token counts in `usage`.
