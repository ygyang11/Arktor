# Designing a General-Purpose Agent Harness

I started building Arktor in March 2026 because I thought agents would change the way we work.[^arktor]

Take something as familiar as reading a paper. By the time I understand a single number in a results table, I may have read the evaluation code and run a small experiment of my own. I’d like an agent to be able to follow that question wherever it leads.

Over the past year, as I’ve been building Arktor into a general-purpose agent harness, I’ve kept coming back to one question.

> Which capabilities should a general-purpose harness give the model up front, and how much of the work should it take on as a task unfolds?

Suppose the model has found a bug and knows how to fix it. What does it still have to get right to make the edit?

In Claude Code, the model can give `Edit` the original text and its replacement. If the model asks to change one occurrence and the text appears twice, the tool refuses the edit. The model can include a few more lines to identify the right occurrence.[^claude]

In Codex, the model can describe several changes in one call to `apply_patch`. The same patch can fix the implementation and add a regression test in another file. The model supplies the context needed to locate each change.[^codex]

In mini-SWE-agent, the model works through Bash.[^mini] It can write a short script to make the same edits. For that script to stop on an ambiguous match, the model has to anticipate the ambiguity and include the check itself.

All three interfaces let the model make the same edit. They differ in which checks the model has to perform for itself.

Now suppose the tests fail and the model tries several fixes. In mini-SWE-agent, each attempt and its result are appended to the history the model sees at the next step. Pi provides just four tools by default, yet it also manages how much of that history stays in context. As the context window fills up, Pi summarizes older exchanges and keeps recent ones in full.[^pi]

**The size of the toolset and the amount of work the harness takes on between model calls are two separate design choices.**

The same model can approach the same task quite differently depending on the design of the harness. I’ll draw on my experience building Arktor to explore which choices shape that behavior and why.

## Designing Tools Across Domains

> Which capabilities are common across tasks, and which deserve dedicated support?

Across domains, agents often need to run programs, work with files, and retrieve information from external sources. The case for a dedicated tool grows stronger when the model repeatedly has to write the same code or check the same conditions.

**Terminal.** A shell gives the model access to programs already available in its environment. It can run an existing evaluation script or write a few lines of code to compare results across runs.

**FileSystem.** The shell can handle most file operations. For the ones that recur across tasks, Arktor also provides three pairs of tools. *Explore* is for listing directories and reading files, *Search* for finding files by path or content, and *Develop* for creating and editing files.

**Web.** `web_search` returns titles, snippets, and URLs so the model can select pages to read. Given a URL, `web_fetch` retrieves the page and extracts its main text.

**Paper.** Researchers and engineers often need to survey the literature on a topic. A web search can return several pages about a single paper, from its project page to blog posts discussing its findings. Narrowing the search by author or date can take multiple rounds of refining queries, following links, and checking individual papers.

`paper_search` lets the model query scholarly databases directly, using fields such as author, title, and date. It returns structured records with abstracts and paper IDs. Given a paper ID, `paper_fetch` retrieves detailed metadata or the full text.

**Document Parser.** I originally designed `document_parser` so that text-only models could work with PDFs and images. Even when a multimodal model can read a document directly, a well-engineered parser can extract text and tables faster, more reliably, and at lower cost.

To help a researcher compare evaluation protocols across papers, the agent can search the resulting Markdown files and read only the relevant passages.

**Skill.** Sometimes the model has all the tools it needs but could use guidance on how to combine them. `skill_tool` loads a skill’s instructions and lists the scripts, examples, and references that come with it.

> Once we know which capabilities to provide, how much work should a single tool call do?

Combining several operations into one tool call changes when the model gets to see an intermediate result and decide what to do next.

Anthropic suggests looking through execution traces for sequences of tool calls that could be combined.[^tools] If the model simply passes the output of one call to the next, combining them saves a round of inference. Yet even when two calls almost always occur together, the model may still need the first result to decide how to proceed.

What matters is **whether the intermediate result could change the model’s next decision**. A tool can follow a branching sequence of steps as long as clear rules determine which path to take. If the model needs to weigh the result against the user’s goal before deciding how to proceed, the call should return at that point.

Arktor keeps `paper_search` and `paper_fetch` separate so the model can read the abstracts and decide whether to retrieve a paper, refine the query, or stop. Once the model requests the full text, `paper_fetch` locates and parses the PDF in a single call.

## Guiding the Model’s Next Action

### Building the Model’s Context

> What does the model need to know before each decision?

The harness has to decide how specific the guidance should be and when the model needs to see it.

**System Prompt**

“Verify your work” leaves the model to decide what counts as success. “Run the entire test suite after every edit” ignores the scope of the change. Arktor’s default system prompt asks the model to **check the result against the user’s original request** and choose checks proportionate to the risk.

The prompt has five main sections. Their contents depend on the available tools and the working environment.

- **Intro.** This section defines the agent’s role and asks it to base its conclusions on evidence. The agent should understand the request, choose an approach, act, verify the result, and report back.
- **Guidelines.** The model should read files before editing them, preserve the user’s changes, and ask before taking actions that are hard to reverse or affect shared resources.
- **Tools.** This section explains when to use each tool and when to avoid it. It also describes how to choose among tools with overlapping capabilities.
- **Skills.** Names and short descriptions let the model decide which workflows apply. It can then call `skill_tool` to load the relevant instructions.
- **Instructions.** Project conventions can affect the very first command the model runs. The system prompt therefore includes both global instructions and project guidance from files such as `AGENTS.md`.

**Context Assembly**

The first entry in `messages` is the system prompt. Tool names, descriptions, and argument schemas go in a separate `tools` field. The remaining messages follow in this order.

- **Memory.** The model sees an up-to-date index of global and project memories. Each entry gives a name, description, and path so the model can read the full text on demand.
- **Runtime Context.** Each request includes the current working directory, operating system, shell, and date.
- **Conversation History.** User messages, model responses, tool calls, and results appear in chronological order.
- **Reminders.** While Plan mode is active, each request ends with a reminder to explore without making changes. A warning about repeated tool calls appears only on the next request.

When a prompt cache requires an exact prefix match, only the text before the first difference between requests can be reused.[^loop] The cost of changing a piece of context depends in part on **how much unchanged text comes after it**. A one-line change to the memory index can break the shared prefix before the conversation begins. Appending a Plan mode reminder can leave the entire history reusable.

### Feedback from the Environment

> What changed in the environment? What did the model learn about it, and can it act on that feedback?

Suppose a tool writes a file and execution stops before it reports back. The conversation may contain a call with no corresponding result. When Arktor prepares the next request, it marks the result as missing. A model that assumes the write failed may try it again. A model that knows the outcome is uncertain has a reason to check the file first.

Even when a tool runs successfully and reports back, the harness still has to decide how to present the result. Tool granularity determines how much work a single call does. Feedback granularity determines which results the model sees and in how much detail. A single call can search an entire repository yet show the model only the first match.

The SWE-agent authors compared three search interfaces using GPT-4 Turbo on the 300 tasks in SWE-bench Lite.[^swe] With only shell commands available for search, the agent resolved 15.7% of the tasks.

- **Iterative search.** The interface opened the first match in context. The authors observed the model calling `next` repeatedly, sometimes spending much of its budget on a single search. The resolution rate fell to **12.0%**.
- **Summarized search.** The interface listed each file and its match count. The model could choose which file to open, and the tool suggested narrowing the query when there were too many matches. The resolution rate rose to **18.0%**.

Showing one match at a time encourages the model to inspect the next one. Grouping matches by file encourages it to decide where to look first. Yet a file path and a count reveal little about what matched.

Arktor’s `grep_files` reports the total number of matching lines and files, then shows a page of excerpts with paths and line numbers. If a search for `Client` reveals the class definition, the model can open the file at that line. If it sees mostly constructor calls, it can narrow the query to `class Client`.

The way a tool presents its results can guide the model’s behavior implicitly. A tool can also make that guidance explicit. `read_file` supplies the next offset when there’s more to read. When an edit matches several locations, `edit_file` suggests providing more surrounding text or explicitly replacing all occurrences. `paper_search` reminds the model to request additional metadata only when a required field is missing.

Beyond the content of tool feedback, behavioral guidance can also be built into the execution loop. For example, `LoopDetector` detects repeated tool calls and progressively intervenes, from suggesting a different approach to terminating the turn.

## Making Progress on Long-Horizon Tasks

Longer tasks give the agent more work to coordinate and more information to carry forward.

### Organizing and Sustaining Work

> As the task evolves, how should the agent organize the work and keep it moving?

**Task Planning.** The model rarely knows every step of a long task in advance. As new information comes in, it can use `todo_write` to add tasks, revise their order, and track progress. The task list gives the model and the user a shared view of what remains to be done.

**Subagents.** Delegation works well when the main agent can act on the findings and supporting evidence without retracing the investigation. With `sub_agent`, the main agent specifies what evidence to bring back. The subagent conducts the investigation in a separate context with tools suited to its role.

**Background Execution.** When the agent has other work it can do while waiting for a result, it can run a command, parse a document, or delegate a task in the background. The harness delivers the result before the model’s next step. If the turn has already ended, the harness can start another one.

**A turn can end before the work is finished. The work can finish before the user’s goal is met.**

The model may have missed a requirement when it made the plan. Asked to test both valid and invalid inputs, it could test only valid inputs and still check off every item on its list.

When a user sets a goal with `/goal`, Arktor stores the original goal separately so it survives context compression intact. Once the turn ends and the agent has processed any background results, a separate model call extracts the requirements from the original goal and checks each one against the conversation and tool results. It then confirms completion, identifies a blocker, or tells the main agent what to do next.

### Managing Context Over Time

> As information accumulates, what should stay in context, and what can the model recover when it needs it?

A detailed tool result may be essential to one decision and unnecessary for most of the steps that follow. When a few long outputs take up much of the context, setting them aside can free enough space to keep the rest of the conversation intact.

Lindenbauer et al. tested five model configurations with SWE-agent on SWE-bench Verified. Masking older tool outputs while retaining the actions that produced them was competitive with summarization in both cost and task success.[^trap]

- **Pruning.** The model may still need to verify an exact value or revisit an error message. In saved sessions, Arktor archives long tool outputs from older exchanges and keeps the original call in context alongside a path to the full result.
- **Summarization.** If the history is still too long, Arktor summarizes older exchanges. What matters in those exchanges depends on how the task has evolved, so the model writing the summary also sees the recent conversation. The prompt asks it to capture the user’s goal, explain key decisions, and record what the agent has tried and what still needs to be done.
- **Trimming.** If the request still exceeds the token budget, the harness gives priority to recent messages and keeps tool calls together with their results.

In a saved session, each summary points back to the exchanges it replaces. The summary can preserve the reason for a decision while the archive preserves the evidence behind it.

**Memory.** Some information remains useful long after a task is complete. User preferences, project decisions, and lessons learned from earlier work can all shape how the agent approaches future tasks.

Claude Code, Codex, and Arktor differ in how they divide the responsibility for maintaining these memories. In Arktor, the model decides what to remember, while a dedicated `memory_tool` handles organization and indexing.

**Resume.** Resuming a task involves two levels of continuity. At the model level, the agent needs enough context to decide how to proceed. At the harness level, the system must restore the execution state, including tool state and session permissions.

## Keeping Humans in the Loop

An agent harness also has to work for the person on the other side of the terminal. I often switch to something else after handing a task to an agent. By the time I return, the agent may have made a decision I want to revisit.

> How can users follow the agent’s progress and intervene when necessary?

Dhanorkar and colleagues interviewed 17 experienced developers about how they supervised software agents. Some participants described glancing at the agent’s work occasionally or waiting until the end to review the result.[^oversight]

**Task Progress.** A user returning to the terminal should be able to tell what the agent is working on and how far it has progressed without reading through the entire conversation.

Arktor streams the model’s responses in Markdown. For tool calls, the terminal shows the tool name and key arguments, summarizes the result, and selectively expands details based on the type of operation.

For a shell command, the exit code and the last line of output often suffice. For a task list, the terminal shows the current task alongside completed and pending items.

**User Interaction.** Users can add context to the conversation, run commands themselves, and adjust how the agent works.

- **Text.** The terminal supports multiline editing. When users paste long blocks of code or logs, the input area shows a compact placeholder. The message retains the full text and its formatting.
- **Files and Attachments.** Users can reference files and directories with `@` and attach images and PDFs to their messages.
- **Shell Commands.** Prefixing a command with `!` runs it directly in the shell. The command and its output enter the conversation, so the agent can pick up where the user left off.
- **Slash Commands.** Users can manage sessions, configure the model, switch execution modes, and control tasks, among other things.

**Approval.** Codex has long supported full access. Claude Code took a more cautious approach, initially asking users to approve commands and file edits by default. Even its newer Auto mode uses a classifier that can block proposed actions.

Arktor’s Auto mode offers a middle ground through resource-aware approvals. Users can approve a single call or grant the same tool permission for the rest of the session, limited to a path, a host, or a command name.

**Mode.** Users can switch between Ask, Auto, and YOLO to control when tool calls require approval. Plan mode lets them agree on an approach with the agent before implementation while keeping the current approval policy in place.

**Adjusting Execution.** Users can interrupt the current turn to redirect the agent. Foreground execution stops, and any edits already made remain on disk.

When the user sends the next message, Arktor alerts the model to changes in tracked files. If a file has changed since the agent last read or wrote it, `edit_file` requires the agent to read it again before editing.

## Supporting Evaluation and Training

Arktor provides a headless CLI and a Python SDK for running tasks in evaluation and training environments.

To see how these choices affect performance over a complete task, we compared Arktor with other widely used harnesses while holding the model fixed.

The evaluation covered SWE-bench, Terminal-Bench, and a benchmark we designed in-house. Across these tests, Arktor’s overall performance was on par with the other harnesses.

For training, we keep a separate trajectory for each agent, pairing each action with the context the model saw at that step.

## The Future of the Agent Harness

If the way a model interacts with its environment remains the same, I think there is a limit to how much we can improve an agent’s performance through harness design alone. As the harness matures, the focus may gradually shift toward improving the user experience. More capable models may also need fewer specialized tools and less guidance during execution.

Full-duplex models are already changing how agents interact with their environment. MiniCPM-o 4.5 uses time-division multiplexing to interleave audio and video inputs with the model’s output. At the start of each time slice, the model takes in new observations and decides whether to keep listening or speak.[^minicpmo] DuplexOne extends this approach by unifying listening, speaking, and tool use in a single policy.[^duplexone] OpenAI’s Skydive combines streaming inference with real-time computer control, allowing users to guide the agent as it works.[^skydive]

One direction worth exploring is how soon new input can influence a response. A model could, for instance, process incoming audio or video during continuous decoding and use the newly encoded information to predict the very next token. The harness could maintain continuous two-way communication with the model, passing in new observations and tool results as they arrive.

Designing a general-purpose harness for full-duplex interaction and asynchronous execution, with minimal reliance on application-specific control logic, is one direction for future research.

[^arktor]: ygyang. *Arktor*. github.com/ygyang11/Arktor
[^claude]: Anthropic (2025). *Raising the bar on SWE-bench Verified with Claude 3.5 Sonnet*. Anthropic Engineering.
[^codex]: OpenAI. *Codex*. github.com/openai/codex
[^mini]: SWE-agent. *mini-SWE-agent*. github.com/SWE-agent/mini-swe-agent
[^pi]: Pi contributors. *Pi*. github.com/earendil-works/pi
[^tools]: Ken A. (2025). *Writing effective tools for agents — with agents*. Anthropic Engineering.
[^loop]: Bolin, M. (2026). *Unrolling the Codex agent loop*. OpenAI.
[^swe]: Yang et al. (2024). *SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering*. arXiv:2405.15793.
[^trap]: Lindenbauer et al. (2025). *The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management*. arXiv:2508.21433.
[^oversight]: Dhanorkar et al. (2026). *Human oversight of agentic systems in practice: Examining the oversight work, challenges, and heuristics of developers using software agents*. arXiv:2606.05391.
[^minicpmo]: Cui et al. (2026). *MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction*. arXiv:2604.27393.
[^duplexone]: DuplexOne Team (2026). *DuplexOne: Real-Time Tool and Computer Use with a Single Full-Duplex Policy*. arXiv:2612.40869.
[^skydive]: OpenAI (2026). *Meet Skydive*.
