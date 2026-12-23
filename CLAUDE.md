@AGENTS.md

## Claude Code

The roles above are defined in `.claude/agents/`, which fixes each one's model and
effort. Your own (main chat) model is the user's `/model` choice.

| Role | Agent | Model | Effort |
|---|---|---|---|
| Research | `research` | Opus 5.6 | xhigh |
| Coder | `coder` | Sonnet 5.6 | xhigh |
| Reviewer | `reviewer` | Opus 5.6 | high |
| Tracker writer | `tracker-writer` | Sonnet 5.6 | medium |
| Ops | `ops` | Haiku 5.5 | medium, or high for analysis |

- **Keep them persistent:** note each agent's ID when you create it and continue it
  with SendMessage. "Fresh reviewer" (or any role) means start a new one.
- Git commit, push and status need no agent.
- Each agent keeps notes in `.claude/agent-memory/<name>/`; commit them with the work.
- Give an agent a complete brief: the unit's ID, goal, the document, and what to
  return. Give the reviewer the goal and document, not the coder's reasoning.
