# Session Management Guide

## Quick Start for New Sessions

At the beginning of each Claude session, say:

```
Read .claude/PROJECT_STATE.md and continue from session [ID]
```

Or list sessions:
```
List available sessions from .claude/SESSIONS.md
```

---

## Session Index

### Active Sessions

| ID | Date | Focus | Status | Next Action |
|---|---|---|---|---|
| 001 | 2026-02-08 | PE-FL Planning | ✅ Complete | Start implementation (Session 002) |
| 002 | TBD | MA Aggregator Implementation | 🟡 Next | Implement MABasedAggregator |

### Completed Sessions

_(None yet)_

---

## Session Templates

### Starting a New Session
```markdown
## Session [ID]: [Title]
**Date**: YYYY-MM-DD
**Focus**: [Main goal]
**Previous Session**: [ID] or "Initial session"

### Context from Previous Session
- [Key decision/finding 1]
- [Key decision/finding 2]

### Goals for This Session
- [ ] Goal 1
- [ ] Goal 2

### Outcomes
[To be filled at end]

### Decisions Made
[To be filled at end]

### Next Session Should Focus On
[To be filled at end]
```

---

## Session Naming Convention

Format: `session-[XXX]-[keyword]`

Examples:
- `session-001-planning` - Initial planning
- `session-002-pe-integration` - PE integration work
- `session-003-experiments` - Running experiments
- `session-004-paper-writing` - Paper revision

---

## Token Management Strategy

### What to Keep in Memory (Read Every Session)
- `.claude/PROJECT_STATE.md` - Current state, active decisions
- `CLAUDE.md` - Codebase architecture (stable reference)

### What to Archive (Read Only When Needed)
- `.claude/sessions/session-XXX.md` - Detailed session logs
- `.claude/decisions/` - Detailed decision records with rationale

### What to Regenerate
- Code exploration - Use Explore agents as needed, don't store detailed code dumps

---

## Decision Record Template

For major decisions, create: `.claude/decisions/YYYY-MM-DD-decision-title.md`

```markdown
# Decision: [Title]

**Date**: YYYY-MM-DD
**Session**: [ID]
**Status**: Proposed | Accepted | Superseded

## Context
[Why this decision needed]

## Options Considered
1. **Option A**: [Description]
   - Pros: ...
   - Cons: ...

2. **Option B**: [Description]
   - Pros: ...
   - Cons: ...

## Decision
[What was chosen and why]

## Consequences
[Implications for implementation]
```

---

## File Structure

```
/Users/marenwen/FL/
├── .claude/
│   ├── PROJECT_STATE.md          # Current state - READ FIRST
│   ├── SESSIONS.md                # This file - session index
│   ├── sessions/                  # Detailed session logs
│   │   ├── session-001-planning.md
│   │   ├── session-002-*.md
│   │   └── ...
│   ├── decisions/                 # Major decision records
│   │   ├── 2026-02-08-route-selection.md
│   │   └── ...
│   └── plans/                     # Claude plan files
│       └── *.md
├── CLAUDE.md                      # Codebase guide (stable)
└── clustered-fl/                  # Main codebase
```
