# Agent instructions

## Python
- Run Python, pip, scripts, and tests with the project venv, not the system or IDE interpreter, unless the user asks otherwise.
  - **Windows:** `venv\Scripts\python.exe`
  - **Unix/macOS:** `venv/bin/python`

## Scope & Behavior
- **KISS:** Default to the simplest viable solution. Create new structures if they keep code clean, but avoid over-engineering.
- **DRY:** Extract repeated logic into protected methods or functions.
- **Focused Changes (no additive patching):** Fix the root cause by integrating into existing logic, not by appending code or state flags. The allowed scope depends on the level:
  1. Free: rewrite the functions the task changes or that sit on its execution path; extract helpers and remove duplication inside them.
  2. Free, if the clean solution needs it: change members of the same class.
  3. Ask First: change public interfaces, touch other classes or files.
  4. Forbidden: drive-by formatting, renames, or refactoring unrelated to the task.
- **Ask First:** If a significant out-of-scope change is needed, briefly state the conflict and ask for permission before proceeding.
- Remove dead, unreachable, or obsolete code left behind by your changes.

## Exceptions
- Do not swallow exceptions to finish a task, hide a failure, or make a run pass. Forbidden: bare `except:`, `except Exception: pass`, `contextlib.suppress(...)`, and handlers that only log and continue when the failure invalidates the result.
- Catch only a specific expected exception, and only to recover, re-raise with context, or apply an explicit documented fallback.
