# Mistral-5 tool-call recovery — issue #263

**Status:** Implemented in the working tree on `bug/mistral-tool-call-issue-263`; unit-tested, not yet committed or opened as a PR.  
**Issue:** [BlivionIaG/hix2#263](https://github.com/BlivionIaG/hix2/issues/263)  
**Issue opened:** 2026-12-23T23:22:36Z  
**Base:** local `main` at `f2d50a8` in `/home/rteng/git/hix2-issue-263`

## Summary

Issue #263 reports that Mistral-5 can emit tool calls with grammar deviations. The native parser previously rejected those payloads and returned the raw marker/argument text as assistant content instead of structured `tool_calls`.

The parser in `src/model/mistral5/tools.zig` now has a conservative recovery path for the reported malformed forms. Valid Mistral calls continue through the existing parser first; recovery runs only when that fast path fails. Payloads that cannot be recovered safely still fall back to raw text.

## Recovered cases

| Issue case | Recovery behavior |
|---|---|
| `ARGS` used where the call-ID separator is expected | Recognizes the call ID and parses the JSON after the second `ARGS` marker. |
| Call ID glued directly to argument JSON | Separates the ID prefix from the JSON object. |
| Tool name glued to arguments without the expected separator | Splits the function name and repairs the argument fragment. |
| Missing opening brace and unquoted JSON keys | Adds the missing object delimiter and quotes bare keys where unambiguous. |
| Trailing commas in argument JSON | Removes commas immediately before a closing delimiter or end of input. |
| Legacy JSON-array tool-call form | Converts `name`/`tool` and `arguments`/`parameters` entries into native tool calls. |

The recovery path validates the repaired JSON before committing a call. It does not attempt to repair arbitrary malformed input.

## Files changed

- `src/model/mistral5/tools.zig` — native parser recovery and regression tests for issue #263.
- `docs/MISTRAL5_TOOL_CALL_ISSUE_263.md` — this document.

## Validation

- `zig test src/model/mistral5/tools.zig`: **12/12 tests passed**, including regression tests for all six issue cases.
- `zig build test --summary all`: **87/87 build steps succeeded; 1027 tests passed, 3 skipped**.

## Patch provenance and PR notes

The exported patches in `/home/rteng/git/hix2-issue-263-patches/` were written for an older `Router`-based server layout and did not apply cleanly to this `main`. The relevant recovery logic was ported to the current native parser in `src/model/mistral5/tools.zig`; the older `b338a59` and `362bab2` patches were not applied.

Before opening a PR:

1. Rebase or update the branch if remote `main` has advanced.
2. Run a live Mistral-5 streaming and non-streaming tool-loop check.
3. Run the project’s ReleaseFast/ISA/linkage checks as required.
4. Configure GitHub authentication. This machine currently has no `gh` executable and no GitHub MCP server configured.

No commit, push, or PR has been created.
