# ReelRank — notes for Codex

- To make an episode from a script the user gives you, follow **CODEX.md**: you are the writer and the editor (gather → look at the footage → write the narration → timing → cut an edit list → draft and review, at least twice → build → report).
- Writing reference: **docs/style.md**. Editing principles: **docs/editing.md**. Both are principles to judge by, not templates.
- Final videos are always rendered with `python -m reelrank build`. Do not write your own editing or rendering scripts, and do not edit code under `reelrank/` while making an episode; report problems instead.
- Never write API keys into files other than the user's local `config.yaml`.
- Windows: run commands from the project folder; `make.bat` / `preview.bat` accept a dragged episode file.
