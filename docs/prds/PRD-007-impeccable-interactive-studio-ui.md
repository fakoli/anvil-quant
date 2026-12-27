# PRD-007 — Interactive Offline Studio UI (`Operate` Mode)

**Target release:** `v0.2.0`
**Status:** Implemented & Verified

## Problem Statement

The `v0.1` web view in `studio.rs` was a read-only dashboard of static tables and copy-paste CLI snippets. First-time users—and anyone evaluating the tool like a paid desktop product—expect an interactive, zero-friction workbench where they can explore tradeoffs, launch jobs safely on a free GPU, watch live logs, inspect reports, and smoke-compare Teacher vs. Student responses in one place.

## Design Direction (`DESIGN.md`, Impeccable `Operate` Mode)

- **100% offline & zero external dependencies:** Embedded HTML/CSS/JS inside `crates/cli/src/studio.rs`, bound strictly to `127.0.0.1`.
- **Restrained workstation surface:** Slate-ink neutral layers, single crisp cyan/blue active accent, semantic state vocabulary (ready/busy/protected/running/failed), tabular numerals for VRAM/KLD/tok/s, consistent stroke SVG icons (no emoji icons, no kicker eyebrows, no nested cards).
- **Allowlisted execution only:** Backend accepts only typed allowlisted `anvil-quant` operations (`auto`, `eval`, `export`, `verify-export`, `kernel verify`, `runs resume`)—never arbitrary shell commands. Bounded request body (`64 KiB`) and threaded HTTP listener so live polling never blocks on long jobs.

## Interactive Views & APIs

1. **Planner & Presets (`GET /api/status`, `GET /api/models`, `GET /api/presets`, `POST /api/plan`):**
   - Live GPU protection strip (`BUSY · Protected` vs. `FREE · Auto-Selected`).
   - Four hardware × goal presets (*Dual 96 GB Blackwell — Max Context (DCP=2)*, *Single 96 GB — Balanced 4-bit*, *Single 24 GB — Coding Quality*, *Small Proxy — Fast Smoke*).
   - Interactive BPW slider + TP/DCP/VRAM/context controls recalculating live KV bars (`fp16`, `fp8`, `int8`, `nvfp4`) and exact CLI command.
   - One-click **Launch Job** action directly from the configured plan.
2. **Active Jobs & Logs (`POST /api/jobs`, `GET /api/jobs`, `GET /api/jobs/<id>`, `POST /api/jobs/<id>/cancel`):**
   - Spawns allowlisted `anvil-quant` child processes safely on `--gpu-index auto`, streams ring-buffered logs, displays elapsed time/status, and supports clean cancellation.
3. **Runs, Cards & HTML Reports (`GET /api/runs`, `GET /api/runs/<id>/card`, `GET /api/runs/<id>/report`):**
   - Clickable run table opening rendered Markdown model cards and full offline HTML visual reports.
4. **Teacher vs. Student Chat (`POST /api/chat`):**
   - Side-by-side prompt runner invoking `anvil-quant chat --compare-teacher --gpu-index auto --json` with tok/s comparison.

## Acceptance Criteria

- Renders cleanly with zero console errors and zero horizontal overflow at both desktop (`1280×800`) and mobile (`390×844`) viewports.
- Live GPU protection badges reflect real host state (`gpu0` protected, `gpu1` free).
- Changing BPW slider or clicking a preset updates `/api/plan` KV bars and CLI preview instantaneously.
- Runs & Report viewer displays recorded runs and opens the embedded HTML report cleanly.
