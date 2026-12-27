# DESIGN.md — Anvil Quant Studio (`Operate` Mode)

Anvil Quant Studio is a restrained, high-contrast workstation interface built for focused engineering tasks on `127.0.0.1` with zero external fonts, scripts, or network requests.

## Visual World & Surface Hierarchy

- **Base canvas:** Deep slate (`#0b0f17`) suited to long workstation sessions beside terminals and logs.
- **Secondary chrome (sidebar / header):** `#101622` separated by a single `1px solid #1f2a3d` rule.
- **Content surface (cards / panels):** `#131b2b` with `1px solid #223047` border and `12px` radius. Elevation is declared once via border (no stacked drop shadows or nested cards).
- **Text hierarchy:** Primary `#eef2f7` (`>= 13:1` contrast), secondary `#9aa8be` (`>= 6.5:1`), muted labels `#7c8da6`.
- **Single active accent:** Technical cyan-blue (`#38bdf8`) reserved for primary actions, active nav indicator, and slider tracks.
- **Semantic state tokens:** Ready/Pass `#34d399`, Busy/Protected `#fbbf24`, Error/Fail `#f87171`, Info `#60a5fa` — always paired with a text label or consistent-stroke inline SVG icon (never color alone, never emoji icons).

## Typography & Data Density

- **One sans family:** `ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif` for headings, labels, navigation, and controls.
- **Monospace only for code, IDs, logs, and measurements:** `ui-monospace, SFMono-Regular, Menlo, Consolas, monospace` with `font-variant-numeric: tabular-nums` so VRAM, KLD, BPW, and tok/s columns align cleanly.
- **Fixed rem scale:** `1.25rem` page title, `0.95rem` section headings, `0.875rem` body/table copy, `0.78rem` compact metadata labels. No kicker eyebrows above headings.

## Layout & Responsive Structure

- **Desktop (`>= 960px`):** `228px` fixed left sidebar + top GPU protection status bar + spacious main task pane (`max-width: 1180px`, `minmax(0, 1fr)` grids so long commands wrap cleanly with `0px` horizontal overflow).
- **Mobile (`<= 959px`):** Collapsible single-row horizontal tab navigation, stacked single-column panels, horizontally scrollable data tables wrapped in `overflow-x: auto`.
- **Interactive state coverage:** Every button, input, and tab ships visible `:hover`, `:focus-visible` outline (`2px solid #38bdf8`), `:active`, `:disabled`, loading, empty, and error states.
- **Motion:** Fast state transitions (`150ms ease-out`) only — no page-load choreography or decorative animations.

## Documentation & Report Parity

Self-contained HTML reports (`anvil-quant report`) share the same neutral palette, tabular numerals, inline SVG chart styling, and `>= 4.5:1` contrast rules while adding clean `@media print` styles for sharing or archival PDF export.
