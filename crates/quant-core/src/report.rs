//! Self-contained offline HTML visual report generator (`anvil-quant report`).
//!
//! Zero external fonts, CDNs, or scripts — renders inline SVG charts and print-ready styles
//! matching `DESIGN.md` Operate-mode palette.

use crate::card::ModelCardInput;
use serde_json::Value;

fn esc_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn render_category_svg(eval_json: Option<&Value>) -> String {
    let Some(val) = eval_json else {
        return "<p class=\"muted\">No category-sliced evaluation report attached to this run yet.</p>".to_string();
    };
    let Some(obj) = val
        .get("metrics")
        .and_then(|m| m.get("by_category"))
        .and_then(Value::as_object)
    else {
        return "<p class=\"muted\">Evaluation report contains no per-category KLD breakdown.</p>".to_string();
    };
    if obj.is_empty() {
        return "<p class=\"muted\">No category entries recorded.</p>".to_string();
    }
    let mut rows: Vec<(String, f64)> = obj
        .iter()
        .filter_map(|(k, v)| v.get("mean_kl_divergence").and_then(Value::as_f64).map(|kl| (k.clone(), kl)))
        .collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    let max_kl = rows.iter().map(|(_, v)| *v).fold(0.05_f64, f64::max);
    let bar_h = 28;
    let gap = 12;
    let top_pad = 12;
    let height = top_pad + rows.len() * (bar_h + gap) + 12;
    let label_w = 170;
    let chart_w = 380;
    let mut svg = format!(
        "<svg viewBox=\"0 0 640 {height}\" width=\"100%\" role=\"img\" aria-label=\"Category KLD comparison chart\" style=\"max-width:640px;display:block;\">"
    );
    for (idx, (cat, kl)) in rows.iter().enumerate() {
        let y = top_pad + idx * (bar_h + gap);
        let fill_w = ((kl / max_kl) * (chart_w as f64)).clamp(4.0, chart_w as f64);
        let color = if *kl <= 0.15 {
            "#34d399"
        } else if *kl <= 1.0 {
            "#fbbf24"
        } else {
            "#f87171"
        };
        svg.push_str(&format!(
            "<text x=\"0\" y=\"{}\" fill=\"#cbd5e1\" font-family=\"ui-sans-serif,system-ui,sans-serif\" font-size=\"13\">{}</text>",
            y + 19,
            esc_html(cat)
        ));
        svg.push_str(&format!(
            "<rect x=\"{label_w}\" y=\"{y}\" width=\"{chart_w}\" height=\"{bar_h}\" rx=\"6\" fill=\"#1b2538\"/>"
        ));
        svg.push_str(&format!(
            "<rect x=\"{label_w}\" y=\"{y}\" width=\"{fill_w:.1}\" height=\"{bar_h}\" rx=\"6\" fill=\"{color}\"/>"
        ));
        svg.push_str(&format!(
            "<text x=\"{}\" y=\"{}\" fill=\"#eef2f7\" font-family=\"ui-monospace,monospace\" font-size=\"12\" font-variant-numeric=\"tabular-nums\">{kl:.4}</text>",
            label_w + chart_w + 12,
            y + 19
        ));
    }
    svg.push_str("</svg>");
    svg
}

pub fn render_html_report(input: &ModelCardInput, eval_json: Option<&Value>) -> String {
    let bpw = input
        .effective_bpw
        .map(|v| format!("{v:.2} bpw"))
        .unwrap_or_else(|| "pending".to_string());
    let kl = input
        .mean_kl
        .map(|v| format!("{v:.5}"))
        .unwrap_or_else(|| "pending".to_string());
    let top1 = input
        .top1_pct
        .map(|v| format!("{v:.2}%"))
        .unwrap_or_else(|| "pending".to_string());
    let ppl = input
        .ppl
        .map(|v| format!("{v:.3}"))
        .unwrap_or_else(|| "pending".to_string());
    let grade = input.grade.as_deref().unwrap_or("UNGRADED");
    let grade_color = match grade {
        "EXCELLENT" | "GOOD" => "#34d399",
        "CAUTION" => "#fbbf24",
        "DEGRADED" | "COLLAPSED" => "#f87171",
        _ => "#9aa8be",
    };
    let vram = input
        .weights_gib_per_gpu
        .map(|v| format!("{v:.2} GiB/GPU"))
        .unwrap_or_else(|| "pending".to_string());
    let kv = input
        .kv_tokens_int8
        .map(|v| format!("{v} tokens"))
        .unwrap_or_else(|| "pending".to_string());

    let mut checks_html = String::new();
    for item in &input.tested_checks {
        checks_html.push_str(&format!(
            "<li class=\"ok\"><span class=\"badge\">PASS</span>{}</li>",
            esc_html(item)
        ));
    }
    for item in &input.pending_checks {
        checks_html.push_str(&format!(
            "<li class=\"pend\"><span class=\"badge\">PEND</span>{}</li>",
            esc_html(item)
        ));
    }

    let meta_json = serde_json::to_string_pretty(&serde_json::json!({
        "schema": "anvil-quant-model-card/v1",
        "base_model": input.base_model,
        "format": input.target_format,
        "calibration_recipe": input.calibration_recipe,
        "min_engine_version": input.min_engine_version,
        "metadata": input.metadata,
    }))
    .unwrap_or_else(|_| "{}".to_string());

    let chart_svg = render_category_svg(eval_json);

    format!(
        r#"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title} — Anvil Quant Report</title>
  <style>
    :root {{ color-scheme:dark; --bg:#0b0f17; --panel:#131b2b; --border:#223047; --fg:#eef2f7; --muted:#9aa8be; --accent:#38bdf8; --ok:#34d399; --warn:#fbbf24; --bad:#f87171; }}
    * {{ box-sizing: border-box; }}
    body {{ margin:0; padding:28px 20px; font-family:ui-sans-serif,system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--fg); line-height:1.55; }}
    main {{ max-width:960px; margin:0 auto; display:grid; gap:18px; }}
    header {{ display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; padding-bottom:14px; border-bottom:1px solid var(--border); }}
    h1 {{ margin:0; font-size:1.35rem; letter-spacing:-0.015em; }}
    h2 {{ margin:0 0 12px; font-size:0.95rem; color:var(--accent); font-weight:600; }}
    .grade {{ font-family:ui-monospace,monospace; font-size:0.8rem; font-weight:700; padding:4px 10px; border-radius:999px; border:1px solid {grade_color}; color:{grade_color}; }}
    .panel {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:18px 20px; }}
    .table-wrap {{ overflow-x:auto; }}
    table {{ width:100%; border-collapse:collapse; font-size:0.875rem; }}
    th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); }}
    th {{ color:var(--muted); font-weight:600; }}
    td.num {{ font-family:ui-monospace,monospace; font-variant-numeric:tabular-nums; }}
    ul.checks {{ list-style:none; margin:0; padding:0; display:grid; gap:8px; font-size:0.875rem; }}
    ul.checks li {{ display:flex; align-items:center; gap:10px; }}
    .badge {{ font-family:ui-monospace,monospace; font-size:0.7rem; font-weight:700; padding:2px 7px; border-radius:6px; border:1px solid var(--border); }}
    li.ok .badge {{ color:var(--ok); border-color:rgba(52,211,153,0.45); }}
    li.pend .badge {{ color:var(--warn); border-color:rgba(251,191,36,0.45); }}
    pre {{ margin:0; padding:14px; background:#0d1320; border:1px solid var(--border); border-radius:8px; overflow-x:auto; font-family:ui-monospace,monospace; font-size:0.8rem; color:#dbeafe; }}
    .muted {{ color:var(--muted); font-size:0.85rem; margin:0; }}
    @media print {{ body {{ background:#fff; color:#111827; padding:0; }} .panel {{ background:#fff; border-color:#d1d5db; }} pre {{ background:#f3f4f6; color:#111827; border-color:#d1d5db; }} }}
  </style>
</head>
<body>
  <main>
    <header>
      <div>
        <h1>{title} — Quantization Report</h1>
        <p class="muted">Offline self-contained receipt · Zero external assets · Public-safe metadata</p>
      </div>
      <span class="grade">{grade_esc}</span>
    </header>
    <section class="panel">
      <h2>Summary Metrics</h2>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Metric</th><th>Value</th></tr></thead>
          <tbody>
            <tr><td>Base Model</td><td class="num">{base}</td></tr>
            <tr><td>Format / Method</td><td class="num">{fmt}</td></tr>
            <tr><td>Effective Bits / Weight</td><td class="num">{bpw}</td></tr>
            <tr><td>Weights / GPU</td><td class="num">{vram}</td></tr>
            <tr><td>Estimated int8 KV Capacity</td><td class="num">{kv}</td></tr>
            <tr><td>Mean KLD (vs. teacher)</td><td class="num">{kl}</td></tr>
            <tr><td>Top-1 Token Match</td><td class="num">{top1}</td></tr>
            <tr><td>Perplexity</td><td class="num">{ppl}</td></tr>
          </tbody>
        </table>
      </div>
    </section>
    <section class="panel">
      <h2>Category KLD Breakdown (Lower Is Better)</h2>
      {chart_svg}
    </section>
    <section class="panel">
      <h2>Tested vs. Pending Checks</h2>
      <ul class="checks">{checks_html}</ul>
    </section>
    <section class="panel">
      <h2>Provenance &amp; Recipe Metadata</h2>
      <pre>{meta_esc}</pre>
    </section>
  </main>
</body>
</html>
"#,
        title = esc_html(&input.model_name),
        grade_esc = esc_html(grade),
        base = esc_html(&input.base_model),
        fmt = esc_html(&input.target_format),
        bpw = esc_html(&bpw),
        vram = esc_html(&vram),
        kv = esc_html(&kv),
        kl = esc_html(&kl),
        top1 = esc_html(&top1),
        ppl = esc_html(&ppl),
        chart_svg = chart_svg,
        checks_html = checks_html,
        meta_esc = esc_html(&meta_json),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runs::{PlanSignatureInput, RunRecord};

    #[test]
    fn renders_offline_html_with_svg_chart_and_no_external_cdns() {
        let run = RunRecord::new(
            "smoke-report".to_string(),
            "SmolLM2-135M".to_string(),
            "fit-vram".to_string(),
            PlanSignatureInput {
                method: "hadamard".to_string(),
                bits: Some(4),
                group_size: 64,
                target_bpw_milli: None,
                min_bits: 3,
                max_bits: 16,
                corpus_digest: None,
                extra_keep: vec![],
            },
        )
        .unwrap();
        let eval = serde_json::json!({
            "metrics": {
                "by_category": {
                    "coding": { "mean_kl_divergence": 0.12 },
                    "json": { "mean_kl_divergence": 0.08 }
                }
            }
        });
        let html = render_html_report(&ModelCardInput::from_run(&run), Some(&eval));
        assert!(html.contains("<!doctype html>"));
        assert!(html.contains("<svg "));
        assert!(html.contains("coding"));
        assert!(!html.contains("https://"));
        assert!(!html.contains("http://"));
        assert!(!html.contains("/home/"));
    }
}
