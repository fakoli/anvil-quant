//! Interactive terminal cockpit & threaded offline `127.0.0.1` Studio web server (`PRD-007`).

use std::collections::BTreeMap;
use std::io::{self, BufRead, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, ExitCode, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anvil_quant_core::{
    PlanRequest, PlanSignatureInput, RunRecord, RunStatus, default_runs_dir,
    discover_archived_models, format_plan_text, list_runs, load_operator_config, load_run,
    plan_model_dir, render_html_report, render_model_card, run_preflight, save_run,
};

use crate::commands::hydrate_card_input;
use crate::gpu_guard;

const STUDIO_HTML: &str = include_str!("studio_ui.html");
const MAX_BODY_BYTES: usize = 64 * 1024;
const MAX_LOG_BYTES: usize = 128 * 1024;

struct JobEntry {
    id: String,
    kind: String,
    status: String,
    started_at: Instant,
    finished_secs: Option<f64>,
    logs: Arc<Mutex<String>>,
    child: Option<Arc<Mutex<Child>>>,
}

#[derive(Default)]
struct StudioState {
    jobs: BTreeMap<String, JobEntry>,
    seq: u64,
}

pub fn run_studio(web: bool, port: u16, dry_run: bool, model_override: Option<PathBuf>) -> ExitCode {
    if web {
        return run_web_studio(port);
    }
    run_terminal_studio(dry_run, model_override)
}

fn run_terminal_studio(dry_run: bool, model_override: Option<PathBuf>) -> ExitCode {
    println!("=== Anvil Quant Studio (Offline Terminal Cockpit) ===");
    println!(
        "Mode: {} · $0 API spend · strict GPU isolation",
        if dry_run { "dry-run preview" } else { "interactive" }
    );
    let pre = run_preflight(1, &[], None);
    println!(
        "\n[1/4] Preflight: page_size={} B, pcie_ok={}, warnings={}",
        pre.os_page_size_bytes,
        pre.pcie_stability.ok,
        pre.warnings.len()
    );
    for w in &pre.warnings {
        println!("      ! {w}");
    }

    let chosen_model = model_override.unwrap_or_else(|| {
        if let Ok(cfg) = load_operator_config() {
            let models = discover_archived_models(&cfg.archive_roots);
            if let Some(first) = models.first() {
                println!(
                    "\n[2/4] Found {} archived model(s); default: {}",
                    models.len(),
                    first.path.display()
                );
                return first.path.clone();
            }
        }
        println!("\n[2/4] No archived model selected; pass --model <dir> to plan a local checkpoint.");
        PathBuf::from("./models/base")
    });

    println!("\n[3/4] Choose your goal:");
    println!("  1) Fit a GPU / Target Context (>= 128K floor)");
    println!("  2) Fix a Broken Quant (--bisect-top-k + --heal)");
    println!("  3) Export & Verify (verify-export + --plant-fault)");
    println!("  4) Train a Fast Speculative Drafter");

    let choice = if dry_run {
        println!("  (dry-run) selecting option 1");
        "1".to_string()
    } else {
        print!("Select [1-4, default 1]: ");
        let _ = io::stdout().flush();
        let mut line = String::new();
        let _ = io::stdin().lock().read_line(&mut line);
        let t = line.trim();
        if t.is_empty() { "1".to_string() } else { t.to_string() }
    };

    let (goal_slug, planned_cmd) = match choice.as_str() {
        "2" => (
            "fix-broken-quant",
            format!("anvil-quant eval --teacher {} --student ./models/out --bisect-top-k 5 --gpu-index auto", chosen_model.display()),
        ),
        "3" => (
            "export-and-verify",
            format!("anvil-quant export --target nvfp4 --source {} --output ./out/nvfp4 --execute && anvil-quant verify-export --teacher {} --exported ./out/nvfp4 --target nvfp4 --gpu-index auto", chosen_model.display(), chosen_model.display()),
        ),
        "4" => (
            "train-drafter",
            format!("anvil-quant train-drafter --model {} --output ./out/drafter --draft-k 4 --verify-rollback --gpu-index auto", chosen_model.display()),
        ),
        _ => (
            "fit-vram",
            format!("anvil-quant auto --input {} --output ./out/fit --fit-vram 96 --context 131072 --method hadamard --heal --gpu-index auto", chosen_model.display()),
        ),
    };

    println!("\n[4/4] Two-Column Confirmation Plan ({goal_slug}):");
    let req = PlanRequest {
        vram_gib_per_gpu: 96.0,
        tp: 1,
        dcp: 1,
        target_bpw: 4.0,
        hadamard_block: 128,
        is_sm120: true,
        runtime_overhead_gib: 2.0,
        host_ram_tables_gib: 0.0,
        vision_gib: 0.0,
        drafter_gib: 0.0,
    };
    if let Ok(plan) = plan_model_dir(&chosen_model, &req) {
        print!("{}", format_plan_text(&plan));
    } else {
        println!("Technical Setting | What This Means For You");
        println!("--- | ---");
        println!("Target goal: {goal_slug} | Pass --model <dir> containing config.json for exact KV headroom math.");
        println!("--gpu-index auto | Skips busy GPUs automatically to protect live inference.");
    }
    println!("\nPlanned command:\n  {planned_cmd}");

    if !dry_run && chosen_model.is_dir() {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let run_id = format!("studio-{goal_slug}-{ts}");
        if let Ok(mut rec) = RunRecord::new(
            run_id.clone(),
            chosen_model
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("model")
                .to_string(),
            goal_slug.to_string(),
            PlanSignatureInput {
                method: "hadamard".to_string(),
                bits: Some(4),
                group_size: 64,
                target_bpw_milli: Some(4000),
                min_bits: 3,
                max_bits: 16,
                corpus_digest: None,
                extra_keep: vec![],
            },
        ) {
            rec.status = RunStatus::Pending;
            rec.teacher_dir = Some(chosen_model);
            let _ = save_run(&default_runs_dir(), &rec);
            println!("Recorded run `{run_id}` (inspect with `anvil-quant runs show {run_id}`).");
        }
    }
    ExitCode::SUCCESS
}

fn run_web_studio(port: u16) -> ExitCode {
    let addr = format!("127.0.0.1:{port}");
    let listener = match TcpListener::bind(&addr) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("error: failed to bind Studio UI to {addr}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let state = Arc::new(Mutex::new(StudioState::default()));
    println!("Anvil Quant Studio running offline at http://{addr} (Ctrl+C to stop)");
    for stream in listener.incoming().flatten() {
        let st = Arc::clone(&state);
        thread::spawn(move || handle_connection(stream, st));
    }
    ExitCode::SUCCESS
}

fn read_http_request(stream: &mut TcpStream) -> Option<(String, String, String)> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut chunk).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
        if buf.len() > 16 * 1024 {
            return None;
        }
    };
    let header_str = String::from_utf8_lossy(&buf[..header_end]);
    let mut lines = header_str.lines();
    let first = lines.next()?;
    let mut parts = first.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();
    let mut content_len = 0usize;
    for line in lines {
        if let Some(rest) = line.to_ascii_lowercase().strip_prefix("content-length:") {
            content_len = rest.trim().parse().unwrap_or(0).min(MAX_BODY_BYTES);
        }
    }
    let mut body = buf[header_end..].to_vec();
    while body.len() < content_len {
        let n = stream.read(&mut chunk).ok()?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
    }
    body.truncate(content_len);
    Some((method, path, String::from_utf8_lossy(&body).to_string()))
}

fn send_response(stream: &mut TcpStream, status: &str, ctype: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
}

fn handle_connection(mut stream: TcpStream, state: Arc<Mutex<StudioState>>) {
    let Some((method, path, body)) = read_http_request(&mut stream) else {
        return;
    };
    let clean_path = path.split('?').next().unwrap_or(&path);

    if method == "GET" && clean_path == "/" {
        return send_response(&mut stream, "200 OK", "text/html; charset=utf-8", STUDIO_HTML);
    }
    if method == "GET" && clean_path == "/favicon.ico" {
        return send_response(&mut stream, "204 No Content", "image/x-icon", "");
    }
    if method == "GET" && clean_path == "/api/status" {
        let pre = run_preflight(1, &[], None);
        let gpus: Vec<serde_json::Value> = gpu_guard::query_gpus()
            .into_iter()
            .map(|g| {
                let busy = g.free_mib < 4096 || g.used_pct() > 80.0;
                serde_json::json!({
                    "index": g.index,
                    "used_mib": g.used_mib,
                    "free_mib": g.free_mib,
                    "total_mib": g.total_mib,
                    "busy": busy,
                })
            })
            .collect();
        let json = serde_json::json!({
            "os_page_size_bytes": pre.os_page_size_bytes,
            "pcie_ok": pre.pcie_stability.ok,
            "warnings": pre.warnings,
            "gpus": gpus,
        });
        return send_response(&mut stream, "200 OK", "application/json", &json.to_string());
    }
    if method == "GET" && clean_path == "/api/presets" {
        let presets = serde_json::json!([
            { "id": "dual-96-max-kv", "title": "Dual 96 GB Blackwell — Max Context (DCP=2)", "summary": "TP=2, DCP=2, 2.60 bpw hadamard-asym for long-context concurrency", "vram_gib": 96, "tp": 2, "dcp": 2, "target_bpw": 2.6, "method": "hadamard-asym" },
            { "id": "single-96-balanced", "title": "Single 96 GB — Balanced 4-bit", "summary": "TP=1, DCP=1, 4.00 bpw hadamard keeping coding & tool accuracy high", "vram_gib": 96, "tp": 1, "dcp": 1, "target_bpw": 4.0, "method": "hadamard" },
            { "id": "single-24-code", "title": "Single 24 GB — Coding Quality", "summary": "TP=1, DCP=1, 3.50 bpw gptq Hessian feedback for tight consumer VRAM", "vram_gib": 24, "tp": 1, "dcp": 1, "target_bpw": 3.5, "method": "gptq" },
            { "id": "proxy-smoke", "title": "Small Proxy — Fast Smoke", "summary": "TP=1, 4.00 bpw hadamard for rapid calibration/export verification", "vram_gib": 96, "tp": 1, "dcp": 1, "target_bpw": 4.0, "method": "hadamard" }
        ]);
        return send_response(&mut stream, "200 OK", "application/json", &presets.to_string());
    }
    if method == "GET" && clean_path == "/api/models" {
        let models = load_operator_config()
            .map(|c| discover_archived_models(&c.archive_roots))
            .unwrap_or_default();
        let json = serde_json::to_string(&models).unwrap_or_else(|_| "[]".to_string());
        return send_response(&mut stream, "200 OK", "application/json", &json);
    }
    if method == "POST" && clean_path == "/api/plan" {
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&body) else {
            return send_response(&mut stream, "400 Bad Request", "application/json", r#"{"error":"invalid JSON"}"#);
        };
        let Some(model_dir) = val.get("model_dir").and_then(|v| v.as_str()) else {
            return send_response(&mut stream, "400 Bad Request", "application/json", r#"{"error":"missing model_dir"}"#);
        };
        let req = PlanRequest {
            vram_gib_per_gpu: val.get("vram_gib").and_then(|v| v.as_f64()).unwrap_or(96.0),
            tp: val.get("tp").and_then(|v| v.as_u64()).unwrap_or(1) as u32,
            dcp: val.get("dcp").and_then(|v| v.as_u64()).unwrap_or(1) as u32,
            target_bpw: val.get("target_bpw").and_then(|v| v.as_f64()).unwrap_or(4.0),
            hadamard_block: val.get("hadamard_block").and_then(|v| v.as_u64()).unwrap_or(128),
            is_sm120: true,
            runtime_overhead_gib: 2.0,
            host_ram_tables_gib: 0.0,
            vision_gib: 0.0,
            drafter_gib: 0.0,
        };
        return match plan_model_dir(std::path::Path::new(model_dir), &req) {
            Ok(plan) => send_response(
                &mut stream,
                "200 OK",
                "application/json",
                &serde_json::to_string(&plan).unwrap_or_else(|_| "{}".to_string()),
            ),
            Err(e) => send_response(
                &mut stream,
                "400 Bad Request",
                "application/json",
                &serde_json::json!({"error": e.to_string()}).to_string(),
            ),
        };
    }
    if method == "GET" && clean_path == "/api/runs" {
        let dir = resolve_studio_runs_dir();
        let runs = list_runs(&dir).unwrap_or_default();
        let json = serde_json::to_string(&runs).unwrap_or_else(|_| "[]".to_string());
        return send_response(&mut stream, "200 OK", "application/json", &json);
    }
    if method == "GET" && let Some(rest) = clean_path.strip_prefix("/api/runs/") {
        let dir = resolve_studio_runs_dir();
        if let Some(id) = rest.strip_suffix("/card") {
            return match load_run(&dir, id) {
                Ok(rec) => {
                    let (ci, _) = hydrate_card_input(&rec);
                    send_response(&mut stream, "200 OK", "text/plain; charset=utf-8", &render_model_card(&ci))
                }
                Err(e) => send_response(&mut stream, "404 Not Found", "text/plain", &e.to_string()),
            };
        }
        if let Some(id) = rest.strip_suffix("/report") {
            return match load_run(&dir, id) {
                Ok(rec) => {
                    let (ci, ev) = hydrate_card_input(&rec);
                    send_response(&mut stream, "200 OK", "text/html; charset=utf-8", &render_html_report(&ci, ev.as_ref()))
                }
                Err(e) => send_response(&mut stream, "404 Not Found", "text/plain", &e.to_string()),
            };
        }
    }
    if method == "GET" && clean_path == "/api/jobs" {
        let guard = state.lock().unwrap();
        let list: Vec<serde_json::Value> = guard
            .jobs
            .values()
            .rev()
            .map(|j| {
                serde_json::json!({
                    "id": j.id,
                    "kind": j.kind,
                    "status": j.status,
                    "elapsed_secs": j.finished_secs.unwrap_or_else(|| j.started_at.elapsed().as_secs_f64()),
                })
            })
            .collect();
        return send_response(&mut stream, "200 OK", "application/json", &serde_json::to_string(&list).unwrap_or_default());
    }
    if method == "POST" && clean_path == "/api/jobs" {
        return handle_spawn_job(&mut stream, &state, &body);
    }
    if method == "GET" && let Some(id) = clean_path.strip_prefix("/api/jobs/") {
        let guard = state.lock().unwrap();
        if let Some(j) = guard.jobs.get(id) {
            let logs = j.logs.lock().unwrap().clone();
            let payload = serde_json::json!({
                "id": j.id,
                "kind": j.kind,
                "status": j.status,
                "elapsed_secs": j.finished_secs.unwrap_or_else(|| j.started_at.elapsed().as_secs_f64()),
                "logs": logs,
            });
            return send_response(&mut stream, "200 OK", "application/json", &payload.to_string());
        }
        return send_response(&mut stream, "404 Not Found", "application/json", r#"{"error":"job not found"}"#);
    }
    if method == "POST"
        && let Some(id) = clean_path.strip_prefix("/api/jobs/").and_then(|s| s.strip_suffix("/cancel"))
    {
        let mut guard = state.lock().unwrap();
        if let Some(j) = guard.jobs.get_mut(id) {
            if let Some(ch) = &j.child
                && let Ok(mut proc_guard) = ch.lock()
            {
                let _ = proc_guard.kill();
            }
            j.status = "canceled".to_string();
            j.finished_secs = Some(j.started_at.elapsed().as_secs_f64());
            return send_response(&mut stream, "200 OK", "application/json", r#"{"canceled":true}"#);
        }
        return send_response(&mut stream, "404 Not Found", "application/json", r#"{"error":"job not found"}"#);
    }
    if method == "POST" && clean_path == "/api/chat" {
        return handle_chat_request(&mut stream, &body);
    }
    send_response(&mut stream, "404 Not Found", "application/json", r#"{"error":"not found"}"#);
}

fn resolve_studio_runs_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("ANVIL_QUANT_RUNS_DIR") {
        let p = PathBuf::from(d);
        if !p.as_os_str().is_empty() {
            return p;
        }
    }
    load_operator_config()
        .ok()
        .and_then(|c| c.default_runs_dir)
        .unwrap_or_else(default_runs_dir)
}

fn handle_spawn_job(stream: &mut TcpStream, state: &Arc<Mutex<StudioState>>, body: &str) {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(body) else {
        return send_response(stream, "400 Bad Request", "application/json", r#"{"error":"invalid JSON"}"#);
    };
    let kind = val.get("kind").and_then(|v| v.as_str()).unwrap_or("");
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => return send_response(stream, "500 Internal Server Error", "application/json", &serde_json::json!({"error": e.to_string()}).to_string()),
    };
    let mut args: Vec<String> = Vec::new();
    match kind {
        "auto" => {
            let Some(input) = val.get("input").and_then(|v| v.as_str()) else {
                return send_response(stream, "400 Bad Request", "application/json", r#"{"error":"missing input"}"#);
            };
            let output = val.get("output").and_then(|v| v.as_str()).unwrap_or("./out/studio-run");
            let bpw = val.get("target_bpw").and_then(|v| v.as_f64()).unwrap_or(4.0);
            let method = val.get("method").and_then(|v| v.as_str()).unwrap_or("hadamard");
            if !matches!(method, "hadamard" | "hadamard-asym" | "gptq" | "clip" | "rtn") {
                return send_response(stream, "400 Bad Request", "application/json", r#"{"error":"invalid method"}"#);
            }
            args.extend([
                "auto".into(),
                "--input".into(), input.into(),
                "--output".into(), output.into(),
                "--target-bpw".into(), format!("{bpw:.2}"),
                "--method".into(), method.into(),
                "--gpu-index".into(), "auto".into(),
            ]);
            if let Some(rid) = val.get("run_id").and_then(|v| v.as_str()) {
                args.extend(["--run-id".into(), rid.into()]);
            }
        }
        "runs-resume" => {
            let Some(rid) = val.get("run_id").and_then(|v| v.as_str()) else {
                return send_response(stream, "400 Bad Request", "application/json", r#"{"error":"missing run_id"}"#);
            };
            args.extend([
                "runs".into(), "resume".into(), rid.into(),
                "--execute".into(), "--gpu-index".into(), "auto".into(),
            ]);
        }
        _ => {
            return send_response(stream, "400 Bad Request", "application/json", r#"{"error":"unsupported job kind (allowlisted: auto, runs-resume)"}"#);
        }
    }

    let mut cmd = Command::new(exe);
    cmd.args(&args).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return send_response(stream, "500 Internal Server Error", "application/json", &serde_json::json!({"error": e.to_string()}).to_string()),
    };

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let logs = Arc::new(Mutex::new(format!("$ anvil-quant {}\n", args.join(" "))));
    let child_arc = Arc::new(Mutex::new(child));

    let job_id = {
        let mut guard = state.lock().unwrap();
        guard.seq += 1;
        let id = format!("job-{}", guard.seq);
        guard.jobs.insert(
            id.clone(),
            JobEntry {
                id: id.clone(),
                kind: kind.to_string(),
                status: "running".to_string(),
                started_at: Instant::now(),
                finished_secs: None,
                logs: Arc::clone(&logs),
                child: Some(Arc::clone(&child_arc)),
            },
        );
        id
    };

    if let Some(out) = stdout {
        let l = Arc::clone(&logs);
        thread::spawn(move || pump_log(out, l));
    }
    if let Some(err) = stderr {
        let l = Arc::clone(&logs);
        thread::spawn(move || pump_log(err, l));
    }
    let st_wait = Arc::clone(state);
    let jid_wait = job_id.clone();
    thread::spawn(move || {
        let status = child_arc.lock().ok().and_then(|mut c| c.wait().ok());
        let mut guard = st_wait.lock().unwrap();
        if let Some(entry) = guard.jobs.get_mut(&jid_wait) {
            if entry.status == "running" {
                entry.status = if status.is_some_and(|s| s.success()) {
                    "done".to_string()
                } else {
                    "failed".to_string()
                };
            }
            entry.finished_secs = Some(entry.started_at.elapsed().as_secs_f64());
            entry.child = None;
        }
    });

    send_response(
        stream,
        "200 OK",
        "application/json",
        &serde_json::json!({"id": job_id, "status": "running"}).to_string(),
    );
}

fn pump_log(mut pipe: impl Read, logs: Arc<Mutex<String>>) {
    let mut buf = [0u8; 2048];
    loop {
        match pipe.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let text = String::from_utf8_lossy(&buf[..n]);
                if let Ok(mut guard) = logs.lock() {
                    guard.push_str(&text);
                    if guard.len() > MAX_LOG_BYTES {
                        let drop_len = guard.len() - MAX_LOG_BYTES;
                        guard.drain(..drop_len);
                    }
                }
            }
        }
    }
}

fn handle_chat_request(stream: &mut TcpStream, body: &str) {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(body) else {
        return send_response(stream, "400 Bad Request", "application/json", r#"{"error":"invalid JSON"}"#);
    };
    let Some(model) = val.get("model").and_then(|v| v.as_str()) else {
        return send_response(stream, "400 Bad Request", "application/json", r#"{"error":"missing model"}"#);
    };
    let prompt = val.get("prompt").and_then(|v| v.as_str()).unwrap_or("Hello");
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => return send_response(stream, "500 Internal Server Error", "application/json", &serde_json::json!({"error": e.to_string()}).to_string()),
    };
    let mut cmd = Command::new(exe);
    cmd.args([
        "chat", "--model", model, "--prompt", prompt, "--max-new-tokens", "64",
        "--gpu-index", "auto", "--json",
    ]);
    if let Some(t) = val.get("compare_teacher").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
        cmd.args(["--compare-teacher", t]);
    }
    match cmd.output() {
        Ok(out) if out.status.success() => {
            send_response(stream, "200 OK", "application/json", &String::from_utf8_lossy(&out.stdout));
        }
        Ok(out) => {
            let err = String::from_utf8_lossy(&out.stderr).to_string();
            send_response(stream, "500 Internal Server Error", "application/json", &serde_json::json!({"error": err}).to_string());
        }
        Err(e) => {
            send_response(stream, "500 Internal Server Error", "application/json", &serde_json::json!({"error": e.to_string()}).to_string());
        }
    }
}
