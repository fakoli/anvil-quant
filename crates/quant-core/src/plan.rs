//! Header-only per-architecture memory & KV-cache planner (`config.json` + shard headers, 0 VRAM).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::safetensors_inspect::inspect_path;

/// Conservative Blackwell SM120 TMA descriptor / graph reserve observed on 96 GiB cards.
pub const SM120_TMA_RESERVE_GIB: f64 = 3.60;
pub const DEFAULT_MIN_CONTEXT_FLOOR: u64 = 131_072; // 128K
pub const DEFAULT_TARGET_CONTEXT: u64 = 524_288; // 512K

#[derive(Debug, Error)]
pub enum PlanError {
    #[error("config.json not found at {0}")]
    MissingConfig(String),
    #[error("io error reading {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid JSON in {path}: {source}")]
    Json {
        path: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("invalid parameter: {0}")]
    InvalidParam(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttentionFamily {
    Gqa,
    Mla,
    Hybrid,
    SlidingWindow,
}

impl AttentionFamily {
    pub fn label(self) -> &'static str {
        match self {
            Self::Gqa => "GQA (standard grouped-query attention)",
            Self::Mla => "MLA (compressed latent KV attention)",
            Self::Hybrid => "Hybrid (full-attention + recurrent/SSM layers)",
            Self::SlidingWindow => "Sliding-window attention",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvDtype {
    Fp16,
    Fp8,
    Int8,
    Nvfp4,
}

impl KvDtype {
    pub fn bytes_per_element(self) -> f64 {
        match self {
            Self::Fp16 => 2.0,
            Self::Fp8 => 1.0,
            Self::Int8 => 1.05, // ~int8 payload + small scale overhead
            Self::Nvfp4 => 0.5625, // E2M1 + block-16 E4M3 scale
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Fp8 => "fp8",
            Self::Int8 => "int8",
            Self::Nvfp4 => "nvfp4",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvCapacityOption {
    pub kv_dtype: String,
    pub bytes_per_token_total: f64,
    pub bytes_per_token_per_gpu: f64,
    pub max_context_tokens: u64,
    pub meets_128k_floor: bool,
    pub meets_500k_target: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlainEnglishRow {
    pub technical_setting: String,
    pub what_it_means: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelPlanReport {
    pub schema: String,
    pub model_name: String,
    pub architecture: String,
    pub attention_family: AttentionFamily,
    pub num_hidden_layers: u64,
    pub full_kv_layers: u64,
    pub hidden_size: u64,
    pub intermediate_size: Option<u64>,
    pub num_experts: u64,
    pub tp: u32,
    pub dcp: u32,
    pub vram_gib_per_gpu: f64,
    pub target_bpw: f64,
    pub gpu_weights_gib_total: f64,
    pub gpu_weights_gib_per_gpu: f64,
    pub host_ram_tables_gib: f64,
    pub vision_gib_per_gpu: f64,
    pub drafter_gib_per_gpu: f64,
    pub tma_reserve_gib_per_gpu: f64,
    pub runtime_overhead_gib_per_gpu: f64,
    pub kv_headroom_gib_per_gpu: f64,
    pub hadamard_block: u64,
    pub hadamard_tp_divisible: bool,
    pub legal_tp_sizes: Vec<u32>,
    pub kv_options: Vec<KvCapacityOption>,
    pub warnings: Vec<String>,
    pub plain_english_rows: Vec<PlainEnglishRow>,
    pub detected_dtypes: BTreeMap<String, usize>,
}

#[derive(Debug, Clone)]
pub struct PlanRequest {
    pub vram_gib_per_gpu: f64,
    pub tp: u32,
    pub dcp: u32,
    pub target_bpw: f64,
    pub hadamard_block: u64,
    pub is_sm120: bool,
    pub runtime_overhead_gib: f64,
    pub host_ram_tables_gib: f64,
    pub vision_gib: f64,
    pub drafter_gib: f64,
}

impl Default for PlanRequest {
    fn default() -> Self {
        Self {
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
        }
    }
}

fn find_u64(cfg: &Value, keys: &[&str]) -> Option<u64> {
    for k in keys {
        if let Some(v) = cfg.get(*k).and_then(Value::as_u64) {
            return Some(v);
        }
    }
    if let Some(tc) = cfg.get("text_config") {
        for k in keys {
            if let Some(v) = tc.get(*k).and_then(Value::as_u64) {
                return Some(v);
            }
        }
    }
    None
}

fn find_str(cfg: &Value, keys: &[&str]) -> Option<String> {
    for k in keys {
        if let Some(v) = cfg.get(*k).and_then(Value::as_str) {
            return Some(v.to_string());
        }
    }
    if let Some(tc) = cfg.get("text_config") {
        for k in keys {
            if let Some(v) = tc.get(*k).and_then(Value::as_str) {
                return Some(v.to_string());
            }
        }
    }
    None
}

pub fn legal_tp_sizes_for_block(width: u64, block: u64) -> Vec<u32> {
    let mut out = Vec::new();
    for tp in [1u32, 2, 3, 4, 6, 8, 12, 16] {
        let t = tp as u64;
        if width > 0 && width.is_multiple_of(t) && (width / t).is_multiple_of(block) {
            out.push(tp);
        }
    }
    out
}

pub fn plan_from_config(
    model_name: &str,
    cfg: &Value,
    header_params: Option<u64>,
    detected_dtypes: BTreeMap<String, usize>,
    req: &PlanRequest,
) -> Result<ModelPlanReport, PlanError> {
    if req.tp == 0 || req.dcp == 0 || req.dcp > req.tp {
        return Err(PlanError::InvalidParam(
            "tp must be >= 1 and 1 <= dcp <= tp".to_string(),
        ));
    }
    if !(req.target_bpw > 0.0 && req.target_bpw <= 16.0) {
        return Err(PlanError::InvalidParam(
            "target_bpw must be in (0, 16]".to_string(),
        ));
    }
    if req.vram_gib_per_gpu <= 0.0 {
        return Err(PlanError::InvalidParam(
            "vram_gib_per_gpu must be > 0".to_string(),
        ));
    }

    let architecture = cfg
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| find_str(cfg, &["model_type"]))
        .unwrap_or_else(|| "unknown".to_string());

    let num_hidden_layers = find_u64(cfg, &["num_hidden_layers", "n_layer"]).unwrap_or(1);
    let hidden_size = find_u64(cfg, &["hidden_size", "n_embd"]).unwrap_or(1024);
    let intermediate_size = find_u64(cfg, &["moe_intermediate_size", "intermediate_size", "n_inner"]);
    let num_experts = find_u64(cfg, &["n_routed_experts", "num_local_experts", "num_experts"]).unwrap_or(0);
    let num_heads = find_u64(cfg, &["num_attention_heads", "n_head"]).unwrap_or(16);
    let num_kv_heads = find_u64(cfg, &["num_key_value_heads", "n_kv_head"]).unwrap_or(num_heads);
    let head_dim = find_u64(cfg, &["head_dim"]).unwrap_or_else(|| (hidden_size / num_heads.max(1)).max(1));

    let kv_lora_rank = find_u64(cfg, &["kv_lora_rank"]);
    let qk_rope_head_dim = find_u64(cfg, &["qk_rope_head_dim"]).unwrap_or(64);
    let sliding_window = find_u64(cfg, &["sliding_window"]);
    let full_attn_interval = find_u64(cfg, &["full_attention_interval"]);
    let has_hybrid_hint = architecture.to_ascii_lowercase().contains("mamba")
        || architecture.to_ascii_lowercase().contains("deltanet")
        || architecture.to_ascii_lowercase().contains("hybrid")
        || full_attn_interval.is_some()
        || cfg.get("layer_types").is_some();

    let (attention_family, full_kv_layers, elements_per_token_per_layer) = if let Some(rank) = kv_lora_rank {
        (
            AttentionFamily::Mla,
            num_hidden_layers,
            (rank + qk_rope_head_dim) as f64,
        )
    } else if has_hybrid_hint {
        let full_layers = if let Some(arr) = cfg.get("layer_types").and_then(Value::as_array) {
            arr.iter()
                .filter(|v| v.as_str().map(|s| s.contains("full")).unwrap_or(false))
                .count() as u64
        } else if let Some(interval) = full_attn_interval {
            (num_hidden_layers / interval.max(1)).max(1)
        } else {
            (num_hidden_layers / 4).max(1)
        };
        (
            AttentionFamily::Hybrid,
            full_layers.max(1),
            (2 * num_kv_heads * head_dim) as f64,
        )
    } else if sliding_window.is_some() && num_hidden_layers > 1 {
        (
            AttentionFamily::SlidingWindow,
            num_hidden_layers,
            (2 * num_kv_heads * head_dim) as f64,
        )
    } else {
        (
            AttentionFamily::Gqa,
            num_hidden_layers,
            (2 * num_kv_heads * head_dim) as f64,
        )
    };

    // Estimate total params from safetensors header if available, else rough config approximation.
    let total_params = header_params.unwrap_or_else(|| {
        let vocab = find_u64(cfg, &["vocab_size"]).unwrap_or(128_000);
        let inter = intermediate_size.unwrap_or(hidden_size * 4);
        let experts = num_experts.max(1);
        let attn = num_hidden_layers * 4 * hidden_size * hidden_size;
        let ffn = num_hidden_layers * experts * 3 * hidden_size * inter;
        let emb = 2 * vocab * hidden_size;
        attn + ffn + emb
    });

    let gpu_weights_gib_total = (total_params as f64 * req.target_bpw) / 8.0 / (1024.0_f64.powi(3));
    let gpu_weights_gib_per_gpu = gpu_weights_gib_total / req.tp as f64;
    let tma_reserve_gib = if req.is_sm120 { SM120_TMA_RESERVE_GIB } else { 0.0 };
    let reserved = gpu_weights_gib_per_gpu
        + req.vision_gib
        + req.drafter_gib
        + tma_reserve_gib
        + req.runtime_overhead_gib;
    let kv_headroom_gib_per_gpu = (req.vram_gib_per_gpu - reserved).max(0.0);

    let mut kv_options = Vec::new();
    for dtype in [KvDtype::Fp16, KvDtype::Fp8, KvDtype::Int8, KvDtype::Nvfp4] {
        let bpt_total = full_kv_layers as f64 * elements_per_token_per_layer * dtype.bytes_per_element();
        let bpt_per_gpu = bpt_total / req.dcp as f64;
        let max_ctx = if kv_headroom_gib_per_gpu > 0.0 && bpt_per_gpu > 0.0 {
            ((kv_headroom_gib_per_gpu * 1024.0_f64.powi(3)) / bpt_per_gpu).floor() as u64
        } else {
            0
        };
        kv_options.push(KvCapacityOption {
            kv_dtype: dtype.as_str().to_string(),
            bytes_per_token_total: bpt_total,
            bytes_per_token_per_gpu: bpt_per_gpu,
            max_context_tokens: max_ctx,
            meets_128k_floor: max_ctx >= DEFAULT_MIN_CONTEXT_FLOOR,
            meets_500k_target: max_ctx >= DEFAULT_TARGET_CONTEXT,
        });
    }

    let check_width = intermediate_size.unwrap_or(hidden_size);
    let legal_tp_sizes = legal_tp_sizes_for_block(check_width, req.hadamard_block.max(1));
    let hadamard_tp_divisible = legal_tp_sizes.contains(&req.tp);

    let mut warnings = Vec::new();
    if kv_headroom_gib_per_gpu <= 0.0 {
        warnings.push(
            "Model weights + SM120 TMA reserve exceed VRAM per GPU; lower target_bpw or increase TP.".to_string(),
        );
    }
    if let Some(fp16) = kv_options.first()
        && !fp16.meets_128k_floor {
            warnings.push(format!(
                "FP16 KV cache falls below the 128K single-user floor ({} tokens); try int8/fp8 KV or DCP=2.",
                fp16.max_context_tokens
            ));
        }
    if !hadamard_tp_divisible {
        warnings.push(format!(
            "Width {} is not cleanly divisible for TP={} with {}-wide Hadamard blocks; legal TP sizes: {:?}.",
            check_width, req.tp, req.hadamard_block, legal_tp_sizes
        ));
    }
    if matches!(attention_family, AttentionFamily::Hybrid) {
        warnings.push(
            "Hybrid SSM/DeltaNet model detected: use single-document right-padded calibration rows (never cross-doc pack).".to_string(),
        );
    }

    let best_int8 = kv_options
        .iter()
        .find(|o| o.kv_dtype == "int8")
        .map(|o| o.max_context_tokens)
        .unwrap_or(0);
    let plain_english_rows = vec![
        PlainEnglishRow {
            technical_setting: format!(
                "{} · {} layers ({} full KV)",
                attention_family.label(),
                num_hidden_layers,
                full_kv_layers
            ),
            what_it_means: "Determines how fast memory grows as conversations get longer.".to_string(),
        },
        PlainEnglishRow {
            technical_setting: format!(
                "Weights {:.2} GiB/GPU @ {:.2} bpw (TP={}, DCP={})",
                gpu_weights_gib_per_gpu, req.target_bpw, req.tp, req.dcp
            ),
            what_it_means: format!(
                "Leaves {:.2} GiB/GPU free for conversation memory after reserving {:.2} GiB TMA + {:.2} GiB runtime.",
                kv_headroom_gib_per_gpu, tma_reserve_gib, req.runtime_overhead_gib
            ),
        },
        PlainEnglishRow {
            technical_setting: format!("Estimated int8 KV capacity: {} tokens", best_int8),
            what_it_means: if best_int8 >= DEFAULT_TARGET_CONTEXT {
                "Comfortably clears both the 128K floor and 500K+ long-context target.".to_string()
            } else if best_int8 >= DEFAULT_MIN_CONTEXT_FLOOR {
                "Meets the 128K single-user floor with room for normal coding sessions.".to_string()
            } else {
                "Below 128K context — lower BPW, enable DCP=2, or add a GPU before converting.".to_string()
            },
        },
        PlainEnglishRow {
            technical_setting: format!(
                "Hadamard block {} · legal TP {:?}",
                req.hadamard_block, legal_tp_sizes
            ),
            what_it_means: if hadamard_tp_divisible {
                format!("TP={} splits cleanly with zero wasted padding.", req.tp)
            } else {
                format!(
                    "TP={} will fail block-aligned export; switch to one of {:?}.",
                    req.tp, legal_tp_sizes
                )
            },
        },
    ];

    Ok(ModelPlanReport {
        schema: "anvil-quant-plan/v1".to_string(),
        model_name: model_name.to_string(),
        architecture,
        attention_family,
        num_hidden_layers,
        full_kv_layers,
        hidden_size,
        intermediate_size,
        num_experts,
        tp: req.tp,
        dcp: req.dcp,
        vram_gib_per_gpu: req.vram_gib_per_gpu,
        target_bpw: req.target_bpw,
        gpu_weights_gib_total,
        gpu_weights_gib_per_gpu,
        host_ram_tables_gib: req.host_ram_tables_gib,
        vision_gib_per_gpu: req.vision_gib,
        drafter_gib_per_gpu: req.drafter_gib,
        tma_reserve_gib_per_gpu: tma_reserve_gib,
        runtime_overhead_gib_per_gpu: req.runtime_overhead_gib,
        kv_headroom_gib_per_gpu,
        hadamard_block: req.hadamard_block,
        hadamard_tp_divisible,
        legal_tp_sizes,
        kv_options,
        warnings,
        plain_english_rows,
        detected_dtypes,
    })
}

/// Header-only planner over a local model directory (`config.json` + optional `.safetensors` headers).
pub fn plan_model_dir(model_dir: &Path, req: &PlanRequest) -> Result<ModelPlanReport, PlanError> {
    let cfg_path = model_dir.join("config.json");
    if !cfg_path.is_file() {
        return Err(PlanError::MissingConfig(cfg_path.display().to_string()));
    }
    let raw = fs::read_to_string(&cfg_path).map_err(|source| PlanError::Io {
        path: cfg_path.display().to_string(),
        source,
    })?;
    let cfg: Value = serde_json::from_str(&raw).map_err(|source| PlanError::Json {
        path: cfg_path.display().to_string(),
        source,
    })?;
    let (header_params, dtypes) = match inspect_path(model_dir) {
        Ok(s) => (Some(s.total_params), s.dtypes),
        Err(_) => (None, BTreeMap::new()),
    };
    let name = model_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model");
    plan_from_config(name, &cfg, header_params, dtypes, req)
}

pub fn format_plan_text(report: &ModelPlanReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "Model Plan: {} ({})\n",
        report.model_name, report.architecture
    ));
    out.push_str("\nTechnical Setting | What This Means For You\n");
    out.push_str("--- | ---\n");
    for row in &report.plain_english_rows {
        out.push_str(&format!("{} | {}\n", row.technical_setting, row.what_it_means));
    }
    out.push_str("\nKV Cache Capacity by Dtype:\n");
    for opt in &report.kv_options {
        let floor = if opt.meets_500k_target {
            "500K+ OK"
        } else if opt.meets_128k_floor {
            "128K OK"
        } else {
            "BELOW 128K"
        };
        out.push_str(&format!(
            "  - {:5}  {:>8.1} B/tok/GPU  ->  {:>10} tok  [{}]\n",
            opt.kv_dtype, opt.bytes_per_token_per_gpu, opt.max_context_tokens, floor
        ));
    }
    if !report.warnings.is_empty() {
        out.push_str("\nWarnings:\n");
        for w in &report.warnings {
            out.push_str(&format!("  ! {w}\n"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mla_detects_tp_divisibility_for_2304_width() {
        let cfg = serde_json::json!({
            "architectures": ["DeepseekV3ForCausalLM"],
            "num_hidden_layers": 61,
            "hidden_size": 7168,
            "moe_intermediate_size": 2304,
            "n_routed_experts": 384,
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 64
        });
        let req = PlanRequest {
            vram_gib_per_gpu: 96.0,
            tp: 4,
            dcp: 2,
            target_bpw: 2.6,
            hadamard_block: 128,
            is_sm120: true,
            ..Default::default()
        };
        let rep = plan_from_config("ds41-test", &cfg, Some(540_000_000_000), BTreeMap::new(), &req).unwrap();
        assert_eq!(rep.attention_family, AttentionFamily::Mla);
        assert_eq!(rep.legal_tp_sizes, vec![1, 2, 3, 6]);
        assert!(!rep.hadamard_tp_divisible);
        assert!(rep.warnings.iter().any(|w| w.contains("not cleanly divisible")));
    }

    #[test]
    fn hybrid_counts_only_full_attention_layers_for_kv() {
        let cfg = serde_json::json!({
            "architectures": ["QwenHybridForCausalLM"],
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "full_attention_interval": 4
        });
        let req = PlanRequest {
            vram_gib_per_gpu: 96.0,
            tp: 1,
            dcp: 1,
            target_bpw: 4.0,
            ..Default::default()
        };
        let rep = plan_from_config("hybrid-test", &cfg, Some(35_000_000_000), BTreeMap::new(), &req).unwrap();
        assert_eq!(rep.attention_family, AttentionFamily::Hybrid);
        assert_eq!(rep.full_kv_layers, 8);
        assert!(rep.warnings.iter().any(|w| w.contains("Hybrid SSM/DeltaNet")));
    }
}
