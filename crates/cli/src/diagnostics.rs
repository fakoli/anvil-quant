//! Actionable plain-English failure diagnostics for Python adapter errors.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FailureDiagnosis {
    pub category: &'static str,
    pub explanation: String,
    pub recovery: String,
}

pub fn classify_adapter_error(stderr: &str) -> Option<FailureDiagnosis> {
    let low = stderr.to_ascii_lowercase();
    if low.contains("out of memory") || low.contains("cudaerrormemoryallocation") {
        return Some(FailureDiagnosis {
            category: "VRAM Exhausted (OOM)",
            explanation: "The selected GPU ran out of free memory while loading or evaluating weights.".to_string(),
            recovery: "Pass --gpu-index auto to target a free GPU, lower --max-seq-len, or run on CPU with --device cpu.".to_string(),
        });
    }
    if low.contains("libcuda") || low.contains("cuda driver version is insufficient") || low.contains("no cuda-capable device") {
        return Some(FailureDiagnosis {
            category: "CUDA Driver Unavailable",
            explanation: "PyTorch could not initialize the NVIDIA CUDA driver on this host.".to_string(),
            recovery: "Run `anvil-quant gpu doctor` to check driver visibility, or pass --device cpu.".to_string(),
        });
    }
    if low.contains("modulenotfounderror") || low.contains("failed to fetch") || low.contains("dns error") || low.contains("no solution found when resolving") {
        return Some(FailureDiagnosis {
            category: "Offline Dependency / Python Module Missing",
            explanation: "A required Python package is missing or `uv` attempted to reach PyPI without network access.".to_string(),
            recovery: "Run `anvil-quant setup --python /path/to/offline-venv/bin/python3` to persist a local offline interpreter.".to_string(),
        });
    }
    if low.contains("safetensorserror") || low.contains("deserialization error") || low.contains("header too large") {
        return Some(FailureDiagnosis {
            category: "Corrupt or Incomplete Safetensors Shard",
            explanation: "A model shard header could not be parsed cleanly (partial copy or truncated download).".to_string(),
            recovery: "Run `anvil-quant inspect <model-dir>` and re-verify checksums with `anvil-quant cache verify <name>` or `sha256sum -c SHA256SUMS`.".to_string(),
        });
    }
    if low.contains("tokenizer") && (low.contains("not found") || low.contains("can't load") || low.contains("unable to load")) {
        return Some(FailureDiagnosis {
            category: "Tokenizer Missing",
            explanation: "The checkpoint directory is missing tokenizer.json / tokenizer_config.json files.".to_string(),
            recovery: "Copy the tokenizer files from the unquantized base model directory before running eval or chat.".to_string(),
        });
    }
    if low.contains("connection refused") || low.contains("failed to establish a new connection") {
        return Some(FailureDiagnosis {
            category: "Endpoint Unreachable",
            explanation: "Could not connect to the target local HTTP serving endpoint.".to_string(),
            recovery: "Confirm the server is listening on 127.0.0.1 and check its /health route before retrying `anvil-quant bench`.".to_string(),
        });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_oom_and_missing_module_and_safetensors() {
        assert_eq!(
            classify_adapter_error("torch.OutOfMemoryError: CUDA out of memory.").unwrap().category,
            "VRAM Exhausted (OOM)"
        );
        assert_eq!(
            classify_adapter_error("ModuleNotFoundError: No module named 'torch'").unwrap().category,
            "Offline Dependency / Python Module Missing"
        );
        assert_eq!(
            classify_adapter_error("SafetensorError: header too large").unwrap().category,
            "Corrupt or Incomplete Safetensors Shard"
        );
        assert_eq!(
            classify_adapter_error("ConnectionRefusedError: [Errno 111] Connection refused").unwrap().category,
            "Endpoint Unreachable"
        );
        assert!(classify_adapter_error("completely unrelated message").is_none());
    }
}
