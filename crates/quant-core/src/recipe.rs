//! Recipe schema parsing and hardware/ISA validation.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::bitbudget::{BudgetError, BudgetEstimate, BudgetRequest, estimate_budget};

pub const RECIPE_SCHEMA_V1: &str = "anvil-quant-recipe/v1";

#[derive(Debug, Error)]
pub enum RecipeError {
    #[error("failed to read recipe file {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse TOML recipe: {0}")]
    Toml(#[from] toml::de::Error),
    #[error("unsupported recipe schema '{found}', expected '{RECIPE_SCHEMA_V1}'")]
    UnsupportedSchema { found: String },
    #[error("recipe name must not be empty")]
    EmptyName,
    #[error("recipe architecture must not be empty")]
    EmptyArchitecture,
    #[error("max_concurrency must be >= 1, got {0}")]
    InvalidConcurrency(u32),
    #[error(
        "target_arch 'sm120_workstation' does not support datacenter-only 'tcgen05' tensor instructions; use 'mma_sync' or 'auto'"
    )]
    InvalidSm120Tcgen05,
    #[error("invalid budget parameters: {0}")]
    Budget(#[from] BudgetError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantMethod {
    Bvt,
    TrellisMx,
    Mxfp4,
    Nvfp4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetArch {
    Sm120Workstation,
    Sm100Datacenter,
    Sm90Hopper,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IsaPreference {
    Auto,
    MmaSync,
    Tcgen05,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantRecipe {
    pub schema: String,
    pub name: String,
    pub architecture: String,
    pub quant_method: QuantMethod,
    pub target_arch: TargetArch,
    pub isa_preference: IsaPreference,
    pub params_b: f64,
    pub target_bpw: f64,
    pub mtp_gib: f64,
    pub vision_gib: f64,
    pub tp: u32,
    pub dcp: u32,
    pub max_concurrency: u32,
    pub vram_gib_per_gpu: f64,
    pub kv_bytes_per_token: u64,
    pub runtime_overhead_gib: f64,
    #[serde(default)]
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecipeValidationReport {
    pub name: String,
    pub schema: String,
    pub target_arch: TargetArch,
    pub resolved_isa: IsaPreference,
    pub valid: bool,
    pub budget: BudgetEstimate,
    pub warnings: Vec<String>,
}

/// Load a TOML recipe file from disk.
pub fn load_recipe(path: &Path) -> Result<QuantRecipe, RecipeError> {
    let raw = fs::read_to_string(path).map_err(|source| RecipeError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let recipe: QuantRecipe = toml::from_str(&raw)?;
    Ok(recipe)
}

/// Validate a parsed recipe against schema, ISA, and VRAM/KV constraints.
pub fn validate_recipe(recipe: &QuantRecipe) -> Result<RecipeValidationReport, RecipeError> {
    if recipe.schema != RECIPE_SCHEMA_V1 {
        return Err(RecipeError::UnsupportedSchema {
            found: recipe.schema.clone(),
        });
    }
    if recipe.name.trim().is_empty() {
        return Err(RecipeError::EmptyName);
    }
    if recipe.architecture.trim().is_empty() {
        return Err(RecipeError::EmptyArchitecture);
    }
    if recipe.max_concurrency == 0 {
        return Err(RecipeError::InvalidConcurrency(recipe.max_concurrency));
    }
    if recipe.target_arch == TargetArch::Sm120Workstation
        && recipe.isa_preference == IsaPreference::Tcgen05
    {
        return Err(RecipeError::InvalidSm120Tcgen05);
    }

    let resolved_isa = match (recipe.target_arch, recipe.isa_preference) {
        (TargetArch::Sm120Workstation, IsaPreference::Auto) => IsaPreference::MmaSync,
        (TargetArch::Sm100Datacenter, IsaPreference::Auto) => IsaPreference::Tcgen05,
        (_, pref) => pref,
    };

    let budget = estimate_budget(&BudgetRequest {
        params_b: recipe.params_b,
        bpw: recipe.target_bpw,
        mtp_gib: recipe.mtp_gib,
        vision_gib: recipe.vision_gib,
        tp: recipe.tp,
        dcp: recipe.dcp,
        vram_gib_per_gpu: recipe.vram_gib_per_gpu,
        kv_bytes_per_token: recipe.kv_bytes_per_token,
        runtime_overhead_gib: recipe.runtime_overhead_gib,
    })?;

    let mut warnings = budget.notes.clone();
    if recipe.target_arch == TargetArch::Sm90Hopper && recipe.isa_preference == IsaPreference::Tcgen05 {
        warnings.push(
            "tcgen05 is Blackwell datacenter (SM100); verify Hopper fallback kernels before launch"
                .to_string(),
        );
    }

    Ok(RecipeValidationReport {
        name: recipe.name.clone(),
        schema: recipe.schema.clone(),
        target_arch: recipe.target_arch,
        resolved_isa,
        valid: budget.feasible,
        budget,
        warnings,
    })
}

/// Convenience helper combining `load_recipe` and `validate_recipe`.
pub fn load_and_validate_recipe(path: &Path) -> Result<RecipeValidationReport, RecipeError> {
    let recipe = load_recipe(path)?;
    validate_recipe(&recipe)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_recipe() -> QuantRecipe {
        QuantRecipe {
            schema: RECIPE_SCHEMA_V1.to_string(),
            name: "sample-540b-bvt".to_string(),
            architecture: "moe-mla".to_string(),
            quant_method: QuantMethod::Bvt,
            target_arch: TargetArch::Sm120Workstation,
            isa_preference: IsaPreference::Auto,
            params_b: 543.6,
            target_bpw: 2.42,
            mtp_gib: 3.0,
            vision_gib: 1.5,
            tp: 2,
            dcp: 2,
            max_concurrency: 32,
            vram_gib_per_gpu: 95.6,
            kv_bytes_per_token: 1700,
            runtime_overhead_gib: 4.0,
            notes: vec![],
        }
    }

    #[test]
    fn resolves_auto_isa_to_mma_sync_on_sm120() {
        let report = validate_recipe(&valid_recipe()).expect("should validate");
        assert!(report.valid);
        assert_eq!(report.resolved_isa, IsaPreference::MmaSync);
    }

    #[test]
    fn rejects_sm120_with_tcgen05() {
        let mut r = valid_recipe();
        r.isa_preference = IsaPreference::Tcgen05;
        assert!(matches!(
            validate_recipe(&r),
            Err(RecipeError::InvalidSm120Tcgen05)
        ));
    }

    #[test]
    fn rejects_unknown_schema() {
        let mut r = valid_recipe();
        r.schema = "anvil-quant-recipe/v99".to_string();
        assert!(matches!(
            validate_recipe(&r),
            Err(RecipeError::UnsupportedSchema { .. })
        ));
    }
}
