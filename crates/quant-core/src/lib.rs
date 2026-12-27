//! Core library for `anvil-quant`.
//!
//! Provides deterministic VRAM/KV bit-budgeting, recipe schema validation
//! (including Blackwell SM120 vs. SM100 ISA guards), zero-copy `.safetensors`
//! header inspection, traversal-safe SHA-256 deduplicated hardlink/copy staging,
//! a pluggable [`QuantBackend`] streaming `.safetensors` quantizer with
//! outlier/kurtosis profiling, convex DP mixed-precision bit allocation, plain-English
//! tradeoff scorecards, and an offline glossary.

pub mod allocate;
pub mod basalt_inspect;
pub mod bitbudget;
pub mod calib;
pub mod card;
pub mod cas;
pub mod catalog;
pub mod csf;
pub mod glossary;
pub mod packets;
pub mod plan;
pub mod preflight;
pub mod quantize;
pub mod recipe;
pub mod report;
pub mod runs;
pub mod safetensors_inspect;
pub mod scorecard;
pub mod signing;
pub mod staging;
pub mod stats;

pub use allocate::{
    AllocateError, BITMAP_SCHEMA_V1, BitAllocationPlan, BitOption, LayerSensitivity,
    PromotedLayerSummary, SENSITIVITY_SCHEMA_V1, SensitivityProfile, bpw_bounds,
    load_bit_allocation, load_sensitivity, save_bit_allocation, solve_bit_allocation,
};
pub use basalt_inspect::{
    BasaltCapabilities, BasaltFileSummary, BasaltInspectError, BasaltSectionInfo,
    inspect_basalt_file, inspect_basalt_path,
};
pub use bitbudget::{BudgetError, BudgetEstimate, BudgetRequest, estimate_budget, target_bpw_for_vram};
pub use card::{ModelCardInput, render_model_card};
pub use cas::{
    CAS_SCHEMA_V1, CasBlobEntry, CasError, CasGetReceipt, CasPruneReceipt, CasPutReceipt,
    CasRefManifest, CasStore, CasVerifyReceipt, validate_ref_name,
};
pub use calib::{
    ALLOCATION_QC_SCHEMA_V1, CALIB_AUDIT_SCHEMA_V1, CalibAuditReport, CalibError, CalibRow,
    MoeAllocationQc, adaptive_hessian_damping, audit_calibration_rows, audit_moe_routing,
    effective_sample_size, extract_ngrams, gini_coefficient, is_disallowed_license,
    recommended_w2_importance_mult, reject_disproved_flag, repetition_ratio_4gram,
    zero_dead_w2_paired_w1,
};
pub use csf::{CsfEncodedScales, CsfError, decode_csf_scales, encode_csf_scales};
pub use catalog::{
    ArchivedModel, CatalogError, ModelSourceResolution, OperatorConfig, default_config_path,
    discover_archived_models, load_operator_config, load_operator_config_from,
    resolve_model_source, save_operator_config, split_repo_spec,
};
pub use glossary::{
    GlossaryEntry, QualityGrade, QualityVerdict, all_terms, interpret_kld_grade, lookup_term,
    search_terms,
};
pub use plan::{
    AttentionFamily, DEFAULT_MIN_CONTEXT_FLOOR, DEFAULT_TARGET_CONTEXT, KvCapacityOption, KvDtype,
    ModelPlanReport, PlainEnglishRow, PlanError, PlanRequest, SM120_TMA_RESERVE_GIB,
    format_plan_text, legal_tp_sizes_for_block, plan_from_config, plan_model_dir,
};
pub use preflight::{
    KernelFlagsReport, PcieSample, PcieStabilityReport, PreflightReport, analyze_pcie_samples,
    check_cuda_version_notes, parse_kernel_cmdline, run_preflight,
};
pub use quantize::{
    CpuRayonBackend, DEFAULT_KEEP_PATTERNS, OutputFormat, QUANT_REPORT_SCHEMA_V1, QuantAlgorithm,
    QuantBackend, QuantizeConfig, QuantizeError, QuantizeReport, QuantizedTensorOutput,
    TensorQuantStats, compute_group_scales, finalize_quant_output, fwht_in_place, hadamard_signs,
    pack_codes_lsb, qmax_for_bits, quantize_model_dir, quantize_model_dir_with_backend,
    quantize_model_dir_with_progress, unpack_groupwise_asym, unpack_groupwise_with_algorithm,
    unpack_symmetric_groupwise, validate_quant_params,
};
pub use recipe::{
    IsaPreference, QuantMethod, QuantRecipe, RecipeError, RecipeValidationReport, TargetArch,
    load_and_validate_recipe, load_recipe, validate_recipe,
};
pub use report::render_html_report;
pub use runs::{
    CleanReceipt, PlanSignatureInput, RUN_SCHEMA_V1, RunError, RunRecord, RunStageRecord,
    RunStatus, clean_run_scratch, compute_plan_signature, default_runs_dir, list_runs, load_run,
    save_run, validate_resume_signature, validate_run_id,
};
pub use safetensors_inspect::{InspectError, SafetensorsSummary, inspect_path};
pub use scorecard::{
    ScorecardInput, TradeoffScorecard, build_tradeoff_scorecard, format_scorecard_text,
};
pub use packets::{CloudPacketManifest, PACKET_SCHEMA_V1, PacketError, create_cloud_packet};
pub use signing::{
    PUBLISHER_SCHEMA_V1, PublisherProfile, SIGNATURE_SCHEMA_V1, SignatureEnvelope, SigningError,
    generate_ed25519_keypair, sign_directory_manifest, verify_directory_signature,
};
pub use stats::{
    BootstrapCi, CanaryGateResult, PairedMcNemarVerdict, cluster_bootstrap_ci,
    evaluate_canary_gate, exact_mcnemar,
};
pub use staging::{
    Sha256Entry, StageAction, StagePlan, StageReceipt, StagingError, execute_stage_plan,
    generate_sha256sums, index_sha256_roots, parse_sha256sums, plan_dedup_stage,
    plan_dedup_stage_with_options,
};
