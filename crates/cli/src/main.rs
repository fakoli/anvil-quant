use std::process::ExitCode;

use clap::Parser;

mod args;
mod assets;
mod commands;
mod diagnostics;
mod gpu_guard;
mod runner;
mod studio;
mod wizard;

use args::{Cli, Commands};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Setup {
            yes,
            python,
            gpu_index,
            archive_root,
            runs_dir,
            cas_dir,
            staging_dir,
            export_bundle,
            dry_run,
            json,
        } => commands::setup_ops::handle_setup(
            yes,
            python,
            gpu_index,
            archive_root,
            runs_dir,
            cas_dir,
            staging_dir,
            export_bundle,
            dry_run,
            json,
        ),
        Commands::Cache { action } => commands::setup_ops::handle_cache(action),
        Commands::Config { action } => commands::setup_ops::handle_config(action),
        Commands::Models { action } => commands::setup_ops::handle_models(action),
        Commands::Deps { action } => commands::setup_ops::handle_deps(action),
        Commands::Inspect { path, json } => commands::inspect_plan::handle_inspect(&path, json),
        Commands::InspectSafetensors { path, json } => {
            commands::inspect_plan::handle_inspect_safetensors(&path, json)
        }
        Commands::InspectBasalt { path, json } => {
            commands::inspect_plan::handle_inspect_basalt(&path, json)
        }
        Commands::Explain { term, list, search, json } => {
            commands::inspect_plan::handle_explain(term, list, search, json)
        }
        Commands::Recipe { action } => commands::inspect_plan::handle_recipe(action),
        Commands::Budget {
            params_b,
            bpw,
            tp,
            dcp,
            vram_gib,
            mtp_gib,
            vision_gib,
            kv_bytes_per_tok,
            overhead_gib,
            json,
        } => commands::inspect_plan::handle_budget(
            params_b,
            bpw,
            tp,
            dcp,
            vram_gib,
            mtp_gib,
            vision_gib,
            kv_bytes_per_tok,
            overhead_gib,
            json,
        ),
        Commands::Gpu { action } => commands::inspect_plan::handle_gpu(action),
        Commands::Preflight { seconds, json } => {
            commands::inspect_plan::handle_preflight(seconds, json)
        }
        Commands::Plan {
            model,
            vram_gib,
            tp,
            dcp,
            target_bpw,
            hadamard_block,
            non_sm120,
            host_ram_tables_gib,
            vision_gib,
            drafter_gib,
            json,
        } => commands::inspect_plan::handle_plan(
            model,
            vram_gib,
            tp,
            dcp,
            target_bpw,
            hadamard_block,
            non_sm120,
            host_ram_tables_gib,
            vision_gib,
            drafter_gib,
            json,
        ),
        Commands::Auto {
            input,
            output,
            target_bpw,
            fit_vram,
            context,
            tp,
            dcp,
            overhead_gib,
            kv_bytes_per_tok,
            heal,
            heal_top_k,
            group_size,
            method,
            min_bits,
            max_bits,
            format,
            quant_backend,
            device,
            gpu_index,
            force_gpu,
            corpus,
            python,
            sensitivity,
            run_id,
            runs_dir,
            dry_run,
        } => commands::auto_flow::handle_auto(
            input,
            output,
            target_bpw,
            fit_vram,
            context,
            tp,
            dcp,
            overhead_gib,
            kv_bytes_per_tok,
            heal,
            heal_top_k,
            group_size,
            method,
            min_bits,
            max_bits,
            format,
            quant_backend,
            device,
            gpu_index,
            force_gpu,
            corpus,
            python,
            sensitivity,
            run_id,
            runs_dir,
            dry_run,
        ),
        Commands::Runs { action } => commands::auto_flow::handle_runs(action),
        Commands::Card { run, runs_dir, out } => commands::auto_flow::handle_card(run, runs_dir, out),
        Commands::Report { run, runs_dir, out } => {
            commands::auto_flow::handle_report(run, runs_dir, out)
        }
        Commands::Compare { reports, explain, json } => {
            commands::auto_flow::handle_compare(reports, explain, json)
        }
        Commands::Calibrate {
            model,
            out,
            corpus,
            group_size,
            method,
            device,
            gpu_index,
            force_gpu,
            python,
            dry_run,
        } => commands::quant_eval::handle_calibrate(
            model, out, corpus, group_size, method, device, gpu_index, force_gpu, python, dry_run,
        ),
        Commands::Allocate {
            sensitivity,
            target_bpw,
            min_bits,
            max_bits,
            out,
            json,
        } => commands::quant_eval::handle_allocate(sensitivity, target_bpw, min_bits, max_bits, out, json),
        Commands::Eval {
            teacher,
            student,
            corpus,
            device,
            gpu_index,
            force_gpu,
            max_tokens_per_category,
            bisect_top_k,
            zero_floor,
            generate_prompt,
            max_new_tokens,
            out,
            python,
            dry_run,
            json,
        } => commands::quant_eval::handle_eval(
            teacher,
            student,
            corpus,
            device,
            gpu_index,
            force_gpu,
            max_tokens_per_category,
            bisect_top_k,
            zero_floor,
            generate_prompt,
            max_new_tokens,
            out,
            python,
            dry_run,
            json,
        ),
        Commands::Quantize {
            input,
            output,
            bits,
            bit_map,
            group_size,
            method,
            format,
            backend,
            device,
            gpu_index,
            force_gpu,
            corpus,
            python,
            extra_keep,
            json,
        } => commands::quant_eval::handle_quantize(
            input, output, bits, bit_map, group_size, method, format, backend, device, gpu_index,
            force_gpu, corpus, python, extra_keep, json,
        ),
        Commands::Heal {
            teacher,
            student,
            output,
            steps,
            lr,
            revert,
            device,
            gpu_index,
            force_gpu,
            python,
            dry_run,
        } => commands::quant_eval::handle_heal(
            teacher, student, output, steps, lr, revert, device, gpu_index, force_gpu, python,
            dry_run,
        ),
        Commands::TrainQad {
            teacher,
            student,
            output,
            bits,
            group_size,
            steps,
            lr,
            kl_mode,
            on_policy,
            hysteresis_tau,
            corpus,
            max_seq_len,
            device,
            gpu_index,
            force_gpu,
            python,
            dry_run,
            json,
        } => commands::quant_eval::handle_train_qad(
            teacher, student, output, bits, group_size, steps, lr, kl_mode, on_policy,
            hysteresis_tau, corpus, max_seq_len, device, gpu_index, force_gpu, python, dry_run,
            json,
        ),
        Commands::Chat {
            model,
            compare_teacher,
            prompt,
            device,
            gpu_index,
            force_gpu,
            max_new_tokens,
            python,
            dry_run,
            json,
        } => commands::quant_eval::handle_chat(
            model,
            compare_teacher,
            prompt,
            device,
            gpu_index,
            force_gpu,
            max_new_tokens,
            python,
            dry_run,
            json,
        ),
        Commands::Export {
            target,
            recipe,
            source,
            output,
            bits,
            group_size,
            target_bpw,
            heal,
            external,
            ignition_bin,
            form,
            deployment,
            gpus,
            basalt_repo,
            workers,
            python,
            calibrated,
            run_id,
            runs_dir,
            execute,
            json,
        } => commands::export_stage::handle_export(
            target, recipe, source, output, bits, group_size, target_bpw, heal, external,
            ignition_bin, form, deployment, gpus, basalt_repo, workers, python, calibrated,
            run_id, runs_dir, execute, json,
        ),
        Commands::VerifyExport {
            teacher,
            exported,
            target,
            corpus,
            plant_fault,
            runtime_url,
            runtime_model,
            device,
            gpu_index,
            force_gpu,
            python,
            run_id,
            runs_dir,
            dry_run,
            json,
        } => commands::export_stage::handle_verify_export(
            teacher, exported, target, corpus, plant_fault, runtime_url, runtime_model, device,
            gpu_index, force_gpu, python, run_id, runs_dir, dry_run, json,
        ),
        Commands::Stage { action } => commands::export_stage::handle_stage(action),
        Commands::Sign { action } => commands::export_stage::handle_sign(action),
        Commands::Kernel { action } => commands::kernel_drafter::handle_kernel(action),
        Commands::TrainDrafter {
            model,
            output,
            steps,
            lr,
            draft_k,
            eval_tokens,
            verify_rollback,
            corpus,
            max_seq_len,
            device,
            gpu_index,
            force_gpu,
            python,
            dry_run,
            json,
        } => commands::kernel_drafter::handle_train_drafter(
            model, output, steps, lr, draft_k, eval_tokens, verify_rollback, corpus, max_seq_len,
            device, gpu_index, force_gpu, python, dry_run, json,
        ),
        Commands::Calib { action } => commands::cloud_ops::handle_calib(action),
        Commands::Job { action } => commands::cloud_ops::handle_job(action),
        Commands::Packet { action } => commands::cloud_ops::handle_packet(action),
        Commands::Bench {
            base_url,
            model,
            label,
            test_anthropic,
            quick,
            stability,
            concurrency,
            only_concurrency,
            out,
            run_id,
            runs_dir,
            json,
        } => commands::cloud_ops::handle_bench(
            base_url,
            model,
            label,
            test_anthropic,
            quick,
            stability,
            concurrency,
            only_concurrency,
            out,
            run_id,
            runs_dir,
            json,
        ),
        Commands::Wizard { step, dry_run } => wizard::run_wizard(step, dry_run),
        Commands::Studio { web, port, model, dry_run } => {
            let code = studio::run_studio(web, port, dry_run, model);
            if code != ExitCode::SUCCESS {
                return Err("studio exited with error".into());
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    #[test]
    fn compare_reports_emit_grade_verdict_and_next_step() {
        let dir = tempfile::tempdir().expect("tempdir");
        let report_path = dir.path().join("q3-eval.json");
        fs::write(
            &report_path,
            r#"{
  "name": "q3_demo",
  "backend": "cpu-rayon",
  "bits": 3,
  "effective_packed_bpw": 5.94,
  "overall_sqnr_db": 11.6,
  "metrics": {
    "mean_kl_divergence": 2.52,
    "p95_kl_divergence": 6.3,
    "top1_flip_rate": 0.72,
    "student_perplexity": 183.5,
    "perplexity_delta": 166.7,
    "by_category": {
      "code": { "mean_kl_divergence": 3.25 },
      "json_tools": { "mean_kl_divergence": 1.87 }
    }
  },
  "generation": {
    "loop_detected": true,
    "teacher_text": "def fib(n): return n",
    "student_text": "def fib(n): def fib(n):"
  }
}"#,
        )
        .expect("write eval json");

        let text =
            crate::commands::format_compare_reports(std::slice::from_ref(&report_path), false)
                .expect("text");
        assert!(text.contains("DEGRADED"));
        assert!(text.contains("Next step (q3_demo):"));
        let json_out =
            crate::commands::format_compare_reports(&[report_path], true).expect("json");
        let parsed: serde_json::Value = serde_json::from_str(&json_out).expect("parse");
        assert_eq!(parsed[0]["verdict"]["label"], "DEGRADED");
    }
}
