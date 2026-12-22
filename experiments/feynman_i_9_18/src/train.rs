//! The training run: data, model, optimizer, schedule, early stopping, logging.

use std::path::{Path, PathBuf};
use std::time::Instant;

use axonml_nn::{Module, Parameter, Sequential};
use axonml_optim::{AdamW, CosineAnnealingLR, Optimizer, clip_grad_norm};
use axonml_serialize::StateDict;
use axonml_tensor::Tensor;
use axonml_train::EarlyStopping;
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::checkpoint::{self, Meta};
use crate::config::{Config, FEATURES};
use crate::data::{self, Part, Scaler, Table};
use crate::logger::Logger;
use crate::metrics::{Metrics, evaluate};
use crate::model;
use crate::parallel::Workers;

/// Linear warmup, then per-step cosine decay reaching 0 at the last step.
pub fn learning_rate(step: usize, base: f32, warmup: usize, max_steps: usize) -> f32 {
    if step < warmup {
        return base * (step + 1) as f32 / warmup as f32;
    }
    let decay = max_steps.saturating_sub(warmup).max(1);
    CosineAnnealingLR::with_lr(base, decay, 0.0).get_lr(step + 1 - warmup)
}

fn norm(t: &Tensor<f32>) -> f64 {
    t.to_vec()
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt()
}

fn score(
    model: &Sequential,
    part: &Part,
    scaler: &Scaler,
    train_mean: f64,
    eval_batch: usize,
) -> Result<Metrics, String> {
    let predicted = model::predict(model, &part.x, FEATURES, eval_batch)?;
    Ok(evaluate(
        &predicted,
        &part.y_scaled,
        &part.y,
        scaler,
        train_mean,
    ))
}

fn run_directory(cfg: &Config) -> Result<PathBuf, String> {
    let now = chrono::Utc::now();
    let day = Path::new(&cfg.runs_dir).join(now.format("%Y-%m-%d").to_string());
    std::fs::create_dir_all(&day).map_err(|e| e.to_string())?;
    let id = format!(
        "{}-{}-i{}s{}",
        now.format("%H%M%S"),
        cfg.tag,
        cfg.init_seed,
        cfg.shuffle_seed
    );
    let run = day.join(id);
    std::fs::create_dir(&run).map_err(|e| format!("{}: {e}", run.display()))?;
    Ok(run)
}

/// Commit hash of the code that ran, with `-dirty` for uncommitted changes.
fn code_revision() -> String {
    std::process::Command::new("git")
        .args([
            "describe",
            "--always",
            "--dirty",
            "--abbrev=40",
            "--match=NONE",
        ])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map_or_else(
            || "unknown".into(),
            |o| String::from_utf8_lossy(&o.stdout).trim().to_string(),
        )
}

fn validate(cfg: &Config) -> Result<(), String> {
    if cfg.objective.trim().is_empty() {
        return Err("--objective is required: say what this run is meant to show".into());
    }
    let positive = [
        cfg.batch,
        cfg.epochs,
        cfg.eval_batch,
        cfg.width,
        cfg.val_rows,
        cfg.test_rows,
    ];
    if positive.contains(&0) || cfg.lr <= 0.0 || cfg.clip_norm <= 0.0 {
        return Err("sizes, rows, lr and clip_norm must be positive".into());
    }
    Ok(())
}

pub fn run(cfg: &Config) -> Result<PathBuf, String> {
    validate(cfg)?;
    let text = std::fs::read(&cfg.data)
        .map_err(|e| format!("{}: {e} (build it with tools/fetch_dataset.py)", cfg.data))?;
    let data_sha256: String = Sha256::digest(&text)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let table = Table::parse(std::str::from_utf8(&text).map_err(|e| e.to_string())?)?;
    data::check_positive(&table.y)?;

    let split = data::split(
        &table.y,
        cfg.train_rows,
        cfg.val_rows,
        cfg.test_rows,
        cfg.split_seed,
    )?;
    let scaler = Scaler::fit(&table, &split.train)?;
    let train = Part::new(&table, &split.train, &scaler)?;
    let val = Part::new(&table, &split.val, &scaler)?;
    let test = Part::new(&table, &split.test, &scaler)?;
    let train_mean = train.y.iter().sum::<f64>() / train.len() as f64;
    let dataset = train.dataset()?;

    let model = model::build(FEATURES, cfg.hidden_layers, cfg.width, cfg.init_seed);
    let all = model.parameters();
    let (weights, biases) = model::weights_and_biases(&model);
    let parameter_count: usize = all.iter().map(Parameter::numel).sum();
    let betas = (cfg.beta1, cfg.beta2);
    // Two optimizers because weight decay applies to weights and not to biases.
    let mut optimizers = [
        AdamW::with_options(
            weights.clone(),
            cfg.lr,
            betas,
            cfg.eps,
            cfg.weight_decay,
            false,
        ),
        AdamW::with_options(biases, cfg.lr, betas, cfg.eps, 0.0, false),
    ];

    let workers = Workers::new(cfg.threads, cfg.hidden_layers, cfg.width);
    let steps_per_epoch = train.len().div_ceil(cfg.batch);
    let max_steps = steps_per_epoch * cfg.epochs;
    let patience = cfg.effective_patience();

    let dir = run_directory(cfg)?;
    let log = Logger::create(&dir.join("training.jsonl")).map_err(|e| e.to_string())?;
    log.event(
        "run_config",
        json!({
            "objective": cfg.objective,
            "config": cfg,
            "framework": "AxonML",
            "code_revision": code_revision(),
            "data_sha256": data_sha256,
            "input_shape": [FEATURES],
            "parameter_count": parameter_count,
            "scaler": scaler,
            "steps_per_epoch": steps_per_epoch,
            "max_steps": max_steps,
            "patience": patience,
            "detected_cores": std::thread::available_parallelism().map_or(1, |n| n.get()),
            "y_unit": "y_units (dimensionless)",
            "train_mean_y": train_mean,
        }),
        Some(format!(
            "run {} | {} params | {} train / {} val / {} test rows | {} epochs x {} steps",
            dir.display(),
            parameter_count,
            train.len(),
            val.len(),
            test.len(),
            cfg.epochs,
            steps_per_epoch
        )),
    );

    let meta = |epoch: usize, step: usize, val_mse: f64| Meta {
        features: FEATURES,
        hidden_layers: cfg.hidden_layers,
        width: cfg.width,
        scaler: scaler.clone(),
        epoch,
        step,
        val_mse_scaled: val_mse,
    };

    let mut stopper = EarlyStopping::new(patience);
    let mut best: Option<(f64, usize, StateDict)> = None;
    let mut step = 0;
    let mut last = (0, f64::NAN);
    let mut stop_reason = "max_epochs";

    for epoch in 1..=cfg.epochs {
        let started = Instant::now();
        let order = data::epoch_order(train.len(), cfg.shuffle_seed, epoch);
        let (mut loss_sum, mut norm_sum, mut norm_max, mut clipped) = (0.0, 0.0, 0.0f32, 0usize);
        let mut layer_norms = vec![0.0f64; weights.len()];
        let mut lr = 0.0;
        let mut steps = 0usize;

        data::for_each_batch(&dataset, order, cfg.batch, cfg.queue_depth, |x, y| {
            lr = learning_rate(step, cfg.lr, cfg.warmup_steps, max_steps);
            for optimizer in &mut optimizers {
                optimizer.set_lr(lr);
                optimizer.zero_grad();
            }
            let value = workers.backward(&model, x, y)?;
            for (sum, weight) in layer_norms.iter_mut().zip(&weights) {
                let grad = weight
                    .grad()
                    .ok_or_else(|| format!("no gradient for a weight at step {step}"))?;
                *sum += norm(&grad);
            }
            let total = clip_grad_norm(&all, cfg.clip_norm);
            if !value.is_finite() || !total.is_finite() {
                return Err(format!(
                    "diverged at step {step}: loss {value}, gradient norm {total}"
                ));
            }
            for optimizer in &mut optimizers {
                optimizer.step();
            }
            loss_sum += f64::from(value);
            norm_sum += f64::from(total);
            norm_max = norm_max.max(total);
            clipped += usize::from(total > cfg.clip_norm);
            step += 1;
            steps += 1;
            Ok(())
        })?;

        let train_metrics = score(&model, &train, &scaler, train_mean, cfg.eval_batch)?;
        let val_metrics = score(&model, &val, &scaler, train_mean, cfg.eval_batch)?;
        let per_step = steps as f64;
        layer_norms.iter_mut().for_each(|v| *v /= per_step);
        let weight_norms: Vec<f64> = weights.iter().map(|w| norm(&w.data())).collect();
        let seconds = started.elapsed().as_secs_f64();
        log.event(
            "epoch",
            json!({
                "epoch": epoch,
                "step": step,
                "lr": lr,
                "batch": cfg.batch,
                "base_lr": cfg.lr,
                "epochs": cfg.epochs,
                "batch_loss_mean": loss_sum / per_step,
                "train": train_metrics,
                "val": val_metrics,
                "gap_mse_scaled": val_metrics.mse_scaled - train_metrics.mse_scaled,
                "gap_mae": val_metrics.mae - train_metrics.mae,
                "grad_norm_mean": norm_sum / per_step,
                "grad_norm_max": norm_max,
                "clipped_fraction": clipped as f64 / per_step,
                "layer_grad_norm_mean": layer_norms,
                "layer_weight_norm": weight_norms,
                "seconds": seconds,
            }),
            Some(format!(
                "epoch {epoch:>3}/{} lr {lr:.2e} | mse {:.2e}/{:.2e} | mae {:.2e}/{:.2e} | r2 {:.7} | |g| {:.3} clip {:.0}% | {seconds:.1}s",
                cfg.epochs,
                train_metrics.mse_scaled,
                val_metrics.mse_scaled,
                train_metrics.mae,
                val_metrics.mae,
                val_metrics.r2,
                norm_sum / per_step,
                100.0 * clipped as f64 / per_step,
            )),
        );

        last = (epoch, val_metrics.mse_scaled);
        if best.as_ref().is_none_or(|b| val_metrics.mse_scaled < b.0) {
            checkpoint::save(
                &dir.join("best.ckpt"),
                &model,
                &meta(epoch, step, val_metrics.mse_scaled),
            )?;
            best = Some((
                val_metrics.mse_scaled,
                epoch,
                StateDict::from_module(&model),
            ));
        }
        if stopper.should_stop(val_metrics.mse_scaled as f32) {
            stop_reason = "early_stopping";
            break;
        }
    }

    checkpoint::save(&dir.join("final.ckpt"), &model, &meta(last.0, step, last.1))?;
    let (_, best_epoch, best_state) = best.ok_or("no epoch finished")?;
    checkpoint::restore(&model, &best_state)?;

    // The only place the test part is scored.
    let train_metrics = score(&model, &train, &scaler, train_mean, cfg.eval_batch)?;
    let val_metrics = score(&model, &val, &scaler, train_mean, cfg.eval_batch)?;
    let test_metrics = score(&model, &test, &scaler, train_mean, cfg.eval_batch)?;
    let v = val_metrics;
    let acceptance = json!({
        "objective_met": v.mae <= 1.5e-4 && v.rmse <= 3e-4 && v.r2 >= 0.99999,
        "good_at_200_epochs": v.mae <= 6e-5 && v.rmse <= 1.2e-4 && v.r2 >= 0.999998,
        "val_train_mae_ratio": v.mae / train_metrics.mae,
        "val_train_mae_ratio_ok": v.mae / train_metrics.mae <= 1.25,
        "test_val_mae_ratio": test_metrics.mae / v.mae,
        "test_val_mae_ratio_ok": test_metrics.mae <= 1.15 * v.mae,
    });
    log.event(
        "final",
        json!({
            "best_epoch": best_epoch,
            "epochs_run": last.0,
            "steps": step,
            "stop_reason": stop_reason,
            "batch": cfg.batch,
            "base_lr": cfg.lr,
            "train": train_metrics,
            "val": val_metrics,
            "test": test_metrics,
            "acceptance": acceptance,
        }),
        Some(format!(
            "best epoch {best_epoch}/{} ({stop_reason})\n  val  mae {:.3e} rmse {:.3e} mape {:.4}% r2 {:.8}\n  test mae {:.3e} rmse {:.3e} mape {:.4}% r2 {:.8}\n  acceptance {acceptance}",
            last.0,
            val_metrics.mae,
            val_metrics.rmse,
            val_metrics.mape,
            val_metrics.r2,
            test_metrics.mae,
            test_metrics.rmse,
            test_metrics.mape,
            test_metrics.r2,
        )),
    );
    log.finish()?;
    Ok(dir)
}
