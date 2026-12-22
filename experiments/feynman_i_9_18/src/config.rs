//! Every decided setting, overridable from the command line and recorded in the run log.

use serde::{Deserialize, Serialize};

/// Inputs x0..x8.
pub const FEATURES: usize = 9;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub data: String,
    pub runs_dir: String,
    pub tag: String,
    pub objective: String,

    pub train_rows: usize,
    pub val_rows: usize,
    pub test_rows: usize,
    pub split_seed: u64,
    pub init_seed: u64,
    pub shuffle_seed: u64,

    pub hidden_layers: usize,
    pub width: usize,

    pub batch: usize,
    pub epochs: usize,
    pub eval_batch: usize,
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub warmup_steps: usize,
    pub clip_norm: f32,
    /// Evaluations without improvement before stopping; 0 means 20% of `epochs`.
    pub patience: usize,
    pub queue_depth: usize,
    /// Threads for training shards, evaluation and matmul; 0 means all cores.
    pub threads: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            data: "dataset/feynman_i_9_18.csv".into(),
            runs_dir: "runs".into(),
            tag: "baseline".into(),
            objective: String::new(),
            train_rows: 80_000,
            val_rows: 10_000,
            test_rows: 10_000,
            split_seed: 20_261_220,
            init_seed: 1,
            shuffle_seed: 1,
            hidden_layers: 8,
            width: 48,
            batch: 128,
            epochs: 200,
            eval_batch: 2048,
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.99,
            eps: 1e-8,
            weight_decay: 0.01,
            warmup_steps: 500,
            clip_norm: 1.0,
            patience: 0,
            queue_depth: 4,
            threads: 0,
        }
    }
}

impl Config {
    /// Applies `--key value` pairs; keys are the field names with `-` or `_`.
    pub fn apply(&mut self, args: &[String]) -> Result<(), String> {
        let mut fields = serde_json::to_value(&*self).map_err(|e| e.to_string())?;
        let mut pairs = args.iter();
        while let Some(flag) = pairs.next() {
            let key = flag
                .strip_prefix("--")
                .ok_or_else(|| format!("expected --key, got {flag:?}"))?
                .replace('-', "_");
            let value = pairs
                .next()
                .ok_or_else(|| format!("{flag} needs a value"))?;
            let slot = fields
                .get_mut(&key)
                .ok_or_else(|| format!("unknown setting {flag}"))?;
            *slot = if slot.is_string() {
                serde_json::Value::String(value.clone())
            } else {
                serde_json::from_str(value).map_err(|e| format!("{flag} {value}: {e}"))?
            };
        }
        *self = serde_json::from_value(fields).map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn effective_patience(&self) -> usize {
        if self.patience > 0 {
            self.patience
        } else {
            (self.epochs / 5).max(1)
        }
    }
}
