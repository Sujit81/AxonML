//! AxonML checkpoints carrying the weights, the model shape and the preprocessing.

use std::path::Path;

use axonml_nn::{Module, Sequential};
use axonml_serialize::{Checkpoint, StateDict, load_checkpoint, save_checkpoint};
use serde::{Deserialize, Serialize};

use crate::config::FEATURES;
use crate::data::Scaler;
use crate::model;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Meta {
    pub features: usize,
    pub hidden_layers: usize,
    pub width: usize,
    pub scaler: Scaler,
    pub epoch: usize,
    pub step: usize,
    pub val_mse_scaled: f64,
}

pub fn save(path: &Path, model: &Sequential, meta: &Meta) -> Result<(), String> {
    let checkpoint = Checkpoint::builder()
        .model_state(StateDict::from_module(model))
        .config(
            "meta",
            &serde_json::to_string(meta).map_err(|e| e.to_string())?,
        )
        .epoch(meta.epoch)
        .global_step(meta.step)
        .build();
    save_checkpoint(&checkpoint, path).map_err(|e| format!("{}: {e}", path.display()))
}

/// Copies every tensor of `state` into the model; any mismatch is an error.
pub fn restore(model: &Sequential, state: &StateDict) -> Result<(), String> {
    let params = model.named_parameters();
    if params.len() != state.len() {
        return Err(format!(
            "checkpoint has {} tensors, model has {}",
            state.len(),
            params.len()
        ));
    }
    for (name, param) in params {
        let tensor = state
            .get(&name)
            .ok_or_else(|| format!("checkpoint lacks {name}"))?
            .data
            .to_tensor()
            .map_err(|e| format!("{name}: {e}"))?;
        if tensor.shape() != param.shape() {
            return Err(format!(
                "{name}: shape {:?}, expected {:?}",
                tensor.shape(),
                param.shape()
            ));
        }
        param.update_data(tensor);
    }
    Ok(())
}

pub fn load(path: &Path) -> Result<(Sequential, Meta), String> {
    let checkpoint = load_checkpoint(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let text = checkpoint
        .config
        .get("meta")
        .ok_or("checkpoint has no preprocessing metadata")?;
    let meta: Meta = serde_json::from_str(text).map_err(|e| e.to_string())?;
    if meta.features != FEATURES || meta.scaler.features != FEATURES {
        return Err(format!(
            "checkpoint is for {} features, this program uses {FEATURES}",
            meta.features
        ));
    }
    let model = model::build(meta.features, meta.hidden_layers, meta.width, 0);
    restore(&model, &checkpoint.model_state)?;
    Ok((model, meta))
}
