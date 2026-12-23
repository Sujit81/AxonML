//! One training gradient computed on all cores.
//!
//! AxonML does split the 128x48x48 multiplies across threads, but the pieces are
//! too small for that to pay off, so the split is made one level up: each thread runs a replica of the model on its share of
//! the batch, and the shard gradients are combined weighted by row count. That
//! is the full-batch mean gradient, up to floating-point rounding.

use axonml_autograd::Variable;
use axonml_nn::{Module, Parameter, Sequential};
use axonml_tensor::Tensor;
use rayon::prelude::*;

use crate::config::FEATURES;
use crate::model;

pub struct Workers {
    replicas: Vec<Sequential>,
}

fn tensor(data: &[f32], columns: usize) -> Result<Tensor<f32>, String> {
    Tensor::from_vec(data.to_vec(), &[data.len() / columns, columns]).map_err(|e| e.to_string())
}

fn loss_and_backward(model: &Sequential, x: Tensor<f32>, y: Tensor<f32>) -> f32 {
    let loss = model
        .forward(&Variable::new(x, false))
        .mse_loss(&Variable::new(y, false));
    let value = loss.data().to_vec()[0];
    loss.backward();
    value
}

impl Workers {
    /// `count` shards; 1 means the master model is used directly.
    pub fn new(count: usize, hidden_layers: usize, width: usize) -> Self {
        let replicas = if count > 1 { count } else { 0 };
        Self {
            replicas: (0..replicas)
                .map(|_| model::build(FEATURES, hidden_layers, width, 0))
                .collect(),
        }
    }

    /// Leaves the batch-mean gradient on `model`'s parameters (which must be
    /// zeroed by the caller) and returns the batch-mean loss.
    pub fn backward(
        &self,
        model: &Sequential,
        x: Tensor<f32>,
        y: Tensor<f32>,
    ) -> Result<f32, String> {
        if self.replicas.is_empty() {
            return Ok(loss_and_backward(model, x, y));
        }
        let master: Vec<Parameter> = model.parameters();
        let (x, y) = (x.to_vec(), y.to_vec());
        let rows = y.len();
        let shard = rows.div_ceil(self.replicas.len()).max(1);

        let parts = self
            .replicas
            .par_iter()
            .zip(x.par_chunks(shard * FEATURES).zip(y.par_chunks(shard)))
            .map(|(replica, (x, y))| {
                let params = replica.parameters();
                for (mine, theirs) in params.iter().zip(&master) {
                    mine.update_data(theirs.data());
                    mine.zero_grad();
                }
                let share = y.len() as f32 / rows as f32;
                let loss = loss_and_backward(replica, tensor(x, FEATURES)?, tensor(y, 1)?);
                let grads = params
                    .iter()
                    .map(|p| {
                        p.grad()
                            .map(|g| g.mul_scalar(share))
                            .ok_or_else(|| "a parameter got no gradient".to_string())
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok((loss * share, grads))
            })
            .collect::<Result<Vec<_>, String>>()?;

        // Summed in shard order, so a fixed thread count gives fixed results.
        let mut parts = parts.into_iter();
        let (mut loss, mut total) = parts.next().ok_or("empty batch")?;
        for (part_loss, grads) in parts {
            loss += part_loss;
            for (sum, grad) in total.iter_mut().zip(grads) {
                *sum = sum.add(&grad).map_err(|e| e.to_string())?;
            }
        }
        for (param, grad) in master.iter().zip(total) {
            param.set_grad(grad);
        }
        Ok(loss)
    }
}
