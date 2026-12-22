//! The MLP, built from AxonML layers with seeded He-normal initialization.

use axonml_autograd::{Variable, no_grad};
use axonml_nn::{Linear, Module, Parameter, Sequential, SiLU, init};
use axonml_tensor::{Tensor, rng};
use rayon::prelude::*;

/// `features -> [width, SiLU] x hidden_layers -> 1`.
///
/// Weights: std sqrt(2/fan_in), output layer sqrt(1/fan_in). Biases: 0.
pub fn build(features: usize, hidden_layers: usize, width: usize, seed: u64) -> Sequential {
    rng::with_seed(seed, || {
        let layer = |fan_in: usize, fan_out: usize, gain: f32| {
            let std = (gain / fan_in as f32).sqrt();
            Linear::from_weights(
                init::normal(&[fan_out, fan_in], 0.0, std),
                Some(init::zeros(&[fan_out])),
            )
        };
        let mut model = Sequential::new();
        let mut fan_in = features;
        for _ in 0..hidden_layers {
            model.push(layer(fan_in, width, 2.0));
            model.push(SiLU);
            fan_in = width;
        }
        model.push(layer(fan_in, 1, 1.0));
        model
    })
}

/// Weight matrices and bias vectors, in layer order.
pub fn weights_and_biases(model: &Sequential) -> (Vec<Parameter>, Vec<Parameter>) {
    model
        .parameters()
        .into_iter()
        .partition(|p| p.shape().len() == 2)
}

/// Gradient-free predictions (scaled target space) for row-major `x`; the
/// chunks of `eval_batch` rows run in parallel.
pub fn predict(
    model: &Sequential,
    x: &[f32],
    features: usize,
    eval_batch: usize,
) -> Result<Vec<f32>, String> {
    let chunks = x
        .par_chunks(eval_batch.max(1) * features)
        .map(|chunk| {
            let input = Tensor::from_vec(chunk.to_vec(), &[chunk.len() / features, features])
                .map_err(|e| e.to_string())?;
            // The no-grad flag is per thread, so it is set inside the task.
            Ok(no_grad(|| {
                model.forward(&Variable::new(input, false)).data().to_vec()
            }))
        })
        .collect::<Result<Vec<Vec<f32>>, String>>()?;
    Ok(chunks.concat())
}
