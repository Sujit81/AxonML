// The reference is deliberately written as plain index loops.
#![allow(clippy::needless_range_loop)]

use axonml_autograd::Variable;
use axonml_nn::{Module, Sequential};
use axonml_tensor::Tensor;
use feynman_i_9_18::checkpoint::{self, Meta};
use feynman_i_9_18::config::FEATURES;
use feynman_i_9_18::data::{self, Part, Scaler, Table};
use feynman_i_9_18::model;
use feynman_i_9_18::parallel::Workers;
use feynman_i_9_18::train::learning_rate;

/// A synthetic I.9.18 table, so the tests need no dataset file.
fn table(rows: usize) -> Table {
    let mut state = 7u64;
    let mut uniform = |low: f64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        low + (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for _ in 0..rows {
        let v: Vec<f64> = [1.0, 1.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0]
            .iter()
            .map(|&low| uniform(low))
            .collect();
        let r2 = (v[4] - v[3]).powi(2) + (v[6] - v[5]).powi(2) + (v[8] - v[7]).powi(2);
        y.push(v[2] * v[0] * v[1] / r2);
        x.extend(v);
    }
    Table { x, y }
}

// ---------------------------------------------------------------------------
// Scalar f64 reference: no AxonML kernels involved.
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Layer {
    inputs: usize,
    outputs: usize,
    w: Vec<f64>,
    b: Vec<f64>,
}

fn sigmoid(v: f64) -> f64 {
    1.0 / (1.0 + (-v).exp())
}

/// Per-layer gradient `(dw, db)`.
type Grads = Vec<(Vec<f64>, Vec<f64>)>;

/// MSE loss and its gradient.
fn reference(layers: &[Layer], x: &[f64], y: &[f64]) -> (f64, Grads) {
    let mut grads: Vec<_> = layers
        .iter()
        .map(|l| (vec![0.0; l.w.len()], vec![0.0; l.b.len()]))
        .collect();
    let mut loss = 0.0;
    for (row, &target) in x.chunks(layers[0].inputs).zip(y) {
        let mut activations = vec![row.to_vec()];
        let mut sums = Vec::new();
        for (i, l) in layers.iter().enumerate() {
            let a = activations.last().unwrap();
            let z: Vec<f64> = (0..l.outputs)
                .map(|o| {
                    l.b[o]
                        + (0..l.inputs)
                            .map(|k| l.w[o * l.inputs + k] * a[k])
                            .sum::<f64>()
                })
                .collect();
            let out = if i + 1 == layers.len() {
                z.clone()
            } else {
                z.iter().map(|&v| v * sigmoid(v)).collect()
            };
            sums.push(z);
            activations.push(out);
        }
        let error = activations.last().unwrap()[0] - target;
        loss += error * error / y.len() as f64;
        let mut delta = vec![2.0 * error / y.len() as f64];
        for i in (0..layers.len()).rev() {
            let l = &layers[i];
            if i + 1 != layers.len() {
                for (d, &z) in delta.iter_mut().zip(&sums[i]) {
                    let s = sigmoid(z);
                    *d *= s * (1.0 + z * (1.0 - s));
                }
            }
            for o in 0..l.outputs {
                grads[i].1[o] += delta[o];
                for k in 0..l.inputs {
                    grads[i].0[o * l.inputs + k] += delta[o] * activations[i][k];
                }
            }
            delta = (0..l.inputs)
                .map(|k| {
                    (0..l.outputs)
                        .map(|o| l.w[o * l.inputs + k] * delta[o])
                        .sum()
                })
                .collect();
        }
    }
    (loss, grads)
}

fn mirror(model: &Sequential) -> Vec<Layer> {
    let widen = |t: Tensor<f32>| t.to_vec().into_iter().map(f64::from).collect::<Vec<_>>();
    model
        .parameters()
        .chunks(2)
        .map(|pair| Layer {
            outputs: pair[0].shape()[0],
            inputs: pair[0].shape()[1],
            w: widen(pair[0].data()),
            b: widen(pair[1].data()),
        })
        .collect()
}

fn batch(rows: usize) -> (Vec<f32>, Vec<f32>) {
    let t = table(rows);
    let all: Vec<usize> = (0..rows).collect();
    let part = Part::new(&t, &all, &Scaler::fit(&t, &all).unwrap()).unwrap();
    (part.x, part.y_scaled)
}

fn backward(model: &Sequential, x: &[f32], y: &[f32]) -> f32 {
    let n = y.len();
    let loss = model
        .forward(&Variable::new(
            Tensor::from_vec(x.to_vec(), &[n, FEATURES]).unwrap(),
            false,
        ))
        .mse_loss(&Variable::new(
            Tensor::from_vec(y.to_vec(), &[n, 1]).unwrap(),
            false,
        ));
    loss.backward();
    loss.data().to_vec()[0]
}

#[test]
fn reference_gradient_matches_finite_differences() {
    let layers = mirror(&model::build(FEATURES, 2, 5, 3));
    let (x, y) = batch(8);
    let x: Vec<f64> = x.into_iter().map(f64::from).collect();
    let y: Vec<f64> = y.into_iter().map(f64::from).collect();
    let (_, grads) = reference(&layers, &x, &y);
    let h = 1e-6;
    for i in 0..layers.len() {
        for j in 0..layers[i].w.len() + layers[i].b.len() {
            let nudged = |delta: f64| {
                let mut copy = layers.clone();
                let weights = copy[i].w.len();
                if j < weights {
                    copy[i].w[j] += delta;
                } else {
                    copy[i].b[j - weights] += delta;
                }
                reference(&copy, &x, &y).0
            };
            let numeric = (nudged(h) - nudged(-h)) / (2.0 * h);
            let analytic = if j < layers[i].w.len() {
                grads[i].0[j]
            } else {
                grads[i].1[j - layers[i].w.len()]
            };
            assert!(
                (numeric - analytic).abs() < 1e-7 * (1.0 + analytic.abs()),
                "layer {i} element {j}: {analytic} vs {numeric}"
            );
        }
    }
}

#[test]
fn axonml_gradients_match_the_scalar_reference() {
    // The full 9 -> 8 x 48 -> 1 network at the training batch size.
    let model = model::build(FEATURES, 8, 48, 3);
    let (x, y) = batch(128);
    let layers = mirror(&model);
    let loss = backward(&model, &x, &y);
    let x: Vec<f64> = x.into_iter().map(f64::from).collect();
    let y: Vec<f64> = y.into_iter().map(f64::from).collect();
    let (expected_loss, grads) = reference(&layers, &x, &y);
    assert!((f64::from(loss) - expected_loss).abs() < 1e-5 * (1.0 + expected_loss));
    for (i, pair) in model.parameters().chunks(2).enumerate() {
        for (param, expected) in pair.iter().zip([&grads[i].0, &grads[i].1]) {
            let got = param.grad().expect("gradient").to_vec();
            assert_eq!(got.len(), expected.len());
            let scale = expected.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for (g, e) in got.iter().zip(expected) {
                assert!(
                    (f64::from(*g) - e).abs() < 2e-5 * scale + 1e-9,
                    "layer {i}: {g} vs {e}"
                );
            }
        }
    }
}

#[test]
fn every_layer_receives_gradient() {
    let model = model::build(FEATURES, 8, 48, 1);
    let (x, y) = batch(64);
    backward(&model, &x, &y);
    for param in model.parameters() {
        let grad = param.grad().expect("gradient").to_vec();
        assert!(grad.iter().all(|v| v.is_finite()));
        assert!(grad.iter().any(|&v| v != 0.0), "{:?}", param.shape());
    }
}

#[test]
fn initialization_is_reproducible_and_sized_as_specified() {
    let flat = |seed| -> Vec<f32> {
        model::build(FEATURES, 8, 48, seed)
            .parameters()
            .iter()
            .flat_map(|p| p.data().to_vec())
            .collect()
    };
    assert_eq!(flat(5), flat(5));
    assert_ne!(flat(5), flat(6));
    assert_eq!(flat(5).len(), 16_993);

    let model = model::build(FEATURES, 8, 48, 5);
    let (weights, biases) = model::weights_and_biases(&model);
    assert_eq!((weights.len(), biases.len()), (9, 9));
    assert!(
        biases
            .iter()
            .all(|b| b.data().to_vec().iter().all(|&v| v == 0.0))
    );
    for (i, w) in weights.iter().enumerate() {
        let v = w.data().to_vec();
        let std = (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt();
        let (fan_in, gain) = (w.shape()[1] as f32, if i == 8 { 1.0 } else { 2.0 });
        let expected = (gain / fan_in).sqrt();
        assert!(
            (std / expected - 1.0).abs() < 0.3,
            "layer {i}: {std} vs {expected}"
        );
    }
}

#[test]
fn split_is_disjoint_reproducible_and_keeps_extremes_in_training() {
    let t = table(1000);
    let a = data::split(&t.y, 800, 100, 100, 9).unwrap();
    let b = data::split(&t.y, 800, 100, 100, 9).unwrap();
    assert_eq!((&a.train, &a.val, &a.test), (&b.train, &b.val, &b.test));
    let mut all: Vec<usize> = [&a.train[..], &a.val, &a.test].concat();
    all.sort_unstable();
    assert_eq!(all, (0..1000).collect::<Vec<_>>());
    let max = t.y.iter().cloned().fold(f64::MIN, f64::max);
    let min = t.y.iter().cloned().fold(f64::MAX, f64::min);
    assert!(a.train.iter().any(|&i| t.y[i] == max));
    assert!(a.train.iter().any(|&i| t.y[i] == min));
}

#[test]
fn scaler_sees_training_rows_only() {
    let mut t = table(1000);
    let split = data::split(&t.y, 800, 100, 100, 9).unwrap();
    let before = Scaler::fit(&t, &split.train).unwrap();
    // Wild values outside the training part must not move any statistic.
    for &row in split.val.iter().chain(&split.test) {
        t.y[row] = 1e6;
        for column in 0..FEATURES {
            t.x[row * FEATURES + column] = -1e6;
        }
    }
    assert_eq!(before, Scaler::fit(&t, &split.train).unwrap());
}

#[test]
fn scaling_round_trips_and_bad_input_is_rejected() {
    let t = table(100);
    let rows: Vec<usize> = (0..100).collect();
    let scaler = Scaler::fit(&t, &rows).unwrap();
    for &y in &t.y {
        assert!((scaler.unscale_y(scaler.scale_y(y)) / y - 1.0).abs() < 1e-6);
    }
    assert!(scaler.scale_x(&[1.0; 8]).is_err());
    assert!(scaler.scale_x(&[1.0; 10]).is_err());
    assert!(scaler.scale_x(&[f64::NAN; 9]).is_err());

    assert!(data::check_positive(&[1.0, 0.0]).is_err());
    let header = "x0,x1,x2,x3,x4,x5,x6,x7,x8,y";
    assert!(Table::parse(&format!("{header}\n1,1,1,1,1,1,1,1,1\n")).is_err());
    assert!(Table::parse(&format!("{header}\n1,1,1,1,1,1,1,1,1,1,1\n")).is_err());
    assert!(Table::parse(&format!("{header}\n1,1,1,1,x,1,1,1,1,1\n")).is_err());
}

#[test]
fn batch_order_depends_only_on_seed_and_epoch() {
    assert_eq!(data::epoch_order(500, 1, 3), data::epoch_order(500, 1, 3));
    assert_ne!(data::epoch_order(500, 1, 3), data::epoch_order(500, 1, 4));
    assert_ne!(data::epoch_order(500, 1, 3), data::epoch_order(500, 2, 3));

    let t = table(100);
    let rows: Vec<usize> = (0..100).collect();
    let part = Part::new(&t, &rows, &Scaler::fit(&t, &rows).unwrap()).unwrap();
    let dataset = part.dataset().unwrap();
    let run = || {
        let mut seen = Vec::new();
        let order = data::epoch_order(100, 1, 1);
        data::for_each_batch(&dataset, order, 32, 4, |x, y| {
            assert_eq!(x.shape()[1], FEATURES);
            assert_eq!(x.shape()[0], y.shape()[0]);
            seen.extend(y.to_vec());
            Ok(())
        })
        .unwrap();
        seen
    };
    let expected: Vec<f32> = data::epoch_order(100, 1, 1)
        .into_iter()
        .map(|i| part.y_scaled[i])
        .collect();
    assert_eq!(run(), expected);
    assert_eq!(run(), expected);
    // A failing consumer must stop the producer rather than hang.
    let failed = data::for_each_batch(
        &dataset,
        (0..100).collect(),
        1,
        1,
        |_, _| Err("stop".into()),
    );
    assert!(failed.is_err());
}

#[test]
fn schedule_warms_up_then_decays_to_zero() {
    let lr = |step| learning_rate(step, 1e-3, 500, 125_000);
    assert!((lr(0) - 2e-6).abs() < 1e-9);
    assert!((lr(499) - 1e-3).abs() < 1e-9);
    assert!(lr(500) <= 1e-3 && lr(500) > lr(60_000));
    assert!(lr(124_999).abs() < 1e-9);
}

#[test]
fn checkpoint_restores_model_and_preprocessing() {
    let t = table(100);
    let rows: Vec<usize> = (0..100).collect();
    let scaler = Scaler::fit(&t, &rows).unwrap();
    let part = Part::new(&t, &rows, &scaler).unwrap();
    let original = model::build(FEATURES, 8, 48, 11);
    let path = std::env::temp_dir().join(format!("feynman-{}.ckpt", std::process::id()));
    let meta = Meta {
        features: FEATURES,
        hidden_layers: 8,
        width: 48,
        scaler: scaler.clone(),
        epoch: 1,
        step: 2,
        val_mse_scaled: 0.5,
    };
    checkpoint::save(&path, &original, &meta).unwrap();
    let (loaded, loaded_meta) = checkpoint::load(&path).unwrap();
    assert_eq!(loaded_meta.scaler, scaler);
    let predict = |m: &Sequential| model::predict(m, &part.x, FEATURES, 32).unwrap();
    assert_eq!(predict(&original), predict(&loaded));

    let mut wrong = meta;
    wrong.features = 10;
    checkpoint::save(&path, &original, &wrong).unwrap();
    assert!(checkpoint::load(&path).is_err());
    std::fs::remove_file(path).unwrap();
}

#[test]
fn sharded_gradient_matches_the_single_thread_gradient() {
    let (x, y) = batch(128);
    let single = model::build(FEATURES, 8, 48, 3);
    let loss = backward(&single, &x, &y);
    // 3 gives uneven shards, which checks the row-count weighting.
    for shards in [3, 4] {
        let split = model::build(FEATURES, 8, 48, 3);
        let inputs = Tensor::from_vec(x.clone(), &[128, FEATURES]).unwrap();
        let targets = Tensor::from_vec(y.clone(), &[128, 1]).unwrap();
        let sharded = Workers::new(shards, 8, 48)
            .backward(&split, inputs, targets)
            .unwrap();
        assert!(
            (sharded - loss).abs() < 1e-6 * (1.0 + loss),
            "{sharded} vs {loss}"
        );
        for (a, b) in single.parameters().iter().zip(split.parameters()) {
            let a = a.grad().unwrap().to_vec();
            let scale = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            for (a, b) in a.iter().zip(b.grad().unwrap().to_vec()) {
                assert!((a - b).abs() < 2e-5 * scale + 1e-9, "{a} vs {b}");
            }
        }
    }
}
