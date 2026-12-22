//! CSV loading, the seeded split, train-only scaling and the background loader.

use std::sync::mpsc::sync_channel;
use std::thread;

use axonml_data::{DataLoader, Dataset, SubsetDataset, TensorDataset};
use axonml_tensor::Tensor;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use serde::{Deserialize, Serialize};

use crate::config::FEATURES;

/// Raw rows: `x` is row-major `[n, 9]`, `y` is `[n]`.
pub struct Table {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
}

impl Table {
    pub fn rows(&self) -> usize {
        self.y.len()
    }

    pub fn load(path: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("{path}: {e} (build it with tools/fetch_dataset.py)"))?;
        Self::parse(&text)
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let mut lines = text.lines();
        let header = lines.next().ok_or("empty CSV")?;
        let want = "x0,x1,x2,x3,x4,x5,x6,x7,x8,y";
        if header.trim() != want {
            return Err(format!("header must be {want:?}, got {header:?}"));
        }
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for (number, line) in lines.enumerate() {
            let mut cells = line.trim().split(',');
            for column in 0..=FEATURES {
                let value: f64 = cells
                    .next()
                    .and_then(|c| c.parse().ok())
                    .filter(|v: &f64| v.is_finite())
                    .ok_or_else(|| format!("row {}: bad value in column {column}", number + 2))?;
                if column < FEATURES {
                    x.push(value);
                } else {
                    y.push(value);
                }
            }
            if cells.next().is_some() {
                return Err(format!(
                    "row {}: more than {} columns",
                    number + 2,
                    FEATURES + 1
                ));
            }
        }
        Ok(Self { x, y })
    }
}

pub struct Split {
    pub train: Vec<usize>,
    pub val: Vec<usize>,
    pub test: Vec<usize>,
}

/// Seeded permutation; the rows holding the global max and min of `y` go to training.
pub fn split(y: &[f64], train: usize, val: usize, test: usize, seed: u64) -> Result<Split, String> {
    if train + val + test != y.len() || train < 2 {
        return Err(format!(
            "split {train}+{val}+{test} does not cover the {} rows",
            y.len()
        ));
    }
    let by_y = |a: &usize, b: &usize| y[*a].total_cmp(&y[*b]);
    let max = (0..y.len()).max_by(by_y).ok_or("no rows")?;
    let min = (0..y.len()).min_by(by_y).ok_or("no rows")?;
    let mut rest: Vec<usize> = (0..y.len()).filter(|&i| i != max && i != min).collect();
    rest.shuffle(&mut StdRng::seed_from_u64(seed));
    let mut head = vec![max, min];
    head.dedup();
    head.extend_from_slice(&rest);
    Ok(Split {
        train: head[..train].to_vec(),
        val: head[train..train + val].to_vec(),
        test: head[train + val..].to_vec(),
    })
}

/// Inputs: min/max to [-1, 1]. Target: ln, then min/max to [-1, 1].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Scaler {
    pub features: usize,
    pub x_min: Vec<f64>,
    pub x_max: Vec<f64>,
    pub ln_y_min: f64,
    pub ln_y_max: f64,
}

impl Scaler {
    /// Fitted on the given (training) rows only.
    pub fn fit(table: &Table, rows: &[usize]) -> Result<Self, String> {
        check_positive(&table.y)?;
        let mut scaler = Self {
            features: FEATURES,
            x_min: vec![f64::INFINITY; FEATURES],
            x_max: vec![f64::NEG_INFINITY; FEATURES],
            ln_y_min: f64::INFINITY,
            ln_y_max: f64::NEG_INFINITY,
        };
        for &row in rows {
            for column in 0..FEATURES {
                let v = table.x[row * FEATURES + column];
                scaler.x_min[column] = scaler.x_min[column].min(v);
                scaler.x_max[column] = scaler.x_max[column].max(v);
            }
            let ln_y = table.y[row].ln();
            scaler.ln_y_min = scaler.ln_y_min.min(ln_y);
            scaler.ln_y_max = scaler.ln_y_max.max(ln_y);
        }
        let constant = (0..FEATURES).any(|c| scaler.x_max[c] <= scaler.x_min[c]);
        if constant || scaler.ln_y_max <= scaler.ln_y_min {
            return Err("a column is constant on the training rows".into());
        }
        Ok(scaler)
    }

    /// Scales one example; rejects anything but exactly 9 finite values.
    pub fn scale_x(&self, values: &[f64]) -> Result<Vec<f32>, String> {
        if values.len() != self.features {
            return Err(format!(
                "expected {} input values, got {}",
                self.features,
                values.len()
            ));
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err("input values must be finite".into());
        }
        Ok(values
            .iter()
            .enumerate()
            .map(|(c, v)| {
                (2.0 * (v - self.x_min[c]) / (self.x_max[c] - self.x_min[c]) - 1.0) as f32
            })
            .collect())
    }

    pub fn scale_y(&self, y: f64) -> f32 {
        (2.0 * (y.ln() - self.ln_y_min) / (self.ln_y_max - self.ln_y_min) - 1.0) as f32
    }

    /// Inverse min/max, then exp: back to y units.
    pub fn unscale_y(&self, scaled: f32) -> f64 {
        ((f64::from(scaled) + 1.0) * 0.5 * (self.ln_y_max - self.ln_y_min) + self.ln_y_min).exp()
    }
}

pub fn check_positive(y: &[f64]) -> Result<(), String> {
    match y.iter().position(|&v| v <= 0.0) {
        Some(row) => Err(format!(
            "y must be > 0 for the log transform; row {} has {}",
            row + 2,
            y[row]
        )),
        None => Ok(()),
    }
}

/// One part of the split, pre-scaled and held in RAM.
pub struct Part {
    pub x: Vec<f32>,
    pub y_scaled: Vec<f32>,
    pub y: Vec<f64>,
}

impl Part {
    pub fn new(table: &Table, rows: &[usize], scaler: &Scaler) -> Result<Self, String> {
        let mut part = Self {
            x: Vec::with_capacity(rows.len() * FEATURES),
            y_scaled: Vec::with_capacity(rows.len()),
            y: Vec::with_capacity(rows.len()),
        };
        for &row in rows {
            part.x
                .extend(scaler.scale_x(&table.x[row * FEATURES..(row + 1) * FEATURES])?);
            part.y_scaled.push(scaler.scale_y(table.y[row]));
            part.y.push(table.y[row]);
        }
        Ok(part)
    }

    pub fn len(&self) -> usize {
        self.y.len()
    }

    pub fn is_empty(&self) -> bool {
        self.y.is_empty()
    }

    pub fn dataset(&self) -> Result<TensorDataset, String> {
        let n = self.len();
        let x = Tensor::from_vec(self.x.clone(), &[n, FEATURES]).map_err(|e| e.to_string())?;
        let y = Tensor::from_vec(self.y_scaled.clone(), &[n, 1]).map_err(|e| e.to_string())?;
        Ok(TensorDataset::new(x, y))
    }
}

/// The row order of one epoch, a function of `(shuffle_seed, epoch)` only.
pub fn epoch_order(len: usize, shuffle_seed: u64, epoch: usize) -> Vec<usize> {
    let mut seed = [0u8; 32];
    seed[..8].copy_from_slice(&shuffle_seed.to_le_bytes());
    seed[8..16].copy_from_slice(&(epoch as u64).to_le_bytes());
    let mut order: Vec<usize> = (0..len).collect();
    order.shuffle(&mut StdRng::from_seed(seed));
    order
}

/// Runs `consume` on every batch of one epoch while a single producer thread
/// assembles the next ones into a bounded queue. Stops at the first error.
pub fn for_each_batch(
    dataset: &TensorDataset,
    order: Vec<usize>,
    batch: usize,
    queue_depth: usize,
    mut consume: impl FnMut(Tensor<f32>, Tensor<f32>) -> Result<(), String>,
) -> Result<(), String> {
    assert_eq!(order.len(), dataset.len());
    thread::scope(|scope| {
        let (sender, receiver) = sync_channel(queue_depth.max(1));
        scope.spawn(move || {
            let loader = DataLoader::new(SubsetDataset::new(dataset.clone(), order), batch);
            for next in loader.iter() {
                // The receiver is gone only when the consumer failed.
                if sender.send((next.data, next.targets)).is_err() {
                    break;
                }
            }
        });
        for (x, y) in receiver {
            consume(x, y)?;
        }
        Ok(())
    })
}
