//! MSE in the scaled target space; every other metric in y units.

use serde::Serialize;

use crate::data::Scaler;

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Metrics {
    pub mse_scaled: f64,
    pub mae: f64,
    pub rmse: f64,
    /// Percent.
    pub mape: f64,
    pub r2: f64,
    pub max_abs_error: f64,
    /// MAE divided by the MAE of always predicting the training mean.
    pub mae_over_mean_predictor: f64,
}

pub fn evaluate(
    predicted_scaled: &[f32],
    y_scaled: &[f32],
    y: &[f64],
    scaler: &Scaler,
    train_mean: f64,
) -> Metrics {
    assert_eq!(predicted_scaled.len(), y.len());
    assert_eq!(y_scaled.len(), y.len());
    let n = y.len() as f64;
    let mean = y.iter().sum::<f64>() / n;
    let (mut mse, mut abs, mut sq, mut pct, mut tot, mut max, mut base) =
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0f64, 0.0);
    for ((&p, &t), &truth) in predicted_scaled.iter().zip(y_scaled).zip(y) {
        mse += f64::from(p - t).powi(2);
        let error = scaler.unscale_y(p) - truth;
        abs += error.abs();
        sq += error * error;
        pct += (error / truth).abs();
        tot += (truth - mean).powi(2);
        base += (truth - train_mean).abs();
        // NaN must stay visible, and f64::max would drop it.
        max = if error.is_nan() {
            f64::NAN
        } else {
            max.max(error.abs())
        };
    }
    Metrics {
        mse_scaled: mse / n,
        mae: abs / n,
        rmse: (sq / n).sqrt(),
        mape: 100.0 * pct / n,
        r2: 1.0 - sq / tot,
        max_abs_error: max,
        mae_over_mean_predictor: abs / base,
    }
}
