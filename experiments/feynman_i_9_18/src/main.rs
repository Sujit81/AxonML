use std::path::Path;
use std::process::ExitCode;

use feynman_i_9_18::config::{Config, FEATURES};
use feynman_i_9_18::{checkpoint, model, set_threads, train};

const USAGE: &str = "usage:
  feynman-i-9-18 train --objective TEXT [--setting value ...]
  feynman-i-9-18 infer CHECKPOINT x0 x1 x2 x3 x4 x5 x6 x7 x8";

fn infer(args: &[String]) -> Result<(), String> {
    let (path, values) = args.split_first().ok_or(USAGE)?;
    let values: Vec<f64> = values
        .iter()
        .map(|v| v.parse().map_err(|_| format!("not a number: {v}")))
        .collect::<Result<_, _>>()?;
    let (model, meta) = checkpoint::load(Path::new(path))?;
    let input = meta.scaler.scale_x(&values)?;
    let output = model::predict(&model, &input, FEATURES, 1)?;
    println!(
        "y = {} (y_units, dimensionless)",
        meta.scaler.unscale_y(output[0])
    );
    Ok(())
}

fn command(args: &[String]) -> Result<(), String> {
    match args.split_first() {
        Some((name, rest)) if name == "train" => {
            let mut cfg = Config::default();
            cfg.apply(rest)?;
            cfg.threads = set_threads(cfg.threads);
            train::run(&cfg).map(|dir| println!("run directory: {}", dir.display()))
        }
        Some((name, rest)) if name == "infer" => {
            set_threads(1);
            infer(rest)
        }
        _ => Err(USAGE.into()),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match command(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}
