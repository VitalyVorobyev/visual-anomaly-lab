use std::path::PathBuf;

use anomaly_lab_runner::{LoadedBundle, write_f32};
use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(name = "anomaly-lab-runner", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Validate hashes and run the bundle's deterministic parity fixture.
    Verify {
        /// Directory containing manifest.json and its declared payloads.
        bundle: PathBuf,
    },
    /// Run one prepared little-endian NCHW float32 tensor.
    Infer {
        bundle: PathBuf,
        #[arg(long)]
        input: PathBuf,
        /// Optional little-endian float32 anomaly-map output (anomaly bundles only).
        #[arg(long)]
        map_output: Option<PathBuf>,
        /// Optional confidence override for object-detection bundles.
        #[arg(long)]
        confidence: Option<f32>,
    },
}

fn main() {
    if let Err(error) = run() {
        let payload = serde_json::json!({
            "status": "error",
            "error": format!("{error:#}"),
        });
        eprintln!(
            "{}",
            serde_json::to_string(&payload).expect("serialize error report")
        );
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Verify { bundle } => match LoadedBundle::open(bundle)? {
            LoadedBundle::Anomaly(b) => {
                println!("{}", serde_json::to_string(&b.verify_fixture()?)?);
            }
            LoadedBundle::Detection(b) => {
                println!("{}", serde_json::to_string(&b.verify_fixture()?)?);
            }
        },
        Command::Infer {
            bundle,
            input,
            map_output,
            confidence,
        } => match LoadedBundle::open(bundle)? {
            LoadedBundle::Anomaly(b) => {
                let (report, map) = b.infer_file(input)?;
                if let Some(path) = map_output {
                    write_f32(&path, &map)
                        .with_context(|| format!("write anomaly map {}", path.display()))?;
                }
                println!("{}", serde_json::to_string(&report)?);
            }
            LoadedBundle::Detection(b) => {
                let report = b.infer_file(input, confidence)?;
                println!("{}", serde_json::to_string(&report)?);
            }
        },
    }
    Ok(())
}
