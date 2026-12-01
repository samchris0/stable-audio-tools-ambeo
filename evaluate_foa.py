"""Reconstruct a seeded FOA validation dataset and save audio and metrics."""
import argparse
import csv
import json
from pathlib import Path

import torch
import torchaudio

from stable_audio_tools.training.metrics.directional_records import directional_record
from stable_audio_tools.training.metrics.foa_sample_metrics import FOASampleMetrics
from stable_audio_tools.training.losses.foa_spatial import (
    FOASpatialCovariance, SpatialCovarianceLoss, directional_features, directional_metric,
)


def load_checkpoint(path, config_path=None, weights="auto"):
    from stable_audio_tools.models import create_model_from_config

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = json.loads(Path(config_path).read_text()) if config_path else checkpoint.get("model_config")
    if not config:
        raise ValueError("Checkpoint has no embedded model config; supply --model-config")
    if config.get("model_type") != "autoencoder" or config.get("audio_channels") != 4:
        raise ValueError("This evaluator requires a four-channel FOA autoencoder")
    state = checkpoint.get("state_dict", checkpoint)
    ema = "autoencoder_ema.ema_model."
    online = "autoencoder."
    has_ema = any(k.startswith(ema) for k in state)
    if weights == "ema" and not has_ema:
        raise ValueError("Checkpoint does not contain EMA model weights")
    prefix = ema if (weights == "ema" or (weights == "auto" and has_ema)) else online
    selected = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    if not selected:
        if has_ema or any(k.startswith(online) for k in state):
            raise ValueError(f"Checkpoint does not contain the requested {weights} model weights")
        selected = state  # exported standalone model state
        prefix = "standalone"
    model = create_model_from_config(config)
    model.load_state_dict(selected, strict=True)
    return model, config, checkpoint.get("global_step"), prefix


def read_reference_hashes(path):
    if not path:
        return None
    with open(path, encoding="utf-8") as file:
        return {json.loads(line)["audio_sha256"] for line in file if line.strip()}


def evaluate(model, config, loader, output_dir, *, device="cpu", checkpoint_step=None,
             weights="unknown", reference_hashes=None, max_samples=None):
    from stable_audio_tools.training.losses.auraloss import STFTLoss

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "audio").mkdir()
    device = torch.device(device)
    model = model.to(device).eval()
    eval_config = config.get("training", {}).get("eval_loss_configs", {})
    direction_config = eval_config.get("directional", {})
    extractor = FOASpatialCovariance(config["sample_rate"], **direction_config.get("extractor", {}))
    spatial_config = config.get("training", {}).get("loss_configs", {}).get("spatial", {}).get("extractor", {})
    spatial = SpatialCovarianceLoss(config["sample_rate"], **spatial_config)
    stft = STFTLoss(**eval_config.get("stft", {}))
    thresholds = direction_config.get("thresholds", {})
    diagnostics = FOASampleMetrics(config["sample_rate"],
        config.get("training", {}).get("loss_configs", {}).get("spectral", {}).get("config", {}),
        min_energy=thresholds.get("min_energy", 1e-8), eps=extractor.eps)
    rows = []
    totals = {key: 0 for key in ("angle_sum", "comparable_count", "valid_count", "region_count", "missing_count")}
    with torch.inference_mode():
        for batch_idx, (audio, metadata) in enumerate(loader):
            if max_samples is not None and len(rows) >= max_samples:
                break
            original = audio[0:1].to(device)
            encoder_input = original
            if config.get("training", {}).get("force_input_mono", False):
                encoder_input = original.mean(dim=1, keepdim=True)
            latent, _ = model.encode(encoder_input, return_info=True)
            reconstruction = model.decode(latent)
            length = min(original.shape[-1], reconstruction.shape[-1])
            original = original[..., :length].float().cpu()
            reconstruction = reconstruction[..., :length].float().cpu()
            if original.shape[1] != 4 or reconstruction.shape[1] != 4:
                raise ValueError("Expected four-channel original and reconstruction")
            ref = directional_features(extractor, original)
            pred = directional_features(extractor, reconstruction)
            counts = directional_metric(ref, pred, return_counts=True, **thresholds)
            sample_metadata = metadata[0] if isinstance(metadata, (list, tuple)) else metadata
            row = directional_record(original[0], sample_metadata, counts, step=checkpoint_step,
                                     epoch=None, validation_id="offline", batch_idx=batch_idx, sample_idx=0)
            row.update(diagnostics(original, reconstruction, ref, pred))
            row["stft_loss"] = float(stft(reconstruction, original))
            row["spatial_cov_loss"] = float(spatial(reconstruction, original))
            row["reference_hash_match"] = (row["audio_sha256"] in reference_hashes
                                           if reference_hashes is not None else None)
            stem = f"{len(rows):05d}_{row['audio_sha256'][:12]}"
            for label, signal in (("original", original), ("reconstruction", reconstruction)):
                name = f"audio/{stem}_{label}.wav"
                # Float WAV avoids integer clipping or independently normalizing either signal.
                torchaudio.save(str(output_dir / name), signal[0], config["sample_rate"],
                                encoding="PCM_F", bits_per_sample=32)
                row[f"{label}_audio"] = name
            for key in totals:
                totals[key] += counts[key].item()
            rows.append(row)
            print(f"Evaluated {len(rows)}: {row['sample_id']} (direction error: {row['direction_error_deg']})", flush=True)
    if not rows:
        raise ValueError("Validation dataset yielded no samples")
    def ratio(a, b):
        return totals[a] / totals[b] if totals[b] else None
    summary = {
        "samples": len(rows), "checkpoint_step": checkpoint_step, "model_weights": weights,
        "direction_error_deg": ratio("angle_sum", "comparable_count"),
        "direction_valid_fraction": ratio("valid_count", "region_count"),
        "direction_missing_fraction": ratio("missing_count", "valid_count"),
        "mean_sample_stft_loss": sum(r["stft_loss"] for r in rows) / len(rows),
        "mean_sample_spatial_cov_loss": sum(r["spatial_cov_loss"] for r in rows) / len(rows),
        "reference_hash_matches": sum(r["reference_hash_match"] is True for r in rows) if reference_hashes is not None else None,
        "region_counts": totals,
    }
    with (output_dir / "samples.jsonl").open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, allow_nan=False) + "\n")
    columns = ["sample_id", "audio_sha256", "direction_error_deg", "direction_valid_fraction",
               "direction_missing_fraction", "comparable_count", "valid_count", "region_count",
               "missing_count", "stft_loss", "spatial_cov_loss", "reference_hash_match",
               "original_audio", "reconstruction_audio"]
    columns += ["diffuseness_abs_error", "diffuseness_original_mean", "diffuseness_reconstruction_mean",
                "diffuseness_comparable_regions"]
    for pair in ("w_y", "w_z", "w_x", "y_z", "y_x", "z_x"):
        columns += [f"coherence_{pair}_abs_error", f"coherence_{pair}_regions"]
    columns += [f"virtual_mic_{name}_mrstft" for name in ("pos_x", "neg_x", "pos_y", "neg_y", "pos_z", "neg_z")]
    with (output_dir / "samples.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Path to the best saved Lightning checkpoint")
    parser.add_argument("--validation-config", required=True, help="The dataset config used for validation")
    parser.add_argument("--output-dir", required=True, help="New directory for results and FOA WAVs")
    parser.add_argument("--model-config", help="Model config if not embedded in the checkpoint")
    parser.add_argument("--weights", choices=("auto", "ema", "online"), default="auto")
    parser.add_argument("--device", default="cpu", help="Model inference device, e.g. cpu or cuda")
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--max-samples", type=int, help="Optional quick-test limit")
    parser.add_argument("--reference-records", help="Training validation JSONL file to check audio hashes")
    args = parser.parse_args()
    if args.num_workers < 1:
        parser.error("--num-workers must be at least 1 for this dataset loader")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive")
    dataset_config = json.loads(Path(args.validation_config).read_text())
    if dataset_config.get("dataset_type") != "audio_dir" or dataset_config.get("validation_seed") is None:
        parser.error("Use an audio_dir validation config with validation_seed for reproducible replay")
    from stable_audio_tools.data.dataset import create_dataloader_from_config
    model, config, step, weights = load_checkpoint(args.checkpoint, args.model_config, args.weights)
    loader = create_dataloader_from_config(dataset_config, batch_size=1, num_workers=args.num_workers,
        sample_rate=config["sample_rate"], sample_size=config["sample_size"], audio_channels=4, shuffle=False)
    summary = evaluate(model, config, loader, args.output_dir, device=args.device, checkpoint_step=step,
                       weights=weights, reference_hashes=read_reference_hashes(args.reference_records),
                       max_samples=args.max_samples)
    output = Path(args.output_dir)
    (output / "model_config.json").write_text(json.dumps(config, indent=2) + "\n")
    (output / "validation_config.json").write_text(json.dumps(dataset_config, indent=2) + "\n")
    (output / "evaluation_source.json").write_text(json.dumps({
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "validation_config": str(Path(args.validation_config).resolve()),
        "reference_records": str(Path(args.reference_records).resolve()) if args.reference_records else None,
        "device": args.device, "weights": weights,
    }, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Results saved to {output.resolve()}")


if __name__ == "__main__":
    main()
