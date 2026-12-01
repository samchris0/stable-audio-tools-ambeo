"""Per-example directional validation records, independent of the logger backend."""
import hashlib
import json
import math
from pathlib import Path

import torch


def audio_fingerprint(audio):
    """Hash the exact float32, channel-first audio presented to the metric."""
    array = audio.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _json_value(value):
    if isinstance(value, torch.Tensor):
        return _json_value(value.detach().cpu().tolist())
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        return _json_value(value.item())
    return str(value)


def directional_record(audio, metadata, counts, *, step, epoch, validation_id, batch_idx, sample_idx):
    """Build a JSON-safe row. Undefined ratios are represented by null."""
    metadata = metadata if isinstance(metadata, dict) else {}
    values = {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in counts.items()}
    def ratio(numerator, denominator):
        return values[numerator] / values[denominator] if values[denominator] else None

    return _json_value({
        "global_step": step, "epoch": epoch, "validation_id": validation_id,
        "batch_index": batch_idx, "sample_index": sample_idx,
        "sample_id": metadata.get("path", metadata.get("__key__")),
        "audio_sha256": audio_fingerprint(audio),
        "metadata": {k: metadata[k] for k in (
            "path", "relpath", "__key__", "__url__", "timestamps", "seconds_start",
            "seconds_total", "sample_rate", "mix_sources") if k in metadata},
        "direction_error_deg": ratio("angle_sum", "comparable_count"),
        "direction_valid_fraction": ratio("valid_count", "region_count"),
        "direction_missing_fraction": ratio("missing_count", "valid_count"),
        **values,
    })


def append_directional_records(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, allow_nan=False) + "\n")
