# FOA directional validation

The FOA baseline configs enable `training.eval_loss_configs.directional`. Validation
logs `val/direction_error_deg` (mean angle over comparable regions),
`val/direction_valid_fraction` (fraction of original regions with a usable
direction), and `val/direction_missing_fraction` (fraction of valid original
regions without a usable reconstructed direction). An empty denominator produces
NaN. Fractions and angles are aggregated by region across validation batches.

Evaluation runs on CPU, one clip at a time, using the aligned original and
reconstruction. It increases validation time but does not add the directional
STFT allocations to GPU memory. It compares estimated dominant directions, not
ground-truth source positions. Confirm ACN/SN3D conventions and validate the
estimator on representative data. Interpret the angle together with both fractions.

Each validation pass also writes one JSONL row per clip under
`<trainer log directory>/directional_validation/` (or the trainer's default root
directory if there is no logger). `records_dir` in the `directional` config can
override that directory. Each rank and validation pass gets a separate file; the
filename includes the training step. Rows contain the step, epoch, source path or
WebDataset key when available, available crop timestamps and mixture details,
the three per-clip metrics, and their region counts. Undefined values are JSON
`null`. Validation step numbers do not imply a checkpoint was saved at that step.

Each row also includes the following per-sample CPU diagnostics:

* `diffuseness_abs_error`, original and reconstruction mean diffuseness, and
  `diffuseness_comparable_regions`. These use the same clamped intensity/energy
  estimator as `foa_report`; regions where either signal's energy is at or below
  the directional `min_energy` threshold are excluded. Results are `null` if
  none remain. This is an uncalibrated estimator, not a perceptual measurement.
* `coherence_<pair>_abs_error` and `coherence_<pair>_regions` for the six pairs
  W-Y, W-Z, W-X, Y-Z, Y-X and Z-X. These are mean absolute errors in the real
  normalized covariance, using the directional extractor's band and pooling
  settings. Regions are included when both original channel energies exceed
  `min_energy`; a reconstruction with zero energy is not masked out. Undefined
  pairs are `null`. These values are diagnostics, not a measure of phase alone.
* `virtual_mic_<direction>_mrstft` for ±X, ±Y, ±Z. Each is evaluated separately
  using the training spectral config and the default virtual microphone pattern.
  Separate scores need not average to the jointly reduced training loss; they
  share its limitations as a measure of perceived spatial quality.

The six microphone STFT evaluations add CPU work at each validation pass. These
new fields are saved locally per sample and are not uploaded to W&B. The offline
evaluator includes the same fields in `samples.csv` and `samples.jsonl`.

`audio_sha256` identifies the exact trimmed float32 audio evaluated, including
mixing, cropping, normalization, and augmentation. Match hashes to compare the
same input across passes; a path alone does not identify a crop or mixture. The
FOA validation config uses a seed for repeatable per-item randomization, but
changes to data, dataset ordering, preprocessing or config can still change the
audio. Hashes identify inputs but do not provide enough information to recreate
them on their own. Missing metadata is left absent rather than inventing an ID.

Optional settings can be passed in the model configuration, for example:

```json
"directional": {
  "extractor": {"n_bands": 24, "pool_frames": 32},
  "thresholds": {
    "min_energy": 1e-8,
    "min_directionality": 0.1,
    "min_reconstructed_directionality": 0.1
  }
}
```

Thresholds are exploratory, not calibrated; energy depends on signal level and
extractor settings. Remove `directional` to disable this evaluation. The trainer
already logs `memory/peak_allocated_gib` and `memory/peak_reserved_gib` on CUDA:
each is reset at the start of a training step and measured after the optimizer
step. Reserved memory includes PyTorch's caching allocator; neither metric covers
validation nor all GPU memory used by other processes. CPU and non-CUDA devices
do not log these CUDA metrics.

## Save and inspect validation reconstructions

From the repository root, activate the training environment and run:

```bash
python evaluate_foa.py \
  --checkpoint /path/to/best-checkpoint.ckpt \
  --validation-config stable_audio_tools/configs/dataset_configs/foa_validation_config.json \
  --output-dir /path/to/new-evaluation-directory \
  --device cuda
```

Choose the best checkpoint using the training run's monitored validation metric;
the evaluator does not select it automatically. The output directory must not
already exist. Use `--device cpu` when CUDA is unavailable, and `--max-samples 3`
for a quick check. The validation dataset paths must be accessible on this machine.
The evaluator uses a batch size of one to limit memory.

The tool loads the model config embedded in a Lightning checkpoint; provide
`--model-config /path/to/model.json` if it is missing. It uses EMA weights when
available, matching validation; `--weights online` or `--weights ema` selects
explicitly. Model weights are checked strictly to avoid partial loading.

The output contains `audio/` with original and reconstructed four-channel
32-bit float WAV pairs, `samples.csv` for sorting, `samples.jsonl` with metadata,
`summary.json`, and copies of both configurations. Summary directional metrics
weight time–frequency regions; spectral and spatial losses are averaged over
clips. These are ACN/SN3D FOA files, not binaural headphone renders: use an
FOA-aware player or decoder. Both WAVs retain their levels; a player may clip
samples outside its supported range.

To check a previous validation pass, add `--reference-records
/path/to/validation-file.jsonl`. Each CSV row reports whether its input hash
appears in that file, and the summary reports the number of matches. A match
verifies the evaluated original audio, not the checkpoint or reconstruction.
Dataset/config/code changes may produce different inputs; the validation seed
alone is not a guarantee. The evaluator accepts seeded `audio_dir` datasets and
honors their sampler and `drop_last` settings. Results are local and are not
automatically uploaded to W&B.
