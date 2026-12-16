# quantum_circuits.parquet

Source: Kingston-156Q dataset, JzAfridi, Hugging Face, CC-BY-4.0.
https://huggingface.co/datasets/JzAfridi/Kingston-156Q  (circuits.parquet)

216 non-probe circuits executed on IBM Heron r2 `ibm_kingston` in four batches
across an 85-minute window. Columns used here: depth, cz_count, sx_count,
transpiled_depth, noise_fold_r, twirled, family, batch_id, split, and the
target `mean_abs_z_err` (per-circuit error, 1024 shots per circuit).

Included so `exp_quantum.py` is runnable offline. Attribution required by the
licence; see the dataset card for the full description.
