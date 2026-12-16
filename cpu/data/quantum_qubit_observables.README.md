# quantum_qubit_observables.parquet, quantum_edge_observables.parquet

Source: Kingston-156Q dataset, JzAfridi, Hugging Face, CC-BY-4.0.
https://huggingface.co/datasets/JzAfridi/Kingston-156Q

Per-qubit (156 elements, 37,440 rows) and per-coupler (176 elements, 42,240 rows)
observables for the same 240 circuits as `quantum_circuits.parquet`.

Used by `exp_qubit_selection.py`. The target is the gap between the noisy
observable and its exact noiseless value (`|z_noisy - z_ideal|` per qubit,
`|zz_noisy - zz_ideal|` per coupler). Predictors are device properties available
before running the circuit: published calibration (T1, readout error, CZ error,
CZ length) and live probe results (`live_cluster_k`, `live_cluster_w_uv`).

Included so the analysis runs offline. Attribution required by the licence.
