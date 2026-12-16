# gpu_kernelbench_v3.csv

Source: KernelBench-v3 agent runs, Infatoshi, Hugging Face, Apache-2.0.
https://huggingface.co/datasets/Infatoshi/kernelbench-v3-runs  (results.csv)

2071 evaluations of LLM-generated GPU kernels: 15 frontier models x 60
KernelBench problems x {RTX 3090, H100, B200}. Fields used by
`exp_gpu_kernels.py`: gpu, problem, model, correct, compiled, ref_ms (PyTorch
baseline), sol_ms (generated kernel), op_type.

Note: `op_type` is populated only for successful submissions — 1144 of 2071 rows
have it null and those rows are 100% incorrect. Failure rates therefore cannot
be broken down by kernel type.

Included so the analysis runs offline. Attribution required by the licence.
