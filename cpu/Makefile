export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

.PHONY: install test demo train rank active regret-sweep clean

install:
	pip install -r requirements.txt

test:
	python -m pytest -q tests

demo:
	python demo.py

train:
	python train.py --n-bench 200 --out data/model.pkl --data data/bench.csv

rank:
	python rank.py --model data/model.pkl --topk 20 --out data/ranked.csv

active:
	python active_loop.py --rounds 4 --init 40 --per-round 30

xnnpack-shim:
	./build_xnnpack_shim.sh

# The shim links libXNNPACK.so by path at build time, but the runtime loader
# still searches LD_LIBRARY_PATH. This target shows the export you need.
xnnpack-env:
	@echo 'export LD_LIBRARY_PATH=$$(dirname $$(grep -o "/[^ ]*libXNNPACK\.so[^ ]*" /dev/null 2>/dev/null || echo /root/projects/XNNPACK/build/local/libXNNPACK.so)):$$LD_LIBRARY_PATH'

# Label the pool without the XNNPACK shim (441 of 513 candidates remain).
train-noxnn:
	python train.py --n-bench 400 --skip-variant xnnpack --data data/bench.csv

train-counters:
	python train.py --n-bench 400 --counters --data data/bench.csv

verify:
	python verify_claims.py

contract-test:
	python -m pytest -q tests/test_features_contract.py

regret-sweep:
	python regret_sweep.py --model data/model.pkl


prod-install:
	pip install -r requirements-prod.txt

prod-test:
	python -m pytest -q tests/test_prod_smoke.py

prod-loop:
	python prod_loop.py --workloads 5 --budget 100 --workers 4 --rounds 3

prod-dispatch:
	python -c "from prod_dispatch import KernelDispatcher; d=KernelDispatcher(); print(len(d.table), 'workloads in dispatch table')"

# `clean` must NOT touch data/*.csv: those are the measured label sets, and
# some of them cannot be regenerated without the ARM64 box that produced them.
# Use clean-labels if you really mean it.
clean:
	rm -rf data/*.pkl __pycache__ tests/__pycache__ ckernels/conv.so ckernels/libxnnpack_conv.so

clean-labels:
	@echo "This deletes the measured label sets in data/."
	@echo "bench.csv and bench_arm64_400.csv came from the ARM64 box and cannot"
	@echo "be regenerated here. Ctrl-C within 5s to abort."
	@sleep 5
	rm -rf data/*.csv
