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

clean:
	rm -rf data/*.pkl data/*.csv __pycache__ tests/__pycache__ ckernels/conv.so
