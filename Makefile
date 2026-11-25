.PHONY: test experiment bench-clean bench-blocking bench-threads bench-procs

PYTHON ?= python3

test:
	$(PYTHON) -m unittest discover -s async_inference_bench/tests -v

experiment:
	$(PYTHON) -m async_inference_bench.experiments --concurrency 24 --requests 48 --output-tokens 16 --cpu-work-units 150000

bench-clean:
	$(PYTHON) -m async_inference_bench.experiments --modes async_clean --concurrency 32 --requests 64

bench-blocking:
	$(PYTHON) -m async_inference_bench.experiments --modes blocking_loop --concurrency 32 --requests 64

bench-threads:
	$(PYTHON) -m async_inference_bench.experiments --modes thread_pool --concurrency 32 --requests 64

bench-procs:
	$(PYTHON) -m async_inference_bench.experiments --modes process_pool --concurrency 32 --requests 64
