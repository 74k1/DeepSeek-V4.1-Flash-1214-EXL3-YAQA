# DSQ — DeepSeek-V4.1-Flash-1214 EXL3-YAQA Build & Serving Control
#
# Usage:
#   make help                  List targets
#   make check                 Syntax checks and local test suite
#   make status                Query Vast.ai instances, balance, and HF telemetry
#   make up WORKER=u@ip        One-click prepare & launch on 2x DGX Sparks
#   make down                  Stop & remove containers on both Sparks
#   make serve-setup RANK=0    Fetch weights and pack 1214 Engram on one Spark
#   make serve-rank0           Start head (rank 0) container via Docker
#   make serve-rank1           Start worker (rank 1) container via Docker
#   make smoke                 Run OpenAI API + 391 completion canary

.POSIX:
.SUFFIXES:

PYTHON   ?= python3
RANK     ?= 0
API_URL  ?= http://127.0.0.1:8888
MODEL_ID ?= DeepSeek-V4.1-Flash-1214
CONFIG   ?= serve/spark.env

.PHONY: help check lint test status instances balance push-pipeline \
        up down serve-setup serve-rank0 serve-rank1 serve-check-aot smoke

help:
	@printf '%s\n' \
	  'Targets:' \
	  '  check            Run shell/python syntax checks and local unit tests' \
	  '  lint             Run bash -n and py_compile across all scripts' \
	  '  test             Run local test suite (includes upstream exllamav3 patch check)' \
	  '  status           Show Vast.ai instances, credit balance, and HF status.json' \
	  '  instances        List active Vast.ai contracts' \
	  '  balance          Show Vast.ai account credit balance' \
	  '  push-pipeline    Upload scripts/, patches/, recipe/, tests/ to your HF staging repo' \
	  '  up               One-click two-Spark prepare & start (set WORKER=user@spark2)' \
	  '  down             Stop containers and archive logs on both Sparks' \
	  '  serve-setup      Download stock pack & pack 1214 Engram on one node (RANK=0|1)' \
	  '  serve-rank0      Launch head (rank 0) TensorFold Zig container' \
	  '  serve-rank1      Launch worker (rank 1) TensorFold Zig container' \
	  '  serve-check-aot  Verify AOT Triton coverage before boot (set RANK=0 or RANK=1)' \
	  '  smoke            Verify /v1/models and deterministic 17*23 == 391 canary'

lint:
	@bash -n start.sh stop.sh scripts/*.sh serve/*.sh
	@$(PYTHON) -m py_compile scripts/*.py patches/*.py tests/*.py
	@printf 'lint: ok\n'

test:
	@$(PYTHON) tests/test_local_pipeline.py

check: lint test

instances:
	@$(PYTHON) scripts/vast_ctl.py instances

balance:
	@$(PYTHON) scripts/vast_ctl.py balance

status:
	@$(PYTHON) scripts/vast_ctl.py instances
	@$(PYTHON) scripts/vast_ctl.py balance
	@$(PYTHON) scripts/vast_ctl.py hf-status

push-pipeline: check
	@$(PYTHON) scripts/vast_ctl.py push-pipeline

up:
	@CONFIG="$(CONFIG)" ./start.sh

down:
	@CONFIG="$(CONFIG)" ./stop.sh

serve-setup:
	@CONFIG="$(CONFIG)" ./serve/setup_spark.sh --rank "$(RANK)"

serve-rank0:
	@CONFIG="$(CONFIG)" ./serve/run_rank.sh 0

serve-rank1:
	@CONFIG="$(CONFIG)" ./serve/run_rank.sh 1

serve-check-aot:
	@CONFIG="$(CONFIG)" ./serve/run_rank.sh "$(RANK)" --check-aot

smoke:
	@./serve/smoke_test.sh "$(API_URL)" "$(MODEL_ID)"
