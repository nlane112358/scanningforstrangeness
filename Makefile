.DEFAULT_GOAL := help

PYTHON ?= python3
DOCKER ?= docker

DATA_DIR ?= $(CURDIR)
ROOT_FILE ?= events.root
SHARDS_DIR ?= shards
CHECKPOINT_PATH ?= checkpoints/checkpoint.pt
LOSS_LOG_PATH ?= loss.tsv

IMAGE_PROCESS ?= sfs-process
IMAGE_TRAIN ?= sfs-train
IMAGE_TRAIN_CPU ?= sfs-train-cpu
IMAGE_TEST ?= sfs-test

DOCKER_BUILD_ARGS ?=
DOCKER_SHM_FLAGS ?= --ipc=host
DOCKER_GPU_FLAGS ?= --gpus all
PROCESS_ENV ?=
TRAIN_ENV ?=

PY_FILES := config.py dataset.py model.py process.py train.py \
	tests/_helpers.py tests/test_config.py tests/test_process.py \
	tests/test_dataset.py tests/test_model.py tests/test_train.py

.PHONY: help check test build build-process build-train build-train-cpu build-test \
	docker-test process train train-cpu clean

help:
	@echo "scanningforstrangeness targets:"
	@echo "  make check           Byte-compile all Python modules and tests"
	@echo "  make test            Run unittest suite locally (skips missing deps)"
	@echo "  make build           Build all Docker images"
	@echo "  make build-process   Build $(IMAGE_PROCESS) from Dockerfile.process"
	@echo "  make build-train     Build $(IMAGE_TRAIN) from Dockerfile.train (CUDA)"
	@echo "  make build-train-cpu Build $(IMAGE_TRAIN_CPU) from Dockerfile.train.cpu"
	@echo "  make build-test      Build $(IMAGE_TEST) from Dockerfile.test"
	@echo "  make docker-test     Build and run the full test suite in $(IMAGE_TEST)"
	@echo "  make process         Run process.py in $(IMAGE_PROCESS) (DATA_DIR=$(DATA_DIR))"
	@echo "  make train           Run train.py on GPU in $(IMAGE_TRAIN)"
	@echo "  make train-cpu       Run train.py on CPU in $(IMAGE_TRAIN_CPU)"
	@echo "  make clean           Remove __pycache__ and *.py[cod] files"
	@echo ""
	@echo "Common overrides: DATA_DIR, ROOT_FILE, SHARDS_DIR, CHECKPOINT_PATH,"
	@echo "  LOSS_LOG_PATH, DOCKER_BUILD_ARGS, PROCESS_ENV, TRAIN_ENV"

check:
	$(PYTHON) -m py_compile $(PY_FILES)

test:
	$(PYTHON) -m unittest discover -s tests -v

build: build-process build-train build-train-cpu build-test

build-process:
	$(DOCKER) build $(DOCKER_BUILD_ARGS) -f Dockerfile.process -t $(IMAGE_PROCESS) .

build-train:
	$(DOCKER) build $(DOCKER_BUILD_ARGS) -f Dockerfile.train -t $(IMAGE_TRAIN) .

build-train-cpu:
	$(DOCKER) build $(DOCKER_BUILD_ARGS) -f Dockerfile.train.cpu -t $(IMAGE_TRAIN_CPU) .

build-test:
	$(DOCKER) build $(DOCKER_BUILD_ARGS) -f Dockerfile.test -t $(IMAGE_TEST) .

docker-test: build-test
	$(DOCKER) run --rm $(IMAGE_TEST)

process:
	$(DOCKER) run --rm -v "$(DATA_DIR):/data" \
		-e ROOT_FILE="/data/$(ROOT_FILE)" \
		-e SHARDS_DIR="/data/$(SHARDS_DIR)" \
		$(PROCESS_ENV) $(IMAGE_PROCESS)

train:
	$(DOCKER) run --rm $(DOCKER_GPU_FLAGS) $(DOCKER_SHM_FLAGS) -v "$(DATA_DIR):/data" \
		-e SHARDS_DIR="/data/$(SHARDS_DIR)" \
		-e CHECKPOINT_PATH="/data/$(CHECKPOINT_PATH)" \
		-e LOSS_LOG_PATH="/data/$(LOSS_LOG_PATH)" \
		$(TRAIN_ENV) $(IMAGE_TRAIN)

train-cpu:
	$(DOCKER) run --rm $(DOCKER_SHM_FLAGS) -v "$(DATA_DIR):/data" \
		-e SHARDS_DIR="/data/$(SHARDS_DIR)" \
		-e CHECKPOINT_PATH="/data/$(CHECKPOINT_PATH)" \
		-e LOSS_LOG_PATH="/data/$(LOSS_LOG_PATH)" \
		$(TRAIN_ENV) $(IMAGE_TRAIN_CPU)

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -type f \( -name "*.pyc" -o -name "*.pyo" -o -name "*.pyd" \) -delete
