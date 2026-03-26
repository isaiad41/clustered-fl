# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

---

## 🔄 AUTO-RECOVERY: Read This First Every Session

**IMPORTANT**: This is an ongoing research project with session continuity. At the start of EVERY conversation:

1. **Read project state**: `/Users/marenwen/FL/.claude/PROJECT_STATE.md`
2. **Check current session**: Look at the "Current Session" section to understand what we're working on
3. **Review active decisions**: Know what's already been decided
4. **Continue from last checkpoint**: Pick up where the previous session left off

**Quick recovery command** (if user doesn't specify):
- If PROJECT_STATE.md shows "Planning" phase → Continue with implementation
- If PROJECT_STATE.md shows "Implementation" phase → Continue coding
- If PROJECT_STATE.md shows "Experiments" phase → Run experiments and analyze

**Additional context files** (read if needed):
- `.claude/SESSIONS.md` - Session index and history
- `.claude/plans/*.md` - Detailed implementation plans
- `.claude/sessions/session-*.md` - Detailed session logs

---

## Project Overview

This is **FederatedScope** (v0.3.0), a comprehensive federated learning platform built on an event-driven architecture. The codebase is located in `clustered-fl/` and enables both standalone simulation and distributed FL courses across diverse applications (CV, NLP, Graph Learning, etc.).

**Current Research Focus**: Integrating Private Evolution (PE)-based aggregation with Mutual Assessment (MA) for robust Non-IID Federated Learning. See PROJECT_STATE.md for current progress.

## Development Commands

### Installation

```bash
cd clustered-fl

# Developer installation with pre-commit hooks
pip install -e .[dev]
pre-commit install

# For application support (graph FL, NLP, etc.)
bash environment/extra_dependencies_torch1.10-application.sh
```

### Running FL Tasks

```bash
# Standalone mode (simulation)
python federatedscope/main.py --cfg scripts/example_configs/femnist.yaml

# Override config values
python federatedscope/main.py --cfg scripts/example_configs/femnist.yaml \
    federate.total_round_num 50 dataloader.batch_size 128

# Distributed mode - Generate toy data first
python scripts/distributed_scripts/gen_data.py

# Start server (run this first)
python federatedscope/main.py --cfg scripts/distributed_scripts/distributed_configs/distributed_server.yaml \
    data.file_path toy_data/server_data \
    distribute.server_host 127.0.0.1 \
    distribute.server_port 50051

# Start client (in separate terminal)
python federatedscope/main.py --cfg scripts/distributed_scripts/distributed_configs/distributed_client_1.yaml \
    data.file_path toy_data/client_1_data \
    distribute.server_host 127.0.0.1 \
    distribute.server_port 50051 \
    distribute.client_host 127.0.0.1 \
    distribute.client_port 50052
```

### Testing

```bash
# Run all tests
python tests/run.py

# Run specific test pattern
python tests/run.py --pattern "test_femnist*.py"

# List available tests
python tests/run.py --list_tests
```

### Code Quality

```bash
# Pre-commit checks run automatically on commit
# To run manually on all files:
pre-commit run --all-files

# Format code with yapf
yapf -i path/to/file.py

# Lint with flake8
flake8 path/to/file.py
```

### Documentation

```bash
cd doc
pip install -r requirements.txt
make html
# Output in doc/_build/html/
```

## High-Level Architecture

### Event-Driven Message Passing System

FederatedScope uses a **message queue-based architecture** where all server-client interactions occur through message passing:

- **Message** (`federatedscope/core/message.py`): Core abstraction containing `msg_type`, `sender`, `receiver`, `state` (round), `content`, `timestamp`
- **Communication Managers** (`federatedscope/core/communication.py`):
  - `StandaloneCommManager`: Shared `deque` for local simulation
  - `StandaloneDDPCommManager`: Multi-GPU with PyTorch DDP
  - `gRPCCommManager`: Distributed mode with gRPC server/client

### Worker Architecture (Server & Client)

Workers implement a **message handler registration pattern**:

```
Worker (base_worker.py)
├── BaseServer → Server
└── BaseClient → Client
```

Each worker:
- Maintains a `msg_handlers` dict mapping message types to callback functions
- Holds a `Monitor` for tracking metrics
- Processes messages through registered handlers in message processing loops

**Server** (`federatedscope/core/workers/server.py`):
- Orchestrates FL rounds via `check_and_move_on()`
- Buffers client updates in `msg_buffer['train']` indexed by round
- Aggregates using `aggregator.aggregate()` when sufficient updates received
- Handles client sampling via `sampler.sample()`
- Triggers periodic evaluation and early stopping

**Client** (`federatedscope/core/workers/client.py`):
- Receives global model from server
- Trains locally via `trainer.train()`
- Sends model updates back to server
- Optionally uses secret sharing for secure aggregation

### Trainers, Aggregators & Monitors

**Trainers** (`federatedscope/core/trainers/`):
- `BaseTrainer`: Abstract base with `train()`, `evaluate()`, `update()`, `get_model_para()`
- `Context` / `LifecycleDict`: Manages trainer state with automatic lifecycle management (BATCH, EPOCH, ROUTINE scopes)
- Hook system allows injecting custom logic at training lifecycle points
- Algorithm-specific trainers extend base: `trainer_Ditto.py`, `trainer_FedEM.py`, `trainer_fedprox.py`

**Aggregators** (`federatedscope/core/aggregators/`):
- `ClientsAvgAggregator`: Standard FedAvg (weighted by sample count)
- `OnlineClientsAvgAggregator`: Incremental aggregation during round
- Robust variants: `KrumAggregator`, `MedianAggregator`, `TrimmedMeanAggregator`, `BulyanAggregator`
- `AsyncClientsAvgAggregator`: For asynchronous FL
- `ClusteredAggregator`: For clustered FL scenarios

**Monitors** (`federatedscope/core/monitors/`):
- Tracks: model size, FLOPs, bandwidth, convergence rounds
- `EarlyStopper`: Detects convergence via patience on validation metric
- Supports Weights & Biases logging

### FedRunner Orchestration

`fed_runner.py` provides the main execution engine:

**StandaloneRunner** (simulation):
1. `_set_up()`: Creates server + all clients locally with shared comm queue
2. `run()`: Calls `join_in()` on clients, then executes message simulation loop
3. Message processing: Server messages go to priority queue (by timestamp), client messages handled directly

**DistributedRunner** (distributed):
- Server listens on configured host:port via gRPC
- Each client connects to server address
- Both run event loops processing incoming messages

### Configuration System

Hierarchical configuration via YACS (`federatedscope/core/configs/`):
- `cfg_fl_setting.py`: Federate settings (mode, rounds, client sampling)
- `cfg_model.py`: Model architecture
- `cfg_data.py`: Dataset configuration
- `cfg_training.py`: Training hyperparameters
- `cfg_evaluation.py`: Evaluation settings
- `cfg_aggregator.py`: Aggregation strategy
- Algorithm-specific: `cfg_attack.py`, `cfg_differential_privacy.py`, `cfg_hpo.py`

Config can be overridden via:
- YAML files: `--cfg path/to/config.yaml`
- CLI arguments: `federate.total_round_num 100`
- Client-specific configs: `--client_cfg_file path/to/client_configs.yaml`

### Builder Pattern for Component Creation

Factory functions in `federatedscope/core/auxiliaries/`:
- `trainer_builder.py`: `get_trainer()` creates trainers from config
- `aggregator_builder.py`: `get_aggregator()` creates aggregators
- `model_builder.py`: `get_model()` creates models
- `sampler_builder.py`: `get_sampler()` creates samplers
- `worker_builder.py`: `get_server_cls()`, `get_client_cls()` for custom worker classes

This enables pluggable component architecture.

## Key Execution Flow

1. **Entry Point** (`federatedscope/main.py`):
   - Parse config from CLI/YAML
   - Load data via `get_data()` (may modify config based on dataset)
   - Get runner via `get_runner()`
   - Call `runner.run()`

2. **Runner Setup**:
   - Instantiate server and clients
   - Create trainers, aggregators, samplers from config
   - Initialize communication managers

3. **FL Round Loop** (server-side):
   - Sample clients via `sampler.sample()`
   - Broadcast global model
   - Collect client updates in `msg_buffer`
   - When sufficient updates received, call `aggregator.aggregate()`
   - Update global model
   - Periodic evaluation
   - Check early stopping

4. **Client Training** (client-side):
   - Receive global model
   - Call `trainer.train()` for local epochs
   - Extract model parameters
   - Send update to server

## Important Design Patterns

1. **Message Handler Registration**: Workers register callbacks for each message type
2. **Round-Indexed Message Buffering**: Server buffers messages by training round for synchronization
3. **Configuration-Driven Behavior**: All components parameterized via hierarchical config
4. **Builder/Factory Pattern**: Builders create components from config strings
5. **Hook System**: Trainers support lifecycle hooks for custom logic injection
6. **Context Management**: Training state managed via `Context` with automatic variable lifecycle

## Application-Specific Modules

- `federatedscope/cv/`: Computer vision (ConvNet, ResNet models)
- `federatedscope/nlp/`: NLP (LSTM, Transformer models)
- `federatedscope/gfl/`: Graph federated learning (GNN models)
- `federatedscope/autotune/`: Hyperparameter optimization (FedEx, PFedHPO)
- `federatedscope/attack/`: Privacy attacks and backdoor attacks
- `federatedscope/cl/`: Contrastive learning in FL
- `federatedscope/vertical_fl/`: Vertical federated learning

## Extending the Platform

### Adding a New FL Algorithm

1. Create custom trainer in `federatedscope/core/trainers/trainer_yourmethod.py`
2. Register in `trainer_builder.py`
3. Add config options in appropriate `cfg_*.py` file
4. (Optional) Create custom server/client in `federatedscope/core/workers/`

### Adding a New Model Architecture

1. Implement model in appropriate domain module (e.g., `federatedscope/cv/model/`)
2. Register in `model_builder.py` with key name
3. Use via config: `model.type: your_model_name`

### Adding a New Dataset

1. Implement data loading following FederatedScope data format
2. Register in `data_builder.py`
3. Use via config: `data.type: your_dataset_name`

## Benchmarks

The `benchmark/` directory contains:
- `FedHPOBench/`: Benchmark for federated hyperparameter optimization
- `pFL-Bench/`: Benchmark for personalized FL (10+ datasets, 20+ baselines)
- `B-FHTL/`: Benchmark for federated hetero-task learning

## Scripts Directory

`scripts/` contains reproduction scripts organized by experiment type:
- `example_configs/`: Basic configuration files for common tasks
- `distributed_scripts/`: Distributed mode examples
- `personalization_exp_scripts/`: Ditto, pFedMe, FedEM, FedBN
- `optimization_exp_scripts/`: FedOpt, FedProx
- `attack_exp_scripts/`: Privacy and backdoor attacks
- `dp_exp_scripts/`: Differential privacy experiments
- `clustered_configs/`: Clustered FL configurations

Each script typically runs via: `bash scripts/<category>/run_<experiment>.sh`
