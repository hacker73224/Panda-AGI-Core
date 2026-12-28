# Panda AGI Core — Panda V8

An experimental 97.5-million-parameter Transformer
designed for local AI research on Apple Silicon.

## Project Mission

Make small-scale language model experimentation
accessible to independent developers and researchers
using consumer hardware.

## Features

- Independently initialized Transformer architecture
- Local knowledge distillation using Qwen
- Supervised fine-tuning
- Teacher-independent inference
- Arithmetic dataset generation
- Telugu tokenizer byte fallback
- Training checkpoints and recovery
- Local training dashboard
- Offline experimentation without paid APIs

## Architecture

| Component | Specification |
|---|---|
| Parameters | Approximately 97.5 million |
| Architecture | Dense Transformer |
| Framework | Apple MLX |
| Position encoding | RoPE |
| Normalization | RMSNorm |
| Activation | SwiGLU |
| Embeddings | Tied |
| Precision | Float32 |
| Tokenizer | SentencePiece |
| Default sequence length | 256 |

## Requirements

- Apple Silicon Mac
- Python 3.12
- Sufficient available memory and storage
- Local Qwen teacher model for data collection

## Installation

    git clone https://github.com/hacker73224/Panda-AGI-Core.git
    cd Panda-AGI-Core
    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    chmod +x panda

## Running Tests

    ./panda test

## Training Dashboard

    ./panda dashboard

Open http://127.0.0.1:8788

## Training Commands

    ./panda collect --target 1000
    ./panda pretrain --steps 100
    ./panda sft --steps 100
    ./panda benchmark
    ./panda chat

Training requires appropriate datasets and model
dependencies. Teacher weights are not distributed.

## Storage

Default storage location:

    ~/Panda-V8

Custom storage:

    export PANDA_V8_DRIVE="/path/to/storage"

## Validation

Six local data-processing unit tests passed.
Launcher syntax validation passed.

Clean installation, full GPU training and inference
verification remain in progress.

## Research Limitations

This is an experimental small language model.
It does not claim artificial general intelligence.

Generated responses may contain errors.
Voice, vision and autonomous computer control are
not implemented in this release.

## Roadmap

- Improved multilingual training
- Expanded evaluation benchmarks
- Memory optimization
- Reproducible training workflows
- Improved installation automation
- Community contributions

## Privacy

Personal datasets, private memories, trained
checkpoints and model weights are excluded from
the intended source distribution.

## Contributing

Bug reports, documentation improvements,
reproducibility reports and research suggestions
are welcome.

## Author

GitHub: https://github.com/hacker73224
