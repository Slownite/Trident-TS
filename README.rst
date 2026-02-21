==========
trident-ts
==========

*Multimodal State-Space Foundation Model for Energy Forecasting*

.. image:: https://img.shields.io/badge/Architecture-V--M--D-blue
.. image:: https://img.shields.io/badge/Framework-PyTorch_Lightning-792ee5
.. image:: https://img.shields.io/badge/Backbone-Mamba_SSM-black
.. image:: https://img.shields.io/badge/Environment-Nix-7ebd26

Overview
========

**trident-ts** is a high-performance foundation model implementation designed for critical decision-making in energy infrastructure. By re-architecting the V-M-D (Vision-Memory-Decoder) pattern, this system fuses high-frequency atmospheric signals with spatial satellite imagery to predict future grid loads with calibrated uncertainty.

The system modularizes intelligence into three distinct state-space pillars:

* **Vision (V)**: A dual-stream perception backbone. It extracts spatial features via a frozen **DINOv2** neck and temporal "echoes" from numerical weather data using an **Echo State Network (ESN)** reservoir.
* **Memory (M)**: A **Mamba (Selective State Space Model)** dynamics engine. It predicts future latent transitions with linear scaling complexity, enabling efficient long-horizon imagination.
* **Decoder (D)**: A probabilistic **Quantile Head**. Instead of pixel reconstruction, it generates P10, P50, and P90 forecasts to enable risk-aware decision-making.

Architecture
============



.. mermaid::

    graph TD
        subgraph Pillar_V [Multimodal Perception]
            A[Satellite Imagery] --> B(DINOv2 Frozen)
            C[Weather Time-Series] --> D(Echo State Network)
            B --> E{Late Fusion}
            D --> E
        end

        subgraph Pillar_M [Dynamics Engine]
            E --> F(Mamba SSM Block)
            F --> G[Latent State Prediction]
        end

        subgraph Pillar_D [Probabilistic Forecaster]
            G --> H(Quantile MLP Head)
            H --> I[P10/P50/P90 Forecasts]
        end

Project Structure
=================

::

    .
    ├── Justfile           # Task runner for setup, train, and ONNX export
    ├── flake.nix          # Pinned NixOS environment for reproducibility
    ├── pyproject.toml     # Build metadata and Mamba/SSM dependencies
    ├── configs/           # YAML hyperparameters (Energy-Heavy, Energy-Sprint)
    └── src/
        └── trident_ts/
            ├── pillars/   # ESN, Mamba, and Quantile neural modules
            ├── system.py  # LightningModule (Pinball/Quantile Loss)
            └── cli.py     # Click-based CLI for training and ONNX benchmarking

Installation
============

**trident-ts** requires a hermetic environment to manage the specific CUDA kernels required by Mamba.

Local Development
-----------------

.. code-block:: bash

    # Enter Nix shell (handles CUDA/C++ toolchains)
    nix develop --impure

    # Initialize venv and install package in editable mode
    just dev-install

Production & GPU Setup
----------------------

.. code-block:: bash

    # 1. Install Determinate Nix
    just install-nix

    # 2. Map drivers and install GPU/Mamba dependencies
    just setup-gpu

Usage
=====

The system utilizes a YAML-driven CLI designed for reproducible experiments.

Training
--------

.. code-block:: bash

    # Train the Foundation Model on Energy/Weather data
    just train configs/energy_sprint.yaml gpu

Production Export & Benchmarking
--------------------------------

To satisfy real-time deployment requirements, the model supports optimized inference paths.

.. code-block:: bash

    # Export to ONNX for production API usage
    just export-onnx checkpoints/model.ckpt

    # Benchmark Mamba latency vs Transformer baselines
    just benchmark model.onnx

License
=======

This project is licensed under the MIT License.
