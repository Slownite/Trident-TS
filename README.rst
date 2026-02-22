==========
trident-ts
==========

*Multimodal State-Space Foundation Model for Climate & Energy*

.. image:: [https://img.shields.io/badge/Architecture-V--M--D-blue](https://img.shields.io/badge/Architecture-V--M--D-blue)
.. image:: [https://img.shields.io/badge/Framework-PyTorch_Lightning-792ee5](https://img.shields.io/badge/Framework-PyTorch_Lightning-792ee5)
.. image:: [https://img.shields.io/badge/Backbone-Mamba_SSM-black](https://img.shields.io/badge/Backbone-Mamba_SSM-black)
.. image:: [https://img.shields.io/badge/Data-WeatherBench2-green](https://img.shields.io/badge/Data-WeatherBench2-green)

Overview
========

**trident-ts** is a multimodal world model designed for high-fidelity climate forecasting and energy risk assessment. By implementing a **V-M-D (Vision-Memory-Decoder)** architecture, the system fuses static spatial semantics with high-frequency temporal dynamics to predict atmospheric states with calibrated uncertainty.

The project acts as a **Neural Surrogate** for traditional Numerical Weather Prediction (NWP), offering a 100x speedup in inference latency by replacing physics-based simulations with learned dynamics.

Architecture: The Three Pillars
==============================

The system modularizes intelligence into three distinct state-space components:

1. **Vision (V)**: A Dual-Stream Perception backbone. It extracts spatial features via a frozen **DINOv2** ViT and temporal "echoes" from numerical weather data using an **Echo State Network (ESN)** reservoir.
2. **Memory (M)**: A **Mamba (Selective State Space Model)** dynamics engine. It predicts future latent transitions with linear $O(N)$ scaling, enabling efficient long-horizon sequences that outperform the quadratic cost of Transformers.
3. **Decoder (D)**: A probabilistic **Quantile Head**. It generates P25, P50, and P75 forecasts, enabling risk-aware decision-making for energy grid stability.



.. mermaid::

    graph TD
        subgraph Pillar_V [Multimodal Perception]
            A[Satellite/Grid Imagery] --> B(DINOv2 Frozen)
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
            H --> I[P25/P50/P75 Forecasts]
        end

Technical Highlights
====================

* **Linear-Time Inference**: Mamba allows modeling months of weather history with linear memory growth.
* **Non-Saturating Perception**: The ESN reservoir captures high-frequency "jitters" in pressure and wind that standard Vision Transformers smooth out.
* **Probabilistic Physics**: Built-in Pinball Loss ensures forecasts include asymmetric confidence intervals, critical for predicting extreme weather events.
* **Cloud-Native Streaming**: Native integration with **WeatherBench 2** via Xarray and Zarr for direct streaming from Google Cloud Storage.

Installation & Usage
====================

trident-ts uses **Nix** and **uv** to manage complex CUDA kernels and climate data dependencies.

.. code-block:: bash

    # 1. Environment Setup
    just install-nix
    just setup-gpu  # Or 'just dev-install' for CPU

    # 2. Prepare Data Statistics (Required for ESN stability)
    just prepare-stats config=configs/config_cpu.yaml

    # 3. Training
    # Use --debug for a 1-batch CPU smoke test
    trident-ts train --config configs/config_cpu.yaml --debug

License
=======

This project is licensed under the MIT License.
