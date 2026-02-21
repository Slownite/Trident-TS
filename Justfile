set shell := ["bash", "-c"]

# Smart detection: Only use 'nix develop' if we aren't already in a Nix shell
nix_cmd := if env_var_or_default("IN_NIX_SHELL", "false") == "false" { "nix develop --impure --command " } else { "" }

# 1. Install Nix (Run this first on a fresh RunPod instance)
install-nix:
    curl --proto '=https' --tlsv1.2 -sSf -L https://install.determinate.systems/nix | sh -s -- install

# Initialize GPU Environment: Compiles Mamba kernels and ONNX runtimes in the cloud
setup-gpu:
    @echo "🔧 Mapping RunPod drivers..."
    sudo mkdir -p /run/opengl-driver/lib
    sudo find /usr/lib/x86_64-linux-gnu -name 'libcuda.so*' -exec ln -sf {} /run/opengl-driver/lib/ \;
    @echo "📦 Installing State-Space Model kernels and GPU dependencies..."
    {{nix_cmd}} bash -c "uv venv && uv pip install -e .[gpu]"

# 2. Local Development (CPU)
dev-install:
    @echo "🛠️ Installing trident-ts in editable mode (Local CPU)..."
    {{nix_cmd}} uv pip install -e .[dev]

# 3. Core Training Commands
# Usage: just train config=configs/energy_sprint.yaml device=gpu
train config="configs/config_cpu_debug.yaml" device="cpu":
    {{nix_cmd}} trident-ts train --config {{config}} --device {{device}}

# 4. Production & Forecasting Flex (The "Gritty Details")
# Export the Mamba/ESN hybrid to ONNX for API deployment
export-onnx ckpt output="model.onnx":
    @echo "🚀 Exporting Multimodal Foundation Model to ONNX..."
    {{nix_cmd}} trident-ts export --checkpoint {{ckpt}} --output {{output}}

# Benchmark Mamba linear scaling vs. local Transformer baselines
benchmark model="model.onnx":
    @echo "⏱️ Benchmarking inference latency..."
    {{nix_cmd}} python src/trident_ts/scripts/benchmark.py --model {{model}}

# 5. Validation & Utility
test-shapes config="configs/config_cpu_test.yaml":
    @echo "🧪 Verifying Dual-Stream (ESN + DINOv2) tensor shapes..."
    {{nix_cmd}} trident-ts test-shapes --config {{config}}

check-gpu:
    {{nix_cmd}} python -c "import torch; print(f'GPU Available: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"

clean:
    @echo "🗑️ Cleaning project artifacts..."
    rm -rf .venv/ build/ dist/ *.egg-info/ .pytest_cache/ .ruff_cache/
    find . -type d -name "__pycache__" -exec rm -rf {} +

dev *args:
    {{nix_cmd}} {{ if args == "" { "bash" } else { args } }}
