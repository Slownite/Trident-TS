set shell := ["bash", "-c"]

# Smart detection: Only use 'nix develop' if we aren't already in a Nix shell
nix_cmd := if env_var_or_default("IN_NIX_SHELL", "false") == "false" { "nix develop --impure --command " } else { "" }

# 1. Environment Bootstrap
install-nix:
    curl --proto '=https' --sv1.2 -sSf -L https://install.determinate.systems/nix | sh -s -- install

setup-gpu:
    @echo "🔧 Mapping RunPod drivers for CUDA kernel compilation..."
    sudo mkdir -p /run/opengl-driver/lib
    sudo find /usr/lib/x86_64-linux-gnu -name 'libcuda.so*' -exec ln -sf {} /run/opengl-driver/lib/ \;
    @echo "📦 Installing Mamba SSM kernels and Climate GPU dependencies..."
    {{nix_cmd}} bash -c "uv venv && uv pip install -e .[gpu]"

# 2. Local Development (CPU)
dev-install:
    @echo "🛠️ Installing trident-ts in editable mode (Local CPU)..."
    {{nix_cmd}} uv pip install -e .[dev]

# 3. Data Operations
# Pre-calculates Mean/Std from WeatherBench 2 Zarr stores via the new CLI command
prepare-stats config="configs/config_cpu.yaml":
    @echo "📊 Calculating WeatherBench 2 normalization statistics..."
    {{nix_cmd}} trident-ts prepare --config {{config}}

# 4. Core Training Commands
# Usage: just train config=configs/config_gpu.yaml device=gpu
# Added --debug flag as a default for the CPU recipe to ensure a fast functional check
train config="configs/config_cpu.yaml" device="cpu":
    @echo "🚀 Launching Training Sequence..."
    {{nix_cmd}} trident-ts train --config {{config}} --device {{device}} {{ if device == "cpu" { "--debug" } else { "" } }}

# 5. Validation & Utility
# Verifies the fused [DINOv2 + ESN] -> Mamba -> Quantile pipeline shapes
test-shapes config="configs/config_cpu.yaml":
    @echo "🧪 Verifying World Model tensor flow (V-M-D)..."
    {{nix_cmd}} trident-ts test-shapes --config {{config}}

check-gpu:
    {{nix_cmd}} python -c "import torch; print(f'GPU Available: {torch.cuda.is_available()}'); \
                          print(f'Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"

clean:
    @echo "🗑️ Cleaning project artifacts..."
    rm -rf .venv/ build/ dist/ *.egg-info/ .pytest_cache/ .ruff_cache/
    find . -type d -name "__pycache__" -exec rm -rf {} +

dev *args:
    {{nix_cmd}} {{ if args == "" { "bash" } else { args } }}
