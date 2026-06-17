# Sequential Machine Unlearning Framework

A modular PyTorch framework for simulating, testing, and visualising **Continual / Sequential Machine Unlearning** on neural networks.

---

## Project Structure

```
sequential_unlearning/
├── config/
│   └── default.yaml              # Central configuration (hyperparams, paths, device)
├── src/
│   ├── __init__.py               # Package init with public API
│   ├── data_handler.py           # Dataset generation + retain/forget management
│   ├── model.py                  # Configurable MLP architecture
│   ├── trainer.py                # Baseline supervised training loop
│   ├── unlearning_engine.py      # Sequential unlearning strategies
│   ├── visualizer.py             # Decision boundary + metric plotting
│   ├── metrics.py                # Accuracy, drift, MIA utilities
│   └── logger.py                 # W&B + local logging abstraction
├── scripts/
│   ├── train_baseline.py         # Train the initial model
│   └── run_unlearning.py         # Run sequential unlearning pipeline
├── requirements.txt
├── setup.py
└── README.md                     # ← You are here
```

---

## Quick Start

### 1. Installation

```bash
# Clone the repo / navigate to the project
cd sequential_unlearning

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install in editable mode (optional, enables `import src` from anywhere)
pip install -e .
```

### 2. Train the Baseline Model

```bash
python scripts/train_baseline.py --config config/default.yaml --plot
```

This trains on the `moons` toy dataset (default) and saves a checkpoint to `checkpoints/baseline.pt`.

### 3. Run Sequential Unlearning

```bash
python scripts/run_unlearning.py --config config/default.yaml \
                                 --checkpoint checkpoints/baseline.pt
```

A live dashboard will appear showing:
- **Decision boundary** morphing as data is forgotten.
- **Accuracy curves** (retain / forget / test) over rounds.
- **Parameter drift** from the baseline.
- **Membership inference score** approaching zero (ideal unlearning).

### 4. Change Strategy

Edit `config/default.yaml`:

```yaml
unlearning:
  strategy: "fisher"   # Options: gradient_ascent, fisher, fine_tune, custom
```

Or use a CLI flag:

```bash
python scripts/run_unlearning.py --strategy fisher --rounds 10
```

---

## Swapping in a Kaggle / Real Dataset

The `DataHandler` is designed for seamless dataset swapping. Here are three approaches:

### Option A — Direct Tensor Swap (Quickest)

```python
import torch
from src.data_handler import DataHandler

X = torch.tensor(df[feature_cols].values, dtype=torch.float32)
y = torch.tensor(df['target'].values, dtype=torch.long)
handler = DataHandler.from_tensors(X, y, test_ratio=0.2, batch_size=128)
```

### Option B — From a PyTorch Dataset

```python
from torchvision.datasets import MNIST
from torchvision import transforms

ds = MNIST(root='./data', train=True, download=True,
           transform=transforms.Compose([transforms.ToTensor(), transforms.Lambda(torch.flatten)]))
handler = DataHandler.from_dataset(ds, batch_size=256)
```

### Option C — Config-Driven (Recommended for Reproducibility)

1. Create a file, e.g. `my_kaggle_loader.py`:
   ```python
   import torch
   from torch.utils.data import Dataset

   class KaggleTabularDataset(Dataset):
       def __init__(self):
           # Load your data here
           self.X = torch.randn(10000, 50)  # Replace with real features
           self.y = torch.randint(0, 3, (10000,))  # Replace with real labels

       def __len__(self):
           return len(self.X)

       def __getitem__(self, idx):
           return self.X[idx], self.y[idx]
   ```

2. Update `config/default.yaml`:
   ```yaml
   data:
     dataset_type: "custom"
     custom_dataset_module: "my_kaggle_loader"
     custom_dataset_class: "KaggleTabularDataset"
     num_classes: 3

   model:
     layer_sizes: [50, 256, 128, 3]  # Match input dim and num classes
   ```

3. Update `model.layer_sizes` to match your input dimensionality and number of classes.

> **Note:** For high-dimensional data, the decision boundary plot is automatically disabled. Metrics (accuracy, drift, MIA) are still plotted and logged.

---

## HPC Deployment Guide

### SLURM Job Script Example

```bash
#!/bin/bash
#SBATCH --job-name=seq-unlearn
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%j.out

module load python/3.10 cuda/12.1

source .venv/bin/activate

# Train baseline
python scripts/train_baseline.py --config config/default.yaml

# Run unlearning (no live plot on compute nodes)
python scripts/run_unlearning.py --config config/default.yaml \
                                 --checkpoint checkpoints/baseline.pt \
                                 --no-plot
```

### Weights & Biases on HPC

1. **Install & login** (one-time, on a login node with internet):
   ```bash
   pip install wandb
   wandb login
   ```

2. **Enable in config**:
   ```yaml
   logging:
     use_wandb: true
     wandb_project: "sequential-unlearning"
     wandb_entity: "your-username"
   ```

3. **Offline mode** (if compute nodes have no internet):
   ```bash
   export WANDB_MODE=offline
   python scripts/run_unlearning.py ...
   ```

4. **Sync later** (from a login node):
   ```bash
   wandb sync outputs/wandb/offline-run-*
   ```

---

## Device Support

The framework automatically selects the best available device:

| Priority | Device | Detected via |
|----------|--------|-------------|
| 1 | NVIDIA GPU | `torch.cuda.is_available()` |
| 2 | Apple Silicon | `torch.backends.mps.is_available()` |
| 3 | CPU | Always available |

Override in config: `device: "cuda"` / `device: "mps"` / `device: "cpu"`

---

## Configuration Reference

See [`config/default.yaml`](config/default.yaml) for the full list of parameters with inline documentation.

Key sections:
- **data** — Dataset type, samples, noise, custom loader path
- **model** — Layer sizes, activation, dropout
- **training** — Epochs, LR, batch size, optimiser
- **unlearning** — Strategy, rounds, forget mode, per-strategy hyperparameters
- **visualization** — Live plot toggle, frame saving, mesh resolution
- **logging** — W&B toggle, project name, log interval
- **device** — Auto / manual device selection

---

## Adding a Custom Unlearning Strategy

```python
from src.unlearning_engine import UnlearningEngine

def my_unlearning_method(model, forget_loader, retain_loader, config, device):
    """Your custom unlearning logic here."""
    # Modify model in-place
    ...

engine = UnlearningEngine(model, data_handler, device, config)
engine.register_strategy("my_method", my_unlearning_method)

# Then set strategy in config or via CLI:
config["unlearning"]["strategy"] = "my_method"
```

---

## License

This project is for research purposes.  See your institution's policy for distribution.
