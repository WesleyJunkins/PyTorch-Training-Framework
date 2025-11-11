# JSON Configuration Guide

This comprehensive guide explains how to use JSON configuration files to run training without modifying code. All configuration options are documented here with examples and defaults.

## Table of Contents

- [Setup](#setup)
- [Quick Start](#quick-start)
- [JSON Configuration Structure](#json-configuration-structure)
- [Complete Configuration Reference](#complete-configuration-reference)
- [Data Loading Types](#data-loading-types)
- [Available Options Reference](#available-options-reference)
- [Example Configurations](#example-configurations)
- [Running Multiple Configs](#running-multiple-configs)
- [Model Naming](#model-naming)
- [Best Practices](#best-practices)
- [Troubleshooting](#troubleshooting)

## Setup

Before using the framework, make sure you have completed the setup:

**For Mac:**
```bash
source setup/setup.sh
```

**For Linux:**
```bash
source setup/setup.sh
```

**For Windows:**
```cmd
setup\setup.bat
```

The setup script will create the virtual environment, install dependencies, and create necessary directories. See the main `README.md` for more details.

## Quick Start

1. Make sure the virtual environment is activated:
   ```bash
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. Create a JSON configuration file (see examples below)

3. Run: `python run_train.py your_config.json`

### Minimal Example

```json
{
  "model": {
    "name": "my_model",
    "algorithm": "SimpleNet",
    "input_size": 10,
    "hidden_sizes": [64, 32],
    "output_size": 1
  },
  "data_loading": {
    "type": "numpy",
    "X_path": "X.npy",
    "y_path": "y.npy"
  }
}
```

All other settings will use defaults from the framework.

## JSON Configuration Structure

The JSON file should contain the following sections. All sections are optional - missing sections use defaults.

### Configuration Sections

| Section | Required | When to Use |
|---------|----------|-------------|
| `model` | Yes | Always required - defines model architecture |
| `data_loading` | Yes | Always required - defines how to load data |
| `cnn` | No | When using CNN or ConvNet algorithm |
| `rnn` | No | When using RNN, LSTM, or GRU algorithm |
| `transformer` | No | When using Transformer algorithm |
| `training` | No | To customize training hyperparameters |
| `metrics` | No | To customize metrics tracking |
| `data` | No | To customize data preprocessing |
| `early_stopping` | No | To enable early stopping |
| `logging` | No | To customize logging and saving |
| `device` | No | To force CPU/GPU usage |
| `model_saving` | No | To customize model saving format |

## Complete Configuration Reference

### Model Configuration (`model` section)

**Required section** - Defines the neural network architecture.

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `name` | string or `null` | `null` | Model name (used in filenames). If `null`, uses `model_v{version}` |
| `model_version` | integer | `1` | Model version number |
| `algorithm` | string | `"SimpleNet"` | Model architecture (see [Available Algorithms](#available-algorithms)) |
| `input_size` | integer | `1` | Input feature size (or input channels for CNN) |
| `hidden_sizes` | array of integers | `[10]` | List of hidden layer sizes (e.g., `[64, 32, 16]` for 3 hidden layers) |
| `output_size` | integer | `1` | Output size (number of output neurons) |
| `activation` | string | `"ReLU"` | Activation function (see [Available Activations](#available-activation-functions)) |

**Example:**
```json
{
  "model": {
    "name": "my_regression_model",
    "model_version": 1,
    "algorithm": "SimpleNet",
    "input_size": 10,
    "hidden_sizes": [64, 32, 16],
    "output_size": 1,
    "activation": "ReLU"
  }
}
```

### CNN Configuration (`cnn` section)

**Required when `algorithm` is `"CNN"` or `"ConvNet"`** - Configures convolutional layers.

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `input_channels` | integer | `1` | Input channels (1 for grayscale, 3 for RGB) |
| `output_channels` | array of integers | `[32, 64]` | List of output channels for each conv layer |
| `kernel_sizes` | array of integers | `[3, 3]` | Kernel sizes for each conv layer (must match length of `output_channels`) |
| `strides` | array of integers | `[1, 1]` | Strides for each conv layer (must match length of `output_channels`) |
| `padding` | array of integers | `[1, 1]` | Padding for each conv layer (must match length of `output_channels`) |
| `pool_kernel` | integer | `2` | Pooling kernel size (applied after each conv layer) |
| `dropout` | float | `0.0` | Dropout rate (0.0 to 1.0) |

**Example:**
```json
{
  "model": {
    "algorithm": "CNN",
    "input_size": 28,
    "hidden_sizes": [128],
    "output_size": 10
  },
  "cnn": {
    "input_channels": 1,
    "output_channels": [32, 64, 128],
    "kernel_sizes": [3, 3, 3],
    "strides": [1, 1, 1],
    "padding": [1, 1, 1],
    "pool_kernel": 2,
    "dropout": 0.2
  }
}
```

### RNN/LSTM/GRU Configuration (`rnn` section)

**Required when `algorithm` is `"RNN"`, `"LSTM"`, or `"GRU"`** - Configures recurrent layers.

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `hidden_size` | integer | `64` | Hidden size for RNN/LSTM/GRU |
| `num_layers` | integer | `1` | Number of RNN layers (stacked) |
| `bidirectional` | boolean | `false` | Whether to use bidirectional RNN (doubles output size) |
| `dropout` | float | `0.0` | Dropout rate for RNN layers (0.0 to 1.0, only applies if `num_layers > 1`) |
| `sequence_length` | integer | `10` | Sequence length (if not provided in data) |

**Example:**
```json
{
  "model": {
    "algorithm": "LSTM",
    "input_size": 10,
    "output_size": 1
  },
  "rnn": {
    "hidden_size": 128,
    "num_layers": 2,
    "bidirectional": true,
    "dropout": 0.2,
    "sequence_length": 20
  }
}
```

### Transformer Configuration (`transformer` section)

**Required when `algorithm` is `"Transformer"`** - Configures transformer encoder.

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `d_model` | integer | `512` | Model dimension (must be divisible by `nhead`) |
| `nhead` | integer | `8` | Number of attention heads |
| `num_layers` | integer | `6` | Number of transformer encoder layers |
| `dim_feedforward` | integer | `2048` | Feedforward dimension |
| `dropout` | float | `0.1` | Dropout rate (0.0 to 1.0) |
| `max_seq_len` | integer | `100` | Maximum sequence length |

**Example:**
```json
{
  "model": {
    "algorithm": "Transformer",
    "input_size": 10,
    "output_size": 1
  },
  "transformer": {
    "d_model": 512,
    "nhead": 8,
    "num_layers": 6,
    "dim_feedforward": 2048,
    "dropout": 0.1,
    "max_seq_len": 100
  }
}
```

### Training Configuration (`training` section)

**Optional** - Customizes training hyperparameters and optimizer settings.

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `batch_size` | integer | `100` | Batch size for training |
| `epochs` | integer | `100` | Number of training epochs |
| `learning_rate` | float | `0.01` | Learning rate |
| `seed` | integer | `42` | Random seed for reproducibility |
| `optimizer` | string | `"Adam"` | Optimizer (see [Available Optimizers](#available-optimizers)) |
| `loss_function` | string | `"MSELoss"` | Loss function (see [Available Loss Functions](#available-loss-functions)) |
| `weight_decay` | float | `0.0` | L2 regularization (weight decay) |
| `momentum` | float | `0.9` | Momentum (for SGD and RMSprop optimizers) |
| `nesterov` | boolean | `false` | Use Nesterov momentum (for SGD optimizer) |
| `betas` | array of floats | `[0.9, 0.999]` | Beta parameters (for Adam/AdamW/RAdam/NAdam optimizers) |
| `eps` | float | `1e-8` | Epsilon for numerical stability (all optimizers) |
| `amsgrad` | boolean | `false` | Use AMSGrad variant (for Adam/AdamW optimizers) |
| `alpha` | float | `0.99` | Smoothing constant (for RMSprop optimizer) |
| `centered` | boolean | `false` | Centered parameter (for RMSprop optimizer) |
| `rho` | float | `0.9` | Decay rate (for Adadelta optimizer) |
| `lr_decay` | float | `0.0` | Learning rate decay (for Adagrad optimizer) |

**Example:**
```json
{
  "training": {
    "batch_size": 64,
    "epochs": 200,
    "learning_rate": 0.001,
    "seed": 42,
    "optimizer": "AdamW",
    "loss_function": "MSELoss",
    "weight_decay": 0.01,
    "betas": [0.9, 0.999],
    "eps": 1e-8
  }
}
```

### Metrics Configuration (`metrics` section)

**Optional** - Configures which metrics to track during training.

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `metrics` | array of strings | `["MAE", "R2"]` | List of metrics to track (see [Available Metrics](#available-metrics)) |
| `threshold_value` | float | `0.9` | Threshold value for metrics (used for early stopping if enabled) |
| `threshold_type` | string | `"max"` | `"max"` or `"min"` - whether higher/lower is better |

**Example:**
```json
{
  "metrics": {
    "metrics": ["MAE", "MSE", "RMSE", "R2"],
    "threshold_value": 0.95,
    "threshold_type": "max"
  }
}
```

### Data Configuration (`data` section)

**Optional** - Configures data preprocessing and splitting.

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `train_test_split` | float | `0.8` | Train/test split ratio (0.0 to 1.0, e.g., 0.8 = 80% train, 20% test) |
| `shuffle_data` | boolean | `true` | Whether to shuffle data before splitting |
| `normalize_data` | boolean | `false` | Whether to normalize input data (mean=0, std=1) |

**Example:**
```json
{
  "data": {
    "train_test_split": 0.8,
    "shuffle_data": true,
    "normalize_data": true
  }
}
```

### Data Loading Configuration (`data_loading` section)

**Required** - Defines how to load your data. Must include `type` and corresponding fields.

| Option | Type | Required | Description |
|--------|------|----------|-------------|
| `type` | string | Yes | Data type: `"dummy"`, `"numpy"`, `"csv"`, or `"custom"` |
| `n_samples` | integer | No* | Number of samples (for `"dummy"` type) |
| `X_path` | string | No* | Path to input features NumPy file (for `"numpy"` type) |
| `y_path` | string | No* | Path to target values NumPy file (for `"numpy"` type) |
| `csv_path` | string | No* | Path to CSV file (for `"csv"` type) |
| `X_columns` | array of strings | No* | Column names for input features (for `"csv"` type) |
| `y_column` | string | No* | Column name for target values (for `"csv"` type) |
| `custom_function` | string | No* | Module path and function name, e.g., `"my_module.load_data"` (for `"custom"` type) |

*Required based on `type` value

### Early Stopping Configuration (`early_stopping` section)

**Optional** - Enables early stopping to prevent overfitting.

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `enabled` | boolean | `false` | Whether to use early stopping |
| `patience` | integer | `10` | Number of epochs to wait before stopping (if no improvement) |
| `metric` | string | `"loss"` | Metric to check for early stopping (`"loss"` or any metric name from `metrics` section) |
| `min_delta` | float | `0.001` | Minimum change in metric to consider improvement |

**Example:**
```json
{
  "early_stopping": {
    "enabled": true,
    "patience": 15,
    "metric": "loss",
    "min_delta": 0.0001
  }
}
```

### Logging Configuration (`logging` section)

**Optional** - Customizes logging and model saving behavior.

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `log_interval` | integer | `10` | Log every N epochs |
| `save_interval` | integer | `10` | Save model checkpoint every N epochs |
| `save_path` | string | `"models"` | Path to save models (directory will be created if missing) |
| `log_path` | string | `"logs"` | Path to save logs (directory will be created if missing) |
| `log_file` | string or `null` | `null` | Log filename (auto-generated from model name/version if `null`) |
| `log_level` | string | `"INFO"` | Log level: `"DEBUG"`, `"INFO"`, `"WARNING"`, `"ERROR"` |
| `log_format` | string | `"%(asctime)s - %(name)s - %(levelname)s - %(message)s"` | Log format string (Python logging format) |
| `log_date_format` | string | `"%Y-%m-%d %H:%M:%S"` | Log date format string |
| `log_file_max_bytes` | integer | `10485760` | Maximum log file size in bytes (10MB default) |
| `log_file_backup_count` | integer | `10` | Number of backup log files to keep (rotation) |

**Example:**
```json
{
  "logging": {
    "log_interval": 1,
    "save_interval": 5,
    "save_path": "models",
    "log_path": "logs",
    "log_file": null,
    "log_level": "INFO",
    "log_file_max_bytes": 10485760,
    "log_file_backup_count": 10
  }
}
```

### Device Configuration (`device` section)

**Optional** - Forces CPU or GPU usage.

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `force_device` | string or `null` | `null` | Force device: `"cpu"` or `"cuda"`. If `null`, auto-detects GPU if available |

**Example:**
```json
{
  "device": {
    "force_device": "cuda"
  }
}
```

### Model Saving/Loading Configuration (`model_saving` section)

**Optional** - Customizes model saving format and safety options.

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `save_format` | string | `"pth"` | File format: `"pth"` or `"pt"` (both are PyTorch pickle format) |
| `save_weights_only` | boolean | `false` | If `true`, save only state_dict (requires model architecture to recreate) |
| `load_weights_only` | boolean | `false` | If `true`, use weights_only=True when loading (PyTorch 1.13.0+, safer for untrusted files) |
| `pickle_protocol` | integer or `null` | `null` | Pickle protocol version (`null` = default, 2-5 supported) |

**Example:**
```json
{
  "model_saving": {
    "save_format": "pth",
    "save_weights_only": false,
    "load_weights_only": false,
    "pickle_protocol": null
  }
}
```

## Data Loading Types

### 1. Dummy Data (for testing)

Generates random data for quick testing. Useful for verifying your configuration works.

```json
{
  "data_loading": {
    "type": "dummy",
    "n_samples": 1000
  }
}
```

**Parameters:**
- `n_samples` (integer): Number of samples to generate

### 2. NumPy Files

Loads data from NumPy `.npy` files. Fast and efficient for large datasets.

```json
{
  "data_loading": {
    "type": "numpy",
    "X_path": "data/X_train.npy",
    "y_path": "data/y_train.npy"
  }
}
```

**Parameters:**
- `X_path` (string): Path to input features NumPy file
- `y_path` (string): Path to target values NumPy file

**Data Format:**
- `X`: Shape `(n_samples, n_features)` or `(n_samples, channels, height, width)` for CNN
- `y`: Shape `(n_samples,)` or `(n_samples, n_outputs)`

### 3. CSV File

Loads data from CSV files. Useful when working with tabular data.

```json
{
  "data_loading": {
    "type": "csv",
    "csv_path": "data/dataset.csv",
    "X_columns": ["feature1", "feature2", "feature3"],
    "y_column": "target"
  }
}
```

**Parameters:**
- `csv_path` (string): Path to CSV file
- `X_columns` (array of strings): Column names for input features
- `y_column` (string): Column name for target values

**Requirements:**
- CSV file must have a header row
- Column names must match exactly (case-sensitive)
- All columns must be numeric

### 4. Custom Function

Uses your own Python function to load data. Most flexible option.

```json
{
  "data_loading": {
    "type": "custom",
    "custom_function": "my_module.load_my_data"
  }
}
```

**Parameters:**
- `custom_function` (string): Module path and function name (e.g., `"my_module.load_my_data"`)

**Function Requirements:**
- Must be importable (module must be in Python path)
- Must return `(X, y)` tuple where:
  - `X`: numpy array or torch tensor of shape `(n_samples, n_features)`
  - `y`: numpy array or torch tensor of shape `(n_samples,)` or `(n_samples, n_outputs)`

**Example Custom Function:**
```python
# my_module.py
import numpy as np

def load_my_data():
    X = np.random.randn(1000, 10).astype(np.float32)
    y = (X.sum(axis=1) + np.random.randn(1000) * 0.1).astype(np.float32)
    return X, y
```

## Available Options Reference

### Available Algorithms

| Algorithm | Description | Use Case |
|-----------|-------------|----------|
| `SimpleNet` | Simple feedforward neural network (same as MLP) | General regression/classification |
| `MLP` | Multi-Layer Perceptron (same as SimpleNet) | General regression/classification |
| `Linear` | Simple linear model (single layer) | Baseline, simple problems |
| `CNN` or `ConvNet` | Convolutional Neural Network | Image data, spatial patterns |
| `RNN` | Recurrent Neural Network | Sequential data, time series |
| `LSTM` | Long Short-Term Memory network | Sequential data with long dependencies |
| `GRU` | Gated Recurrent Unit network | Sequential data (faster than LSTM) |
| `Transformer` | Transformer model with encoder layers | Sequential data, attention mechanisms |

### Available Optimizers

| Optimizer | Description | Best For |
|-----------|-------------|----------|
| `Adam` | Adaptive Moment Estimation (default) | General purpose, most problems |
| `AdamW` | Adam with decoupled weight decay | Better regularization than Adam |
| `SGD` | Stochastic Gradient Descent | Large datasets, when fine-tuning |
| `RMSprop` | Root Mean Square Propagation | RNNs, non-stationary objectives |
| `Adagrad` | Adaptive Gradient Algorithm | Sparse gradients |
| `Adadelta` | Adaptive Learning Rate Method | No manual learning rate tuning |
| `Adamax` | Adam based on infinity norm | Very noisy gradients |
| `ASGD` | Averaged Stochastic Gradient Descent | Smooth convergence |
| `LBFGS` | Limited-memory BFGS | Small datasets, smooth objectives |
| `Rprop` | Resilient backpropagation | Batch learning |
| `RAdam` | Rectified Adam | Better generalization |
| `NAdam` | Nesterov-accelerated Adam | Faster convergence |
| `SparseAdam` | Sparse version of Adam | Sparse gradients |

### Available Loss Functions

**Regression Losses:**
- `MSELoss` - Mean Squared Error (default for regression)
- `L1Loss` - Mean Absolute Error
- `SmoothL1Loss` - Smooth L1 Loss (Huber Loss variant)
- `HuberLoss` - Huber Loss
- `PoissonNLLLoss` - Poisson Negative Log Likelihood
- `GaussianNLLLoss` - Gaussian Negative Log Likelihood
- `KLDivLoss` - Kullback-Leibler Divergence

**Classification Losses:**
- `CrossEntropyLoss` - Cross Entropy Loss (default for classification)
- `BCELoss` - Binary Cross Entropy
- `BCEWithLogitsLoss` - BCE with logits (more numerically stable)
- `NLLLoss` - Negative Log Likelihood
- `MultiLabelMarginLoss` - Multi-label margin loss
- `MultiLabelSoftMarginLoss` - Multi-label soft margin loss
- `MultiMarginLoss` - Multi-class margin loss
- `SoftMarginLoss` - Soft margin loss
- `MarginRankingLoss` - Margin ranking loss
- `TripletMarginLoss` - Triplet margin loss
- `TripletMarginWithDistanceLoss` - Triplet margin with custom distance
- `HingeEmbeddingLoss` - Hinge embedding loss
- `CTCLoss` - Connectionist Temporal Classification loss

**Other Losses:**
- `CosineEmbeddingLoss` - Cosine embedding loss
- `LabelSmoothingCrossEntropy` - Cross entropy with label smoothing

### Available Activation Functions

| Activation | Description | Common Use |
|-----------|-------------|------------|
| `ReLU` | Rectified Linear Unit (default) | Hidden layers |
| `ReLU6` | ReLU with max value of 6 | Mobile networks |
| `LeakyReLU` | Leaky ReLU | Prevents dying ReLU |
| `PReLU` | Parametric ReLU | Learnable leaky ReLU |
| `RReLU` | Randomized ReLU | Regularization |
| `GELU` | Gaussian Error Linear Unit | Transformers |
| `Sigmoid` | Sigmoid activation | Output layer (binary) |
| `Tanh` | Hyperbolic tangent | Bounded outputs |
| `Hardtanh` | Hard tanh | Bounded, faster |
| `Hardswish` | Hard swish | Mobile networks |
| `ELU` | Exponential Linear Unit | Better gradients |
| `CELU` | Continuously Differentiable ELU | Smooth ELU |
| `SELU` | Scaled Exponential Linear Unit | Self-normalizing |
| `GLU` | Gated Linear Unit | Attention mechanisms |
| `SiLU` | Sigmoid Linear Unit | Modern architectures |
| `Mish` | Mish activation | Smooth, non-monotonic |
| `Softplus` | Softplus activation | Smooth ReLU |
| `Softshrink` | Soft shrinkage | Regularization |
| `Hardshrink` | Hard shrinkage | Regularization |
| `Softsign` | Soft sign activation | Bounded, smooth |
| `Tanhshrink` | Tanh shrinkage | Regularization |
| `Hardsigmoid` | Hard sigmoid | Faster sigmoid |
| `LogSigmoid` | Log sigmoid | Numerically stable |
| `Softmax` | Softmax | Output layer (multi-class) |
| `LogSoftmax` | Log softmax | Numerically stable softmax |
| `Softmin` | Softmin | Alternative to softmax |
| `Threshold` | Threshold activation | Custom thresholds |
| `Identity` or `None` | No activation (linear) | Skip activation |

### Available Metrics

| Metric | Description | Use Case |
|--------|-------------|----------|
| `MAE` | Mean Absolute Error | Regression, interpretable |
| `MSE` | Mean Squared Error | Regression, penalizes large errors |
| `RMSE` | Root Mean Squared Error | Regression, same units as target |
| `R2` | R-squared (coefficient of determination) | Regression, goodness of fit |

## Example Configurations

### Complete Example

See `example_configs/config_example.json` for a complete example with all options.

### NumPy Data Example

```json
{
  "model": {
    "name": "numpy_model",
    "algorithm": "SimpleNet",
    "input_size": 10,
    "hidden_sizes": [64, 32],
    "output_size": 1
  },
  "data_loading": {
    "type": "numpy",
    "X_path": "data/X_train.npy",
    "y_path": "data/y_train.npy"
  },
  "training": {
    "batch_size": 64,
    "epochs": 100,
    "learning_rate": 0.001
  }
}
```

### CSV Data Example

```json
{
  "model": {
    "name": "csv_model",
    "algorithm": "SimpleNet",
    "input_size": 5,
    "hidden_sizes": [32, 16],
    "output_size": 1
  },
  "data_loading": {
    "type": "csv",
    "csv_path": "data/dataset.csv",
    "X_columns": ["feature1", "feature2", "feature3", "feature4", "feature5"],
    "y_column": "target"
  }
}
```

### LSTM Example

See `example_configs/config_lstm.json` for a complete LSTM configuration.

### CNN Example

```json
{
  "model": {
    "name": "cnn_model",
    "algorithm": "CNN",
    "input_size": 28,
    "hidden_sizes": [128],
    "output_size": 10
  },
  "cnn": {
    "input_channels": 1,
    "output_channels": [32, 64, 128],
    "kernel_sizes": [3, 3, 3],
    "strides": [1, 1, 1],
    "padding": [1, 1, 1],
    "pool_kernel": 2,
    "dropout": 0.2
  },
  "data_loading": {
    "type": "numpy",
    "X_path": "data/images.npy",
    "y_path": "data/labels.npy"
  }
}
```

## Running Multiple Configs

You can run multiple configuration files at once:

```bash
# Run all configs in a directory
python run_train.py configs/*.json

# Run specific configs
python run_train.py config1.json config2.json config3.json

# Use glob patterns
python run_train.py configs/model_*.json
```

The framework will process each configuration file sequentially and handle errors gracefully (continuing with the next file if one fails).

## Model Naming

You can specify a custom name for your model in the JSON config. This name will be used in:

- **Model checkpoint filenames**: `{name}_epoch{N}.pth` or `{name}_epoch{N}_final.pth`
- **Log filenames**: `train_{name}.log`

**Example:**
```json
{
  "model": {
    "name": "my_custom_model",
    "algorithm": "SimpleNet",
    "input_size": 10,
    "hidden_sizes": [64, 32],
    "output_size": 1
  }
}
```

**If `name` is not specified:**
- Files will use `model_v{version}` format
- Example: `model_v1_epoch10.pth`, `train_1.log`

## Best Practices

### Configuration Organization

1. **Use meaningful model names**: Makes it easier to identify models later
2. **Version your models**: Use `model_version` to track iterations
3. **Organize configs**: Keep configuration files in the `configs/` directory
4. **Document your configs**: Add comments in JSON (though not standard, some editors support it)

### Data Loading

1. **Use NumPy for large datasets**: Faster than CSV
2. **Normalize data**: Set `normalize_data: true` for better training
3. **Shuffle data**: Keep `shuffle_data: true` unless you have a specific reason not to
4. **Appropriate train/test split**: 0.8 (80/20) is a good default

### Training Parameters

1. **Start with defaults**: Use default optimizer (Adam) and learning rate (0.01)
2. **Adjust batch size**: Larger batches = faster training but more memory
3. **Use early stopping**: Prevents overfitting, saves time
4. **Monitor metrics**: Track multiple metrics to understand model performance

### Model Architecture

1. **Start simple**: Begin with SimpleNet before trying complex architectures
2. **Match architecture to data**: 
   - Images → CNN
   - Sequences → LSTM/GRU/RNN
   - Tabular → SimpleNet/MLP
3. **Progressive complexity**: Start with small models, increase size if needed

### Logging and Saving

1. **Frequent checkpoints**: Set `save_interval` to save models regularly
2. **Log everything**: Use `log_level: "INFO"` for detailed logs
3. **Monitor disk space**: Large models and frequent saves can use lots of space

## Troubleshooting

### Common Issues

**Import Errors**
- Make sure you've installed all requirements: `pip install -r requirements.txt`
- Activate your virtual environment if using one

**Data Loading Errors**
- **NumPy files**: Check file paths are correct and files exist
- **CSV files**: Verify column names match exactly (case-sensitive)
- **Custom functions**: Ensure module is in Python path and function returns correct format
- **Shape mismatches**: Ensure data shapes match `input_size` and `output_size`

**Out of Memory**
- Reduce `batch_size`
- Use smaller models (fewer hidden layers/neurons)
- Use `save_weights_only: true` to save smaller files

**Slow Training**
- Check if GPU is being used (look for `device: cuda` in logs)
- Reduce model size or data size
- Use fewer epochs for testing
- Consider using a simpler optimizer (SGD can be faster for some cases)

**Model Not Learning**
- Check learning rate (try 0.001 or 0.0001)
- Verify data is normalized if needed
- Check loss function matches your problem type (regression vs classification)
- Ensure data shapes are correct

**Early Stopping Too Early**
- Increase `patience` value
- Decrease `min_delta` value
- Check if metric is appropriate for your problem

### Getting Help

1. **Check logs**: Always review log files in `logs/` directory
2. **Verify configuration**: Compare your config with example configs
3. **Test with dummy data**: Use `"type": "dummy"` to verify configuration works
4. **Check documentation**: Refer to main README.md for architecture details

---

For more information about specific architectures or the genetic algorithm extension, see:
- `README.md` - Main documentation
- `README_GENETIC.md` - Genetic algorithm guide
