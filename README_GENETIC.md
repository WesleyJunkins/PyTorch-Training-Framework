# Genetic Algorithm for Neural Networks

This comprehensive guide covers the genetic algorithm extension for the PyTorch training framework, which allows you to evolve populations of neural networks through selection, mutation, and crossover operations.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Quick Start](#quick-start)
- [Complete Configuration Reference](#complete-configuration-reference)
- [Genetic Operations Explained](#genetic-operations-explained)
- [Selection Methods](#selection-methods)
- [Fitness Evaluation](#fitness-evaluation)
- [Output and Results](#output-and-results)
- [Best Practices](#best-practices)
- [Tips and Tuning](#tips-and-tuning)
- [Integration with Framework](#integration-with-framework)
- [Limitations and Considerations](#limitations-and-considerations)

## Overview

The genetic algorithm module (`genetic_algorithm.py`) enables you to:

- **Create populations** of neural network models with random initializations
- **Evaluate fitness** of each model on your dataset
- **Evolve generations** through selection, mutation, and crossover operations
- **Preserve elite models** (best performers) across generations
- **Save top-performing models** from each generation
- **Track evolution progress** with detailed statistics

This approach is useful when:
- You want to explore the weight space without traditional gradient descent
- You need to find good initializations for further training
- You're working with non-differentiable objectives
- You want to combine multiple trained models

## Features

### Genetic Operations

1. **Mutation**: Randomly modify model weights by adding Gaussian noise
   - Configurable mutation rate (probability of mutating each weight)
   - Configurable mutation strength (standard deviation of noise)
   - Applied independently to each parameter

2. **Crossover**: Combine weights from two parent models to create offspring
   - Random 50/50 split of weights from each parent
   - Each weight randomly chosen from one parent or the other
   - Preserves structure while mixing parameters

3. **Selection Methods**: Multiple strategies for choosing parents
   - **Tournament Selection**: Select best from random subset
   - **Roulette Wheel Selection**: Select proportional to fitness
   - **Rank-based Selection**: Select based on rank in population

4. **Elitism**: Keep top N models unchanged in each generation
   - Prevents loss of best solutions
   - Ensures monotonic improvement (best fitness never decreases)

### Fitness Evaluation

- Supports multiple fitness metrics: R², loss (MSE), MAE
- Option to train models before evaluation (for more accurate fitness)
- Evaluates on test set to prevent overfitting
- Configurable training epochs for pre-evaluation training

## Quick Start

### Setup

Before using the genetic algorithm, make sure you have completed the setup:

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

### Basic Usage

1. Make sure the virtual environment is activated:
   ```bash
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. Run the genetic algorithm:
   ```bash
   python genetic_algorithm.py example_configs/config_genetic.json
   ```

### Minimal Configuration

```json
{
  "model": {
    "name": "genetic_nn",
    "algorithm": "SimpleNet",
    "input_size": 10,
    "hidden_sizes": [32, 16],
    "output_size": 1
  },
  "data_loading": {
    "type": "dummy",
    "n_samples": 1000
  },
  "genetic_algorithm": {
    "population_size": 50,
    "num_generations": 20
  }
}
```

All other genetic algorithm parameters will use defaults.

## Complete Configuration Reference

The genetic algorithm uses the same JSON configuration format as regular training, with an additional `genetic_algorithm` section. All regular training configuration options are also available.

### Genetic Algorithm Configuration (`genetic_algorithm` section)

**Required** - Defines genetic algorithm parameters.

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `population_size` | integer | `100` | Number of models in each generation |
| `num_generations` | integer | `50` | Number of generations to evolve |
| `elite_count` | integer | `10` | Number of best models to keep unchanged (elitism) |
| `mutation_rate` | float | `0.1` | Probability of mutating each weight (0.0 to 1.0) |
| `mutation_strength` | float | `0.1` | Standard deviation for weight mutations (Gaussian noise) |
| `crossover_rate` | float | `0.7` | Probability of crossover vs mutation only (0.0 to 1.0) |
| `selection_method` | string | `"tournament"` | Selection method: `"tournament"`, `"roulette"`, or `"rank"` |
| `tournament_size` | integer | `5` | Size of tournament for selection (only for tournament method) |
| `fitness_metric` | string | `"R2"` | Metric to use as fitness: `"R2"`, `"loss"`, or `"MAE"` |
| `generation_save_path` | string | `"generations"` | Directory to save generation data and statistics |
| `save_best_n` | integer | `5` | Save top N models from each generation |
| `save_all` | boolean | `false` | Save all models (can be very large! Use with caution) |
| `train_before_evaluation` | boolean | `false` | Train each model before evaluating fitness |
| `training_epochs` | integer | `10` | Number of epochs to train each model (if `train_before_evaluation=true`) |

### Complete Example Configuration

```json
{
  "model": {
    "name": "genetic_evolution",
    "model_version": 1,
    "algorithm": "SimpleNet",
    "input_size": 10,
    "hidden_sizes": [64, 32, 16],
    "output_size": 1,
    "activation": "ReLU"
  },
  "training": {
    "batch_size": 100,
    "epochs": 10,
    "learning_rate": 0.01,
    "seed": 42,
    "optimizer": "Adam",
    "loss_function": "MSELoss",
    "weight_decay": 0.0
  },
  "data_loading": {
    "type": "numpy",
    "X_path": "data/X_train.npy",
    "y_path": "data/y_train.npy"
  },
  "data": {
    "train_test_split": 0.8,
    "shuffle_data": true,
    "normalize_data": false
  },
  "metrics": {
    "metrics": ["MAE", "R2"],
    "threshold_value": 0.9,
    "threshold_type": "max"
  },
  "logging": {
    "log_interval": 10,
    "save_interval": 10,
    "save_path": "models",
    "log_path": "logs",
    "log_file": "genetic_algorithm.log",
    "log_level": "INFO"
  },
  "genetic_algorithm": {
    "population_size": 100,
    "num_generations": 50,
    "elite_count": 10,
    "mutation_rate": 0.1,
    "mutation_strength": 0.1,
    "crossover_rate": 0.7,
    "selection_method": "tournament",
    "tournament_size": 5,
    "fitness_metric": "R2",
    "generation_save_path": "generations",
    "save_best_n": 5,
    "save_all": false,
    "train_before_evaluation": false,
    "training_epochs": 10
  }
}
```

## Genetic Operations Explained

### Mutation

Mutation adds random noise to model weights to introduce variation.

**How it works:**
1. For each parameter in the model, generate a random number
2. If random number < `mutation_rate`, apply mutation
3. Add Gaussian noise: `weight = weight + N(0, mutation_strength²)`

**Parameters:**
- `mutation_rate` (0.0-1.0): Probability each weight gets mutated
  - `0.0` = No mutation
  - `1.0` = All weights mutated
  - Typical: `0.1` to `0.3`
- `mutation_strength` (float): Standard deviation of noise
  - Small values (0.01-0.1) = Small changes, fine-tuning
  - Large values (0.5-1.0) = Large changes, exploration
  - Typical: `0.05` to `0.2`

**Example:**
```json
{
  "genetic_algorithm": {
    "mutation_rate": 0.15,
    "mutation_strength": 0.08
  }
}
```

### Crossover

Crossover combines two parent models to create an offspring.

**How it works:**
1. Select two parent models using selection method
2. For each parameter, randomly choose value from parent 1 or parent 2 (50/50 chance)
3. Apply mutation to the resulting offspring

**Parameters:**
- `crossover_rate` (0.0-1.0): Probability of using crossover vs mutation-only
  - `0.0` = Only mutation (no crossover)
  - `1.0` = Always crossover (then mutate)
  - Typical: `0.5` to `0.8`

**Example:**
```json
{
  "genetic_algorithm": {
    "crossover_rate": 0.7
  }
}
```

### Elitism

Elitism preserves the best models unchanged across generations.

**How it works:**
1. Sort population by fitness
2. Keep top `elite_count` models unchanged
3. Generate remaining population through selection/crossover/mutation

**Parameters:**
- `elite_count` (integer): Number of best models to preserve
  - `0` = No elitism (all models can change)
  - `population_size / 10` = Typical (10% of population)
  - `population_size / 2` = Very conservative (50% preserved)

**Example:**
```json
{
  "genetic_algorithm": {
    "elite_count": 10,
    "population_size": 100
  }
}
```

## Selection Methods

### Tournament Selection (Default)

Selects the best model from a random subset.

**How it works:**
1. Randomly select `tournament_size` models from population
2. Choose the one with highest fitness

**Parameters:**
- `tournament_size` (integer): Size of tournament
  - Small (3-5) = More selection pressure, faster convergence
  - Large (10-20) = Less selection pressure, more diversity
  - Typical: `5` to `10`

**Advantages:**
- Fast and efficient
- Good balance of exploration and exploitation
- Works well for most problems

**Example:**
```json
{
  "genetic_algorithm": {
    "selection_method": "tournament",
    "tournament_size": 5
  }
}
```

### Roulette Wheel Selection

Selects models proportional to their fitness.

**How it works:**
1. Normalize fitness scores to be positive
2. Calculate selection probabilities proportional to fitness
3. Randomly select based on probabilities

**Advantages:**
- Maintains diversity well
- Good for maintaining weaker but potentially useful models
- Works well when fitness differences are significant

**Disadvantages:**
- Can be slow if fitness differences are very small
- May select poor models too often

**Example:**
```json
{
  "genetic_algorithm": {
    "selection_method": "roulette"
  }
}
```

### Rank-based Selection

Selects models based on their rank rather than absolute fitness.

**How it works:**
1. Rank all models by fitness
2. Assign selection probabilities based on rank
3. Randomly select based on rank probabilities

**Advantages:**
- Reduces impact of large fitness differences
- Good for early generations when fitness varies widely
- Prevents a few good models from dominating

**Disadvantages:**
- Less selection pressure than tournament
- May converge slower

**Example:**
```json
{
  "genetic_algorithm": {
    "selection_method": "rank"
  }
}
```

## Fitness Evaluation

### Fitness Metrics

The genetic algorithm supports three fitness metrics:

| Metric | Description | Higher is Better | Use Case |
|--------|-------------|------------------|----------|
| `R2` | R-squared (coefficient of determination) | Yes | Regression problems, interpretable |
| `loss` or `MSE` | Mean Squared Error (negative) | No* | Regression, directly optimizes loss |
| `MAE` | Mean Absolute Error (negative) | No* | Regression, robust to outliers |

*Note: For `loss` and `MAE`, the framework uses negative values so higher is always better.

**Example:**
```json
{
  "genetic_algorithm": {
    "fitness_metric": "R2"
  }
}
```

### Training Before Evaluation

You can optionally train each model before evaluating its fitness.

**Options:**
- `train_before_evaluation: false` (default): Evaluate random/untrained weights
  - Fast but less accurate fitness
  - Good for exploring weight space
  - Useful for finding good initializations
  
- `train_before_evaluation: true`: Train each model before evaluation
  - Slower but more accurate fitness
  - Better reflects actual model performance
  - Useful when you want trained models

**Parameters:**
- `train_before_evaluation` (boolean): Whether to train before evaluation
- `training_epochs` (integer): Number of epochs to train (if enabled)

**Example:**
```json
{
  "genetic_algorithm": {
    "train_before_evaluation": true,
    "training_epochs": 10
  }
}
```

**When to use each:**
- **Fast exploration**: `train_before_evaluation: false`, large population, many generations
- **Quality results**: `train_before_evaluation: true`, smaller population, fewer generations
- **Hybrid approach**: Start with `false` for many generations, then `true` for final generations

## Output and Results

### Generation Statistics

Each generation creates a statistics file: `generations/generation_N_stats.json`

**Contents:**
```json
{
  "generation": 1,
  "population_size": 100,
  "best_fitness": 0.85,
  "worst_fitness": -0.12,
  "mean_fitness": 0.42,
  "std_fitness": 0.28,
  "top_n_indices": [45, 12, 78, 3, 91]
}
```

**Fields:**
- `generation`: Generation number
- `population_size`: Number of models in generation
- `best_fitness`: Highest fitness score
- `worst_fitness`: Lowest fitness score
- `mean_fitness`: Average fitness
- `std_fitness`: Standard deviation of fitness
- `top_n_indices`: Indices of top N models (for loading)

### Saved Models

Models are saved in the `models/` directory with naming: `gen{N}_rank{M}_fitness{X}.pth`

**Naming Convention:**
- `gen{N}`: Generation number
- `rank{M}`: Rank in generation (1 = best)
- `fitness{X}`: Fitness score (formatted to 6 decimal places)

**Example filenames:**
- `gen1_rank1_fitness0.852341.pth` - Best model from generation 1
- `gen1_rank2_fitness0.823456.pth` - Second best from generation 1
- `gen5_rank1_fitness0.912345.pth` - Best model from generation 5

**Configuration:**
- `save_best_n`: Number of top models to save per generation
- `save_all`: If `true`, saves all models (use with caution - very large!)

### Log File

Detailed logging is saved to: `logs/{log_file}` (default: `genetic_algorithm.log`)

**Log Contents:**
- Generation start/end
- Fitness statistics per generation
- Model evaluation progress
- Best fitness tracking

## Best Practices

### Population Size

- **Small (20-50)**: Fast but limited diversity
- **Medium (50-100)**: Good balance (recommended)
- **Large (100-200)**: More diversity but slower
- **Very Large (200+)**: Only if you have computational resources

**Recommendation:** Start with 50-100, adjust based on results.

### Number of Generations

- **Few (10-20)**: Quick exploration
- **Medium (20-50)**: Good for most problems (recommended)
- **Many (50-100)**: Thorough exploration
- **Very Many (100+)**: Only if fitness is still improving

**Recommendation:** Start with 20-50, monitor if fitness is still improving.

### Elite Count

- **None (0)**: No preservation, maximum exploration
- **Small (5-10)**: Typical, preserves best solutions
- **Medium (10-20)**: Conservative, slower convergence
- **Large (20+)**: Very conservative, may prevent exploration

**Recommendation:** Use 10% of population size (e.g., 10 for population of 100).

### Mutation Tuning

**Exploration (High Diversity):**
```json
{
  "mutation_rate": 0.2,
  "mutation_strength": 0.15
}
```

**Exploitation (Fine-tuning):**
```json
{
  "mutation_rate": 0.05,
  "mutation_strength": 0.02
}
```

**Balanced (Recommended):**
```json
{
  "mutation_rate": 0.1,
  "mutation_strength": 0.1
}
```

### Crossover Rate

- **Low (0.3-0.5)**: More mutation, more exploration
- **Medium (0.5-0.7)**: Balanced (recommended)
- **High (0.7-0.9)**: More crossover, faster convergence

**Recommendation:** Start with 0.7, adjust based on convergence speed.

## Tips and Tuning

### For Faster Evolution (Less Accurate)

Use when you want quick results or are exploring:

```json
{
  "genetic_algorithm": {
    "population_size": 30,
    "num_generations": 20,
    "train_before_evaluation": false,
    "mutation_rate": 0.15,
    "mutation_strength": 0.1
  }
}
```

**Trade-offs:**
- Faster execution
- Less accurate fitness (untrained models)
- May miss better solutions

### For Better Results (Slower)

Use when you want high-quality models:

```json
{
  "genetic_algorithm": {
    "population_size": 100,
    "num_generations": 50,
    "train_before_evaluation": true,
    "training_epochs": 20,
    "elite_count": 15,
    "mutation_rate": 0.08,
    "mutation_strength": 0.05
  }
}
```

**Trade-offs:**
- Slower execution
- More accurate fitness (trained models)
- Better final results

### Adaptive Strategies

**Strategy 1: Two-Phase Evolution**
1. Phase 1: Fast exploration (`train_before_evaluation: false`, many generations)
2. Phase 2: Fine-tuning (`train_before_evaluation: true`, fewer generations)

**Strategy 2: Decreasing Mutation**
Start with high mutation, decrease over generations (requires code modification).

**Strategy 3: Increasing Elite Count**
Start with low elite count, increase as fitness improves (requires code modification).

### Selection Method Choice

**Tournament (Recommended for most cases):**
- Good balance of speed and quality
- Works well with default parameters
- Start here unless you have specific needs

**Roulette Wheel:**
- Use when fitness differences are significant
- Good for maintaining diversity
- May be slower

**Rank-based:**
- Use in early generations when fitness varies widely
- Good for preventing premature convergence
- Less selection pressure

### Monitoring Progress

**Key Metrics to Watch:**
1. **Best Fitness**: Should increase over generations
2. **Mean Fitness**: Should trend upward
3. **Std Fitness**: Should decrease (convergence) or stay stable (exploration)

**Signs of Good Evolution:**
- Best fitness consistently improving
- Mean fitness trending upward
- Population diversity maintained (std not too small)

**Signs of Problems:**
- Fitness plateauing early → Increase mutation or population size
- Fitness not improving → Check data, model architecture, or fitness metric
- Population converging too fast → Increase mutation rate or decrease elite count

## Integration with Framework

The genetic algorithm integrates seamlessly with the main framework:

### Supported Features

- **All Model Architectures**: SimpleNet, MLP, Linear, CNN, RNN, LSTM, GRU, Transformer
- **All Optimizers**: Adam, SGD, AdamW, RMSprop, etc. (used if `train_before_evaluation: true`)
- **All Loss Functions**: MSELoss, CrossEntropyLoss, etc. (used if `train_before_evaluation: true`)
- **All Data Loading**: NumPy, CSV, custom functions, dummy data
- **All Metrics**: MAE, MSE, RMSE, R² (can be used as fitness)
- **Same Model Format**: Models saved in same format as regular training

### Configuration Inheritance

All regular training configuration options are available:

```json
{
  "model": { /* model config */ },
  "training": { /* training config */ },
  "data_loading": { /* data config */ },
  "metrics": { /* metrics config */ },
  "logging": { /* logging config */ },
  "genetic_algorithm": { /* genetic config */ }
}
```

### Loading Evolved Models

You can load evolved models just like regular trained models:

```python
import train
import torch

# Load best model from generation 5
model = train.create_model()  # Must match architecture
checkpoint = train.load_model(model, "models/gen5_rank1_fitness0.912345.pth")
```

## Limitations and Considerations

### Computational Cost

**Time Complexity:**
- Per generation: `O(population_size × evaluation_time)`
- Total: `O(num_generations × population_size × evaluation_time)`
- With training: `O(num_generations × population_size × training_epochs × data_size)`

**Memory:**
- Stores entire population in memory
- Large models + large population = high memory usage
- Consider `save_weights_only: true` to reduce memory

**Recommendations:**
- Start with small population and generations
- Use `train_before_evaluation: false` for initial exploration
- Monitor resource usage and adjust accordingly

### Architecture Limitations

**Current Limitations:**
- Only evolves weights, not architecture
- All models must have same architecture
- Cannot evolve layer sizes, activations, etc.

**Workarounds:**
- Run separate evolutions for different architectures
- Use genetic algorithm to find good initializations, then train normally
- Manually test different architectures

### Convergence

**Potential Issues:**
- May converge to local optima
- May converge too quickly (premature convergence)
- May not converge at all (insufficient selection pressure)

**Solutions:**
- Increase mutation rate for more exploration
- Decrease elite count for more diversity
- Try different selection methods
- Increase population size

### Fitness Evaluation

**Considerations:**
- Untrained models (`train_before_evaluation: false`) may not reflect true performance
- Test set evaluation prevents overfitting but adds computational cost
- Fitness metric choice affects evolution direction

**Recommendations:**
- Use appropriate fitness metric for your problem
- Consider using validation set for fitness if you have enough data
- Monitor both fitness and actual model performance

## Example Workflows

### Workflow 1: Quick Exploration

Goal: Quickly explore weight space to find good initializations

```json
{
  "genetic_algorithm": {
    "population_size": 50,
    "num_generations": 30,
    "train_before_evaluation": false,
    "mutation_rate": 0.15,
    "crossover_rate": 0.7,
    "elite_count": 5
  }
}
```

### Workflow 2: Quality Evolution

Goal: Evolve high-quality trained models

```json
{
  "genetic_algorithm": {
    "population_size": 100,
    "num_generations": 50,
    "train_before_evaluation": true,
    "training_epochs": 15,
    "mutation_rate": 0.1,
    "crossover_rate": 0.7,
    "elite_count": 10
  }
}
```

### Workflow 3: Hybrid Approach

Goal: Fast exploration then fine-tuning

1. Run with `train_before_evaluation: false` for 40 generations
2. Load best model from generation 40
3. Run with `train_before_evaluation: true` for 10 more generations, starting from best model

## Troubleshooting

### Fitness Not Improving

**Possible Causes:**
- Mutation rate too high (too much noise)
- Mutation rate too low (not enough exploration)
- Population size too small
- Selection pressure too high

**Solutions:**
- Adjust mutation rate (try 0.05 to 0.2)
- Increase population size
- Try different selection method
- Check if data/model configuration is correct

### Evolution Too Slow

**Possible Causes:**
- `train_before_evaluation: true` with many epochs
- Large population size
- Many generations
- Large model architecture

**Solutions:**
- Set `train_before_evaluation: false` for initial runs
- Reduce population size
- Reduce number of generations
- Use smaller model architecture

### Memory Issues

**Possible Causes:**
- Large population size
- Large model architecture
- Saving all models (`save_all: true`)

**Solutions:**
- Reduce population size
- Use smaller models
- Set `save_all: false`
- Set `save_weights_only: true` in model_saving config

### Premature Convergence

**Possible Causes:**
- Elite count too high
- Mutation rate too low
- Selection pressure too high

**Solutions:**
- Reduce elite count
- Increase mutation rate
- Try rank-based selection
- Increase population diversity

---

For more information about the main framework and configuration options, see:
- `README.md` - Main documentation
- `README_CONFIG.md` - JSON configuration guide
