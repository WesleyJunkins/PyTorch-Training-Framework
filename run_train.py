"""
Training Runner with JSON Configuration
=======================================

This script reads configuration from JSON files and runs training.
Each JSON file specifies all training parameters and data sources.

Usage:
    python run_train.py config.json
    python run_train.py configs/model1.json
    python run_train.py configs/*.json  # Run multiple configs

The JSON file should contain all configuration parameters and data loading settings.
"""

import sys
import os
import json
import numpy as np
import torch
import glob
import argparse

# Import the train module
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train

# ============================================================================
# JSON CONFIGURATION LOADER
# ============================================================================

def load_config_from_json(json_path):
    """
    Load configuration from a JSON file.
    
    Args:
        json_path: Path to JSON configuration file
    
    Returns:
        Dictionary containing all configuration values
    """
    with open(json_path, 'r') as f:
        config = json.load(f)
    return config

def apply_config_to_train(config):
    """
    Apply JSON configuration to train.py global variables.
    
    Args:
        config: Dictionary of configuration values from JSON
    """
    # Model Configuration
    if 'model' in config:
        m = config['model']
        train.MODEL_VERSION = m.get('model_version', train.MODEL_VERSION)
        train.MODEL_NAME = m.get('name', train.MODEL_NAME)  # Model name for filenames
        train.ALGORITHM = m.get('algorithm', train.ALGORITHM)
        train.INPUT_SIZE = m.get('input_size', train.INPUT_SIZE)
        train.HIDDEN_SIZES = m.get('hidden_sizes', train.HIDDEN_SIZES)
        train.OUTPUT_SIZE = m.get('output_size', train.OUTPUT_SIZE)
        train.ACTIVATION = m.get('activation', train.ACTIVATION)
    
    # CNN Configuration
    if 'cnn' in config:
        cnn = config['cnn']
        train.CNN_INPUT_CHANNELS = cnn.get('input_channels', train.CNN_INPUT_CHANNELS)
        train.CNN_OUTPUT_CHANNELS = cnn.get('output_channels', train.CNN_OUTPUT_CHANNELS)
        train.CNN_KERNEL_SIZES = cnn.get('kernel_sizes', train.CNN_KERNEL_SIZES)
        train.CNN_STRIDES = cnn.get('strides', train.CNN_STRIDES)
        train.CNN_PADDING = cnn.get('padding', train.CNN_PADDING)
        train.CNN_POOL_KERNEL = cnn.get('pool_kernel', train.CNN_POOL_KERNEL)
        train.CNN_DROPOUT = cnn.get('dropout', train.CNN_DROPOUT)
    
    # RNN/LSTM/GRU Configuration
    if 'rnn' in config:
        rnn = config['rnn']
        train.RNN_HIDDEN_SIZE = rnn.get('hidden_size', train.RNN_HIDDEN_SIZE)
        train.RNN_NUM_LAYERS = rnn.get('num_layers', train.RNN_NUM_LAYERS)
        train.RNN_BIDIRECTIONAL = rnn.get('bidirectional', train.RNN_BIDIRECTIONAL)
        train.RNN_DROPOUT = rnn.get('dropout', train.RNN_DROPOUT)
        train.RNN_SEQUENCE_LENGTH = rnn.get('sequence_length', train.RNN_SEQUENCE_LENGTH)
    
    # Transformer Configuration
    if 'transformer' in config:
        tf = config['transformer']
        train.TRANSFORMER_D_MODEL = tf.get('d_model', train.TRANSFORMER_D_MODEL)
        train.TRANSFORMER_NHEAD = tf.get('nhead', train.TRANSFORMER_NHEAD)
        train.TRANSFORMER_NUM_LAYERS = tf.get('num_layers', train.TRANSFORMER_NUM_LAYERS)
        train.TRANSFORMER_DIM_FEEDFORWARD = tf.get('dim_feedforward', train.TRANSFORMER_DIM_FEEDFORWARD)
        train.TRANSFORMER_DROPOUT = tf.get('dropout', train.TRANSFORMER_DROPOUT)
        train.TRANSFORMER_MAX_SEQ_LEN = tf.get('max_seq_len', train.TRANSFORMER_MAX_SEQ_LEN)
    
    # Training Configuration
    if 'training' in config:
        tr = config['training']
        train.BATCH_SIZE = tr.get('batch_size', train.BATCH_SIZE)
        train.EPOCHS = tr.get('epochs', train.EPOCHS)
        train.LEARNING_RATE = tr.get('learning_rate', train.LEARNING_RATE)
        train.SEED = tr.get('seed', train.SEED)
        train.OPTIMIZER = tr.get('optimizer', train.OPTIMIZER)
        train.LOSS_FUNCTION = tr.get('loss_function', train.LOSS_FUNCTION)
        train.WEIGHT_DECAY = tr.get('weight_decay', train.WEIGHT_DECAY)
        train.MOMENTUM = tr.get('momentum', train.MOMENTUM)
        train.NESTEROV = tr.get('nesterov', train.NESTEROV)
        train.BETAS = tuple(tr.get('betas', list(train.BETAS)))
        train.EPS = tr.get('eps', train.EPS)
        train.AMSGRAD = tr.get('amsgrad', train.AMSGRAD)
        train.ALPHA = tr.get('alpha', train.ALPHA)
        train.CENTERED = tr.get('centered', train.CENTERED)
        train.RHO = tr.get('rho', train.RHO)
        train.LR_DECAY = tr.get('lr_decay', train.LR_DECAY)
    
    # Metrics Configuration
    if 'metrics' in config:
        met = config['metrics']
        train.METRICS = met.get('metrics', train.METRICS)
        train.METRICS_THRESHOLD_VALUE = met.get('threshold_value', train.METRICS_THRESHOLD_VALUE)
        train.METRICS_THRESHOLD_TYPE = met.get('threshold_type', train.METRICS_THRESHOLD_TYPE)
    
    # Data Configuration
    if 'data' in config:
        d = config['data']
        train.TRAIN_TEST_SPLIT = d.get('train_test_split', train.TRAIN_TEST_SPLIT)
        train.SHUFFLE_DATA = d.get('shuffle_data', train.SHUFFLE_DATA)
        train.NORMALIZE_DATA = d.get('normalize_data', train.NORMALIZE_DATA)
    
    # Early Stopping Configuration
    if 'early_stopping' in config:
        es = config['early_stopping']
        train.EARLY_STOPPING = es.get('enabled', train.EARLY_STOPPING)
        train.EARLY_STOPPING_PATIENCE = es.get('patience', train.EARLY_STOPPING_PATIENCE)
        train.EARLY_STOPPING_METRIC = es.get('metric', train.EARLY_STOPPING_METRIC)
        train.EARLY_STOPPING_MIN_DELTA = es.get('min_delta', train.EARLY_STOPPING_MIN_DELTA)
    
    # Logging Configuration
    if 'logging' in config:
        log = config['logging']
        train.LOG_INTERVAL = log.get('log_interval', train.LOG_INTERVAL)
        train.SAVE_INTERVAL = log.get('save_interval', train.SAVE_INTERVAL)
        train.SAVE_PATH = log.get('save_path', train.SAVE_PATH)
        train.LOG_PATH = log.get('log_path', train.LOG_PATH)
        # Handle log_file - use provided value or generate from model name/version
        log_file = log.get('log_file')
        if log_file is None:
            # Generate log file name from model name or version
            if train.MODEL_NAME:
                train.LOG_FILE = f"train_{train.MODEL_NAME}.log"
            else:
                train.LOG_FILE = f"train_{train.MODEL_VERSION}.log"
        else:
            train.LOG_FILE = log_file
        train.LOG_LEVEL = log.get('log_level', train.LOG_LEVEL)
        train.LOG_FORMAT = log.get('log_format', train.LOG_FORMAT)
        train.LOG_DATE_FORMAT = log.get('log_date_format', train.LOG_DATE_FORMAT)
        train.LOG_FILE_MAX_BYTES = log.get('log_file_max_bytes', train.LOG_FILE_MAX_BYTES)
        train.LOG_FILE_BACKUP_COUNT = log.get('log_file_backup_count', train.LOG_FILE_BACKUP_COUNT)
    else:
        # Ensure LOG_FILE is set even if logging section is missing
        if train.MODEL_NAME:
            train.LOG_FILE = f"train_{train.MODEL_NAME}.log"
        else:
            train.LOG_FILE = f"train_{train.MODEL_VERSION}.log"
    
    # Device Configuration
    if 'device' in config:
        dev = config['device']
        if dev.get('force_device'):
            train.DEVICE = torch.device(dev['force_device'])
    
    # Model Saving/Loading Configuration
    if 'model_saving' in config:
        ms = config['model_saving']
        train.SAVE_FORMAT = ms.get('save_format', train.SAVE_FORMAT)
        train.SAVE_WEIGHTS_ONLY = ms.get('save_weights_only', train.SAVE_WEIGHTS_ONLY)
        train.LOAD_WEIGHTS_ONLY = ms.get('load_weights_only', train.LOAD_WEIGHTS_ONLY)
        train.PICKLE_PROTOCOL = ms.get('pickle_protocol', train.PICKLE_PROTOCOL)

def load_data_from_config(config):
    """
    Load data based on configuration in JSON file.
    
    Args:
        config: Dictionary containing data configuration
    
    Returns:
        X, y: Input features and target values
    """
    data_config = config.get('data_loading', {})
    data_type = data_config.get('type', 'dummy')  # 'dummy', 'numpy', 'csv', 'custom'
    
    if data_type == 'dummy':
        # Generate dummy data
        n_samples = data_config.get('n_samples', 1000)
        X = np.random.randn(n_samples, train.INPUT_SIZE).astype(np.float32)
        y = (2 * X.sum(axis=1) + 1 + np.random.randn(n_samples) * 0.1).astype(np.float32)
        y = y.reshape(-1, 1)
        print(f"Generated dummy data: {n_samples} samples")
        
    elif data_type == 'numpy':
        # Load from NumPy files
        X_path = data_config.get('X_path')
        y_path = data_config.get('y_path')
        if not X_path or not y_path:
            raise ValueError("numpy data type requires 'X_path' and 'y_path' in data_loading config")
        X = np.load(X_path).astype(np.float32)
        y = np.load(y_path).astype(np.float32)
        if len(y.shape) == 1:
            y = y.reshape(-1, 1)
        print(f"Loaded data from NumPy files: X from {X_path}, y from {y_path}")
        
    elif data_type == 'csv':
        # Load from CSV file
        import pandas as pd
        csv_path = data_config.get('csv_path')
        X_columns = data_config.get('X_columns', [])
        y_column = data_config.get('y_column')
        
        if not csv_path:
            raise ValueError("csv data type requires 'csv_path' in data_loading config")
        if not X_columns or not y_column:
            raise ValueError("csv data type requires 'X_columns' and 'y_column' in data_loading config")
        
        df = pd.read_csv(csv_path)
        X = df[X_columns].values.astype(np.float32)
        y = df[y_column].values.astype(np.float32)
        if len(y.shape) == 1:
            y = y.reshape(-1, 1)
        print(f"Loaded data from CSV: {csv_path}")
        
    elif data_type == 'custom':
        # Custom data loading function (specified as string to import)
        custom_func = data_config.get('custom_function')
        if not custom_func:
            raise ValueError("custom data type requires 'custom_function' in data_loading config")
        
        # Import and call custom function
        module_path, func_name = custom_func.rsplit('.', 1)
        module = __import__(module_path, fromlist=[func_name])
        func = getattr(module, func_name)
        X, y = func()
        print(f"Loaded data using custom function: {custom_func}")
        
    else:
        raise ValueError(f"Unknown data type: {data_type}. Must be 'dummy', 'numpy', 'csv', or 'custom'")
    
    return X, y

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def run_training_from_config(config_path):
    """
    Run training using configuration from a JSON file.
    
    Args:
        config_path: Path to JSON configuration file
    """
    print("="*60)
    print(f"Loading configuration from: {config_path}")
    print("="*60)
    
    # Load configuration
    config = load_config_from_json(config_path)
    
    # Apply configuration to train module
    apply_config_to_train(config)
    
    # Ensure LOG_FILE is always set (fallback)
    if not hasattr(train, 'LOG_FILE') or train.LOG_FILE is None:
        if train.MODEL_NAME:
            train.LOG_FILE = f"train_{train.MODEL_NAME}.log"
        else:
            train.LOG_FILE = f"train_{train.MODEL_VERSION}.log"
    
    # Print configuration summary
    print(f"\nConfiguration Summary:")
    if train.MODEL_NAME:
        print(f"  Model Name: {train.MODEL_NAME}")
    print(f"  Algorithm: {train.ALGORITHM}")
    print(f"  Optimizer: {train.OPTIMIZER}")
    print(f"  Loss Function: {train.LOSS_FUNCTION}")
    print(f"  Activation: {train.ACTIVATION}")
    print(f"  Device: {train.DEVICE}")
    print(f"  Epochs: {train.EPOCHS}")
    print(f"  Batch Size: {train.BATCH_SIZE}")
    print(f"  Learning Rate: {train.LEARNING_RATE}")
    print(f"  Model Version: {train.MODEL_VERSION}")
    print("="*60)
    print("\nLoading data...")
    
    # Load data based on configuration
    X, y = load_data_from_config(config)
    print(f"Data loaded: X shape = {X.shape}, y shape = {y.shape}")
    print("\nStarting training...\n")
    
    try:
        # Setup
        train.setup_seed(train.SEED)
        train.setup_directories()
        logger = train.setup_logging()
        
        logger.info("="*60)
        logger.info("Training Template Started")
        logger.info("="*60)
        logger.info(f"Configuration file: {config_path}")
        logger.info(f"Model Version: {train.MODEL_VERSION}")
        logger.info(f"Device: {train.DEVICE}")
        
        # Prepare data
        logger.info("Preparing data...")
        train_loader, test_loader, data_stats = train.prepare_data(X, y)
        
        # Create model
        model = train.create_model()
        
        # Setup optimizer and loss
        optimizer = train.get_optimizer(model)
        criterion = train.get_loss_function()
        
        logger.info(f"Optimizer: {train.OPTIMIZER}, Loss: {train.LOSS_FUNCTION}")
        
        # Train
        history = train.train_model(model, train_loader, test_loader, criterion, optimizer)
        
        # Final evaluation
        logger.info("Performing final evaluation...")
        final_loss, final_metrics, predictions, targets = train.evaluate(
            model, test_loader, criterion
        )
        
        logger.info("="*60)
        logger.info("Final Results:")
        logger.info(f"Test Loss: {final_loss:.6f}")
        for metric_name, metric_value in final_metrics.items():
            logger.info(f"{metric_name}: {metric_value:.6f}")
        logger.info("="*60)
        
        # Save final model
        train.save_model(model, train.EPOCHS, final_loss, final_metrics, suffix="_final")
        
        logger.info("Training completed successfully!")
        print("\n" + "="*60)
        print("✓ TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"\nResults saved:")
        print(f"  - Log file: {train.LOG_PATH}/{train.LOG_FILE}")
        print(f"  - Model checkpoints: {train.SAVE_PATH}/")
        return history
        
    except Exception as e:
        print("\n" + "="*60)
        print("✗ TRAINING FAILED: Error occurred")
        print("="*60)
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

def main():
    """Main function to handle command-line arguments and run training."""
    parser = argparse.ArgumentParser(
        description='Run PyTorch training from JSON configuration files',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_train.py config.json
  python run_train.py configs/model1.json
  python run_train.py configs/*.json  # Run multiple configs
        """
    )
    parser.add_argument(
        'config_files',
        nargs='+',
        help='Path(s) to JSON configuration file(s). Can use glob patterns like configs/*.json'
    )
    
    args = parser.parse_args()
    
    # Expand glob patterns
    config_files = []
    for pattern in args.config_files:
        if '*' in pattern or '?' in pattern:
            config_files.extend(glob.glob(pattern))
        else:
            config_files.append(pattern)
    
    # Remove duplicates and sort
    config_files = sorted(list(set(config_files)))
    
    if not config_files:
        print("Error: No configuration files found!")
        sys.exit(1)
    
    print(f"Found {len(config_files)} configuration file(s) to process\n")
    
    # Run training for each config file
    for i, config_file in enumerate(config_files, 1):
        if not os.path.exists(config_file):
            print(f"Warning: Config file not found: {config_file}")
            continue
        
        print(f"\n{'='*60}")
        print(f"Processing config {i}/{len(config_files)}: {config_file}")
        print(f"{'='*60}\n")
        
        try:
            run_training_from_config(config_file)
        except Exception as e:
            print(f"\n✗ Failed to process {config_file}: {str(e)}")
            if len(config_files) > 1:
                print("Continuing with next config file...\n")
                continue
            else:
                raise
    
    print(f"\n{'='*60}")
    print(f"✓ Processed {len(config_files)} configuration file(s)")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
