#!/bin/bash

# PyTorch Training Framework Setup Script
# This script sets up the virtual environment, installs dependencies, and creates necessary directories

set -e  # Exit on error

echo "=========================================="
echo "PyTorch Training Framework Setup"
echo "=========================================="
echo ""

# Get the current working directory (where the user is running the script from)
# The user should be in the PyTorch Training Framework directory
PROJECT_DIR="$(pwd)"

echo "Project directory: $PROJECT_DIR"
echo ""

# Check if Python 3 is available
if ! command -v python3 &> /dev/null; then
    echo "Error: python3 is not installed. Please install Python 3.7 or higher."
    exit 1
fi

PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
echo "Found Python: $PYTHON_VERSION"
echo ""

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

echo ""

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate
echo "✓ Virtual environment activated"
echo ""

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip --quiet
echo "✓ pip upgraded"
echo ""

# Install requirements
echo "Installing dependencies from requirements.txt..."
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
    echo "✓ Dependencies installed from project requirements.txt"
elif [ -f "setup/requirements.txt" ]; then
    pip install -r setup/requirements.txt
    echo "✓ Dependencies installed from setup/requirements.txt"
else
    echo "Warning: requirements.txt not found. Installing default packages..."
    pip install numpy matplotlib torch pandas
    echo "✓ Default dependencies installed"
fi
echo ""

# Create necessary directories
echo "Creating project directories..."
mkdir -p configs
mkdir -p generations
mkdir -p logs
mkdir -p models
echo "✓ Directories created: configs, generations, logs, models"
echo ""

# Summary
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "Virtual environment: $PROJECT_DIR/venv"
echo "Directories created: configs, generations, logs, models"
echo ""

# Check if script was sourced or executed
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    # Script was executed (not sourced)
    echo "⚠️  NOTE: This script was executed, so the virtual environment"
    echo "   activation only applies within the script's execution."
    echo ""
    echo "   To activate the virtual environment in your current shell, run:"
    echo "     source venv/bin/activate"
    echo ""
    echo "   OR, next time, source this script instead of executing it:"
    echo "     source setup/setup.sh"
    echo ""
else
    # Script was sourced
    echo "✓ Virtual environment is now active in your current shell!"
    echo ""
    echo "   To deactivate later, run:"
    echo "     deactivate"
    echo ""
fi

echo "You can now start using the framework!"
echo "Example: python run_train.py example_configs/config_example.json"
echo ""

