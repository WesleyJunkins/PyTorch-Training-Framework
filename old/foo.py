"""
PyTorch Tutorial: Simple Neural Network for Linear Regression
==============================================================

This tutorial will walk you through creating a neural network that learns
to approximate a simple linear function: y = 2x + 1

Let's break this down step by step:
"""

# ============================================================================
# STEP 1: SETUP AND IMPORTS
# ============================================================================
# First, install PyTorch if you haven't already:
#   pip install torch numpy matplotlib
#
# Then import the necessary libraries:
#   - torch: The main PyTorch library for neural networks
#   - torch.nn: Neural network modules (layers, activation functions)
#   - torch.optim: Optimizers (SGD, Adam, etc.)
#   - numpy: For numerical operations and data generation
#   - matplotlib: For visualizing our results

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt


# ============================================================================
# STEP 2: CREATE SYNTHETIC DATA
# ============================================================================
# We'll generate training data that follows the pattern y = 2x + 1
# This is a simple linear relationship that our neural network should learn.
#
# Steps:
#   1. Generate random x values (input features)
#   2. Calculate corresponding y values using y = 2x + 1
#   3. Add a small amount of noise to make it more realistic
#   4. Convert to PyTorch tensors (PyTorch's data structure)

# Set random seed for reproducibility (optional, but helps with debugging)
np.random.seed(42)
torch.manual_seed(42)

# Generate 100 random x values between -3 and 3
# np.random.rand(100) gives 100 random numbers between 0 and 1
# We scale and shift to get values between -3 and 3
num_samples = 100
x_numpy = np.random.rand(num_samples) * 6 - 3  # Scale to [-3, 3]

# Calculate true y values using the function we want to learn: y = 2x + 1
y_true = 2 * x_numpy + 1

# Add small random noise to make it more realistic
# In real-world data, measurements have noise/error
noise = np.random.randn(num_samples) * 0.1  # Small Gaussian noise (std=0.1)
y_numpy = y_true + noise

# Convert numpy arrays to PyTorch tensors
# PyTorch tensors are similar to numpy arrays but can run on GPU
# We need to reshape them: (num_samples, 1) because PyTorch expects
#   (batch_size, num_features) format
x_train = torch.from_numpy(x_numpy).float().reshape(-1, 1)
y_train = torch.from_numpy(y_numpy).float().reshape(-1, 1)

print(f"Generated {num_samples} training samples")
print(f"X range: [{x_train.min():.2f}, {x_train.max():.2f}]")
print(f"Y range: [{y_train.min():.2f}, {y_train.max():.2f}]")
print(f"X shape: {x_train.shape}, Y shape: {y_train.shape}")


# ============================================================================
# STEP 3: DEFINE THE NEURAL NETWORK
# ============================================================================
# We'll create a simple neural network with:
#   - Input layer: 1 neuron (takes x value)
#   - Hidden layer(s): A few neurons with activation functions
#   - Output layer: 1 neuron (predicts y value)
#
# PyTorch uses classes that inherit from nn.Module to define networks.
# The forward() method defines how data flows through the network.

class SimpleNet(nn.Module):
    """
    A simple neural network for linear regression.
    
    Architecture:
    - Input: 1 feature (x value)
    - Hidden layer: 10 neurons with ReLU activation
    - Output: 1 value (predicted y)
    """
    
    def __init__(self):
        """
        Initialize the network layers.
        This is where we define the structure of our neural network.
        """
        # Call the parent class constructor (required in PyTorch)
        super(SimpleNet, self).__init__()
        
        # Define the layers:
        # nn.Linear(input_size, output_size) creates a fully connected layer
        # It applies: output = input * weight^T + bias
        
        # First layer: 1 input → 10 outputs (hidden layer)
        self.fc1 = nn.Linear(1, 10)
        
        # Second layer: 10 inputs → 1 output (output layer)
        self.fc2 = nn.Linear(10, 1)
        
        # Activation function: ReLU (Rectified Linear Unit)
        # ReLU(x) = max(0, x) - introduces non-linearity
        self.relu = nn.ReLU()
    
    def forward(self, x):
        """
        Define the forward pass - how data flows through the network.
        
        Args:
            x: Input tensor of shape (batch_size, 1)
        
        Returns:
            Output tensor of shape (batch_size, 1) - the prediction
        """
        # Layer 1: Input → Hidden layer
        # x shape: (batch_size, 1) → (batch_size, 10)
        x = self.fc1(x)
        
        # Apply activation function (ReLU)
        # This adds non-linearity, allowing the network to learn complex patterns
        x = self.relu(x)
        
        # Layer 2: Hidden layer → Output
        # x shape: (batch_size, 10) → (batch_size, 1)
        x = self.fc2(x)
        
        # Return the final prediction
        return x

# Create an instance of our neural network
model = SimpleNet()

# Print the model architecture to see what we built
print("\n" + "="*60)
print("Neural Network Architecture:")
print("="*60)
print(model)
print("\nModel parameters:")
for name, param in model.named_parameters():
    print(f"  {name}: {param.shape}")
print("="*60)


# ============================================================================
# STEP 4: SETUP TRAINING
# ============================================================================
# To train a neural network, we need:
#   1. Loss function: Measures how wrong our predictions are
#      - For regression: Mean Squared Error (MSE) is common
#   2. Optimizer: Adjusts the network weights to minimize loss
#      - Common choices: SGD, Adam
#   3. Learning rate: How big steps to take when updating weights

# 1. LOSS FUNCTION
# The loss function measures how far off our predictions are from the true values.
# For regression problems (predicting continuous values), Mean Squared Error (MSE) is common.
# MSE = average((prediction - true_value)²)
# Lower loss = better predictions
criterion = nn.MSELoss()
print("\nLoss function: Mean Squared Error (MSE)")

# 2. OPTIMIZER
# The optimizer adjusts the network's weights to minimize the loss.
# It uses gradients (computed during backpropagation) to update weights.
# 
# Adam optimizer is a popular choice because:
#   - It adapts the learning rate for each parameter
#   - It works well for most problems
#   - It's generally faster to converge than SGD
#
# Other common optimizers:
#   - SGD (Stochastic Gradient Descent): Simple, but may need tuning
#   - AdamW: Improved version of Adam with better weight decay
#
# Learning rate (lr): Controls how big steps we take when updating weights
#   - Too high: May overshoot the optimal solution
#   - Too low: Training will be very slow
#   - 0.01 is a good starting point for many problems
learning_rate = 0.01
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

print(f"Optimizer: Adam")
print(f"Learning rate: {learning_rate}")
print(f"Number of trainable parameters: {sum(p.numel() for p in model.parameters())}")
print("="*60)


# ============================================================================
# STEP 5: TRAINING LOOP
# ============================================================================
# The training process repeats these steps:
#   1. Forward pass: Input data → Network → Predictions
#   2. Calculate loss: Compare predictions to true values
#   3. Backward pass: Calculate gradients (how to adjust weights)
#   4. Update weights: Optimizer uses gradients to improve the model
#
# We repeat this for multiple "epochs" (full passes through the data)

# Number of training iterations (epochs)
# An epoch = one complete pass through all training data
num_epochs = 1000

print("\n" + "="*60)
print("Starting Training...")
print("="*60)

# Training loop
for epoch in range(num_epochs):
    # ============================================================
    # STEP 1: FORWARD PASS
    # ============================================================
    # Pass input data through the network to get predictions
    # This calls the forward() method we defined in SimpleNet
    predictions = model(x_train)
    
    # ============================================================
    # STEP 2: CALCULATE LOSS
    # ============================================================
    # Compare predictions to true values
    # Loss tells us how wrong our predictions are
    loss = criterion(predictions, y_train)
    
    # ============================================================
    # STEP 3: BACKWARD PASS (BACKPROPAGATION)
    # ============================================================
    # Clear gradients from previous iteration
    # Gradients accumulate by default, so we need to zero them out
    optimizer.zero_grad()
    
    # Calculate gradients (derivatives) for all parameters
    # This tells us how to adjust each weight to reduce the loss
    # The backward() function uses the chain rule from calculus
    loss.backward()
    
    # ============================================================
    # STEP 4: UPDATE WEIGHTS
    # ============================================================
    # Optimizer uses the gradients to update model parameters
    # It takes a step in the direction that reduces the loss
    # The step size is controlled by the learning rate
    optimizer.step()
    
    # ============================================================
    # MONITORING PROGRESS
    # ============================================================
    # Print progress every 100 epochs to see how training is going
    # loss.item() converts the tensor to a Python number
    if (epoch + 1) % 100 == 0:
        print(f'Epoch [{epoch+1:4d}/{num_epochs}], Loss: {loss.item():.6f}')

print("="*60)
print("Training Complete!")
print(f"Final Loss: {loss.item():.6f}")
print("="*60)


# ============================================================================
# STEP 6: TESTING AND EVALUATION
# ============================================================================
# After training, we should:
#   1. Test on new data (data the model hasn't seen)
#   2. Visualize the predictions vs. true values
#   3. Check how close our learned function is to y = 2x + 1

print("\n" + "="*60)
print("Testing the Model...")
print("="*60)

# ============================================================
# GENERATE TEST DATA
# ============================================================
# Create new data points that the model hasn't seen during training
# This tests if the model learned the general pattern, not just memorized
# the training data

# Generate evenly spaced x values for smooth visualization
# We'll use more points and a slightly different range to test generalization
num_test_samples = 50
x_test_numpy = np.linspace(-3.5, 3.5, num_test_samples)  # Evenly spaced from -3.5 to 3.5

# Calculate true y values using the function we want to learn: y = 2x + 1
y_test_true = 2 * x_test_numpy + 1

# Convert to PyTorch tensors
x_test = torch.from_numpy(x_test_numpy).float().reshape(-1, 1)
y_test = torch.from_numpy(y_test_true).float().reshape(-1, 1)

print(f"Generated {num_test_samples} test samples")
print(f"Test X range: [{x_test.min():.2f}, {x_test.max():.2f}]")

# ============================================================
# SET MODEL TO EVALUATION MODE
# ============================================================
# model.eval() sets the model to evaluation mode
# This disables features like dropout and batch normalization updates
# that are only used during training
model.eval()

# ============================================================
# MAKE PREDICTIONS
# ============================================================
# torch.no_grad() disables gradient computation
# We don't need gradients for inference (making predictions)
# This saves memory and speeds up computation
with torch.no_grad():
    # Pass test data through the trained model
    y_pred = model(x_test)

# Convert predictions back to numpy for easier handling
y_pred_numpy = y_pred.numpy().flatten()
y_test_numpy = y_test.numpy().flatten()

# ============================================================
# CALCULATE TEST LOSS
# ============================================================
# Measure how well the model performs on unseen data
test_loss = criterion(y_pred, y_test)
print(f"\nTest Loss: {test_loss.item():.6f}")

# ============================================================
# EVALUATE PERFORMANCE
# ============================================================
# Calculate additional metrics to understand model performance

# Mean Absolute Error (MAE) - average absolute difference
mae = torch.mean(torch.abs(y_pred - y_test)).item()
print(f"Mean Absolute Error: {mae:.6f}")

# Calculate R² score (coefficient of determination)
# R² = 1 - (sum of squared residuals) / (sum of squared deviations from mean)
# R² close to 1.0 means the model explains most of the variance
ss_res = torch.sum((y_test - y_pred) ** 2).item()
ss_tot = torch.sum((y_test - torch.mean(y_test)) ** 2).item()
r_squared = 1 - (ss_res / ss_tot)
print(f"R² Score: {r_squared:.6f}")

# Check how close we are to the true function parameters
# For y = 2x + 1, we want slope ≈ 2 and intercept ≈ 1
# We can estimate this by fitting a line to our predictions
# (This is a simple check - in practice, you'd analyze the learned weights)
print("\n" + "-"*60)
print("Performance Summary:")
print(f"  Test Loss (MSE): {test_loss.item():.6f}")
print(f"  Mean Absolute Error: {mae:.6f}")
print(f"  R² Score: {r_squared:.6f}")
print(f"  (R² close to 1.0 = good fit)")
print("="*60)


# ============================================================================
# STEP 7: VISUALIZATION
# ============================================================================
# Visualize:
#   - Training data points
#   - Model predictions
#   - True function (y = 2x + 1)
#
# This helps us see if the model learned the pattern correctly.

print("\n" + "="*60)
print("Creating Visualization...")
print("="*60)

# Create a figure with a specific size
plt.figure(figsize=(12, 8))

# ============================================================
# PLOT 1: Training Data (Scatter Points)
# ============================================================
# Show the actual training data points with noise
plt.scatter(x_numpy, y_numpy, 
           alpha=0.6,           # Transparency (0-1)
           s=50,                # Size of points
           c='blue',            # Color
           label='Training Data (with noise)',
           edgecolors='black',  # Edge color for better visibility
           linewidths=0.5)

# ============================================================
# PLOT 2: Model Predictions (Line)
# ============================================================
# Show what our trained neural network predicts
# Sort by x values for smooth line plotting
sorted_indices = np.argsort(x_test_numpy)
x_sorted = x_test_numpy[sorted_indices]
y_pred_sorted = y_pred_numpy[sorted_indices]

plt.plot(x_sorted, y_pred_sorted, 
        'r-',                  # Red solid line
        linewidth=2.5,         # Line thickness
        label=f'Model Predictions (R² = {r_squared:.4f})',
        alpha=0.8)

# ============================================================
# PLOT 3: True Function (Reference Line)
# ============================================================
# Show the true function y = 2x + 1 that we want to learn
x_true = np.linspace(-4, 4, 100)  # Smooth line for true function
y_true_line = 2 * x_true + 1

plt.plot(x_true, y_true_line, 
        'g--',                 # Green dashed line
        linewidth=2,           # Line thickness
        label='True Function: y = 2x + 1',
        alpha=0.7)

# ============================================================
# FORMATTING AND LABELS
# ============================================================
plt.xlabel('X', fontsize=14, fontweight='bold')
plt.ylabel('Y', fontsize=14, fontweight='bold')
plt.title('Neural Network Learning: y = 2x + 1', 
         fontsize=16, fontweight='bold', pad=20)
plt.grid(True, alpha=0.3, linestyle='--')  # Add grid for easier reading
plt.legend(loc='best', fontsize=12, framealpha=0.9)  # Add legend

# Set axis limits to show the full range nicely
plt.xlim(-4, 4)
plt.ylim(-6, 10)

# Add text box with performance metrics
textstr = f'Performance Metrics:\n'
textstr += f'MSE: {test_loss.item():.6f}\n'
textstr += f'MAE: {mae:.6f}\n'
textstr += f'R²: {r_squared:.6f}'

# Place text box in upper left corner
plt.text(0.02, 0.98, textstr, 
        transform=plt.gca().transAxes,
        fontsize=10,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

# Adjust layout to prevent label cutoff
plt.tight_layout()

# Save the figure
plt.savefig('neural_network_results.png', dpi=300, bbox_inches='tight')
print("Plot saved as 'neural_network_results.png'")

# Display the plot
plt.show()

print("\n" + "="*60)
print("Visualization Complete!")
print("="*60)
print("\nWhat to look for in the plot:")
print("  ✓ Model predictions (red line) should closely follow the true function (green dashed line)")
print("  ✓ Training data points (blue dots) should be scattered around both lines")
print("  ✓ If the red and green lines overlap, the model learned the pattern well!")
print("="*60)

