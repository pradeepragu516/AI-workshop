import numpy as np

# Input and output data for XOR
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])
y = np.array([[0], [1], [1], [0]])

# Network architecture
input_neurons = 2
hidden_neurons = 2
output_neurons = 1

# Random initialization
np.random.seed(42)
W1 = np.random.rand(input_neurons, hidden_neurons)
b1 = np.random.rand(1, hidden_neurons)
W2 = np.random.rand(hidden_neurons, output_neurons)
b2 = np.random.rand(1, output_neurons)

learning_rate = 0.1
epochs = 10000  # adequate for learning XOR


# Sigmoid activation and derivatives
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def sigmoid_derivative(x):
    return x * (1 - x)


# Training loop
for epoch in range(epochs):
    # Forward propagation
    hidden_input = np.dot(X, W1) + b1
    hidden_output = sigmoid(hidden_input)

    final_input = np.dot(hidden_output, W2) + b2
    final_output = sigmoid(final_input)

    # Error computation
    error = y - final_output

    # Backpropagation
    d_output = error * sigmoid_derivative(final_output)
    d_hidden = d_output.dot(W2.T) * sigmoid_derivative(hidden_output)

    # Weight updates
    W2 += hidden_output.T.dot(d_output) * learning_rate
    b2 += np.sum(d_output, axis=0, keepdims=True) * learning_rate
    W1 += X.T.dot(d_hidden) * learning_rate
    b1 += np.sum(d_hidden, axis=0, keepdims=True) * learning_rate

# Testing the trained MLP
print("\n--- Testing the Trained MLP for XOR Gate ---")
for i in range(len(X)):
    hidden_layer = sigmoid(np.dot(X[i], W1) + b1)
    output_layer = sigmoid(np.dot(hidden_layer, W2) + b2)

    # Using .item() to safely convert NumPy arrays to scalars (NumPy 1.25+ compliant)
    out_val = output_layer.item()
    print(f"Input: {X[i]} --> Output: {round(out_val)} (Actual: {out_val:.4f})")