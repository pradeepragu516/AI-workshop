import numpy as np

def sigmoid(x):
    """Sigmoid activation function: 1 / (1 + exp(-x))"""
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    """Derivative of the sigmoid function (used in backpropagation)"""
    return x * (1 - x)

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([
    [0],
    [1],
    [1],
    [0]
])

np.random.seed(42)  
epochs = 10000   
learning_rate = 0.1 


input_neurons = 2
hidden_neurons = 4
output_neurons = 1

weights_hidden = np.random.uniform(size=(input_neurons, hidden_neurons))
bias_hidden = np.random.uniform(size=(1, hidden_neurons))

weights_output = np.random.uniform(size=(hidden_neurons, output_neurons))
bias_output = np.random.uniform(size=(1, output_neurons))

print("Starting training...")

for epoch in range(epochs):
    
    hidden_layer_input = np.dot(X, weights_hidden) + bias_hidden
    hidden_layer_output = sigmoid(hidden_layer_input)

    output_layer_input = np.dot(hidden_layer_output, weights_output) + bias_output
    predicted_output = sigmoid(output_layer_input)

    
    error = y - predicted_output


    d_predicted_output = error * sigmoid_derivative(predicted_output)

    error_hidden_layer = d_predicted_output.dot(weights_output.T)
    

    d_hidden_layer = error_hidden_layer * sigmoid_derivative(hidden_layer_output)

    weights_output += hidden_layer_output.T.dot(d_predicted_output) * learning_rate
    bias_output += np.sum(d_predicted_output, axis=0, keepdims=True) * learning_rate

    weights_hidden += X.T.dot(d_hidden_layer) * learning_rate
    bias_hidden += np.sum(d_hidden_layer, axis=0, keepdims=True) * learning_rate

    if epoch % 1000 == 0:
        loss = np.mean(np.square(error))
        print(f"Epoch {epoch} Loss: {loss:.4f}")

print("Training finished.")

print("\n--- Model Predictions ---")
rounded_predictions = (predicted_output > 0.5).astype(int)

for i in range(len(X)):
    print(f"Input: {X[i]} | Expected: {y[i][0]} | Predicted: {rounded_predictions[i][0]}")