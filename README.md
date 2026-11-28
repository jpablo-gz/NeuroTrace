# NeuroTrace

NeuroTrace is a C++ project to recognize handwritten digits with a small neural network trained from scratch. The planned application will let a user draw a digit from 0 to 9 and see the network's prediction and scores for each digit.

## Current status

The project is building its numerical foundation. It currently includes:

- `Vector<T>`: a dynamically sized vector with checked element access, addition assignment, and terminal output.
- `Matrix<T>`: a dynamically sized matrix with checked element access and matrix-vector multiplication.
- `DenseLayer`: a fully connected layer with randomized weights, zero biases, and forward propagation using ReLU, sigmoid, tanh, or linear activation.
- A CMake target configured for C++17 and SFML 3 Graphics, intended for the future drawing interface.

The layer is implemented, but it has not yet been exercised by the application. A multi-layer network, training code, digit dataset integration, and drawing interface have not been implemented.

## Next step: use and validate the dense layer

Use `DenseLayer` from `src/main.cpp` with a small input vector and print its output. Check that the input size must match the layer's expected size and that the output contains one value per neuron. Since the layer initializes weights randomly, outputs will differ between runs; consider a way to set or seed weights when you want to compare against a hand-calculated result.

The layer's forward pass calculates:

```text
output = activation(weights * input + biases)
```

After validating one layer, build a network by connecting layers. Then implement a loss function and backpropagation, train on a labeled digit dataset, and connect the trained model to the SFML drawing interface. Normalize 28×28 grayscale pixels to the range `[0, 1]` when preparing input data. For digit classification, add Softmax at the output stage later; it operates on the full vector of class scores rather than independently on each neuron.

## Build

The project uses CMake and requires SFML 3 Graphics. From the project root:

```sh
cmake -S . -B build
cmake --build build
```

## Project goals

- Train a small neural network in C++ without relying on a pre-trained model.
- Recognize digits drawn by the user.
- Display the predicted digit and confidence scores for the other possibilities.
- Make the recognition process approachable to explore.
