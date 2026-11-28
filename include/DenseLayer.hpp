#ifndef DENSELAYER_HPP
#define DENSELAYER_HPP

// includes:
#include "Matrix.hpp"
#include "Vector.hpp"
#include "NeuroTraceError.hpp"
#include <cstddef>
#include <cmath>
#include <random>
#include <algorithm>

// tipos de activacion
enum class ActivationType {
    RELU, // si x > 0, devuelve x; de lo contrario, devuelve 0
    SIGMOID, // devuelve 1 / (1 + exp(-x)), devuelve un valor entre 0 y 1
    TANH, // devuelve tanh(x), devuelve un valor entre -1 y 1
    LINEAR // devuelve x sin cambios
};

class DenseLayer {
private:
    std::size_t input_size_; // tamaño de entrada de la red
    std::size_t neuronsCount_; // numero de neuronas contenidas
    Matrix<double> weights_; // pesos por entrada (neuronas x entradas)
    Vector<double> biases_; // sesgo por neurona (neuronas)
    ActivationType activation_; // activacion elegida

public:
    // Constructor, recibe el tamaño de entrada y el número de neuronas en la capa densa.
    DenseLayer(std::size_t input_size, std::size_t neuronsCount, ActivationType activation);

    // Método forward, realiza la propagación hacia adelante de la capa densa.
    Vector<double> forward(const Vector<double>& input) const;
};

#endif // DENSELAYER_HPP