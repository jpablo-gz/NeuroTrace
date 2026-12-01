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

// para retropropagacion ocupamos guardar los pasos intermedios de la capa: x, z y a
struct LayerData {
    Vector<double> x_; // valores de entrada a la capa
    Vector<double> z_; // valores sesgados antes de la activacion
    Vector<double> a_; // valores sesgados despues de la activacion
};

// Estructura para devolver gradientes en Back propagation
struct LayerGradients {
    Matrix<double> d_weights_;
    Vector<double> d_biases_;
};

// Estructura para agrupar gradientes de la capa y de la entrada
struct LayerBackData {
    LayerGradients gradients_;
    Vector<double> input_gradient_;
};

// Clase amiga para almacenar y cargar modelo entrenado
class ModelStorage;

class DenseLayer {
private:
    friend class ModelStorage; // carga y almacen de modelos

    std::size_t input_size_; // tamaño de entrada de la red
    std::size_t neuronsCount_; // numero de neuronas contenidas
    Matrix<double> weights_; // pesos por entrada (neuronas x entradas)
    Vector<double> biases_; // sesgo por neurona (neuronas)
    ActivationType activation_; // activacion elegida

    // obtenemos la derivada de la activacion para una sola neurona
    double activation_derivative(double z, double a) const;

public:
    // Constructor, recibe el tamaño de entrada y el número de neuronas en la capa densa.
    DenseLayer(std::size_t input_size, std::size_t neuronsCount, ActivationType activation);

    // Metodo de prediccion
    // Método forward, realiza la propagación hacia adelante de la capa densa.
    Vector<double> forward(const Vector<double>& input) const;

    // Metodo forward de entrenamiento
    // guarda x, z y a para poder re-ajustar parametros con gradientes
    LayerData forward_training(const Vector<double>& input) const;

    // calculamos los gradientes de los pesos y sesgos con el delta de la capa siguiente
    // solo calcula gradientes, no los aplica a los pesos y sesgos de la capa.
    LayerGradients calculate_gradients(const LayerData& cache, const Vector<double>& delta) const;

    // recibe los gradientes de la siguiente capa para calcular sus propios y devolver los gradientes de entrada a la capa anterior.
    LayerBackData backward(const LayerData& cache, const Vector<double>& gradient_next) const;

    // devuelve el numero de neuronas de la capa
    std::size_t get_neuronsCount() const{ return neuronsCount_; }

    // aplica los gradientes calculados a pesos y sesgos
    void re_parameterize(const LayerGradients& gradients, const double& learning_rate);
};

#endif // DENSELAYER_HPP

/*
Recorrido de retro-propagacion:
1.- se calcula el delta final con gradient delta.
2.- se llama a "backward" en la capa de salida, devuelve los gradientes de esa capa, y los de la salida de la capa anterior.
3.- cada capa oculta debe de llamar a "backward" de igual manera. -> el ciclo lo maneja NeuralNetwork.
*/