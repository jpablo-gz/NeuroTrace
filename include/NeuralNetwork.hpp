#ifndef NEURALNETWORK_HPP
#define NEURALNETWORK_HPP

#include "DenseLayer.hpp"
#include "NeuroTraceError.hpp"
#include <cstddef>
#include <vector>

class NeuralNetwork {
private:
    // Tamaño esperado de la entrada original de la red
    std::size_t input_size_;
    // Tamaño producido por la última capa agregada (salida = numero de neuronas)
    std::size_t current_size_;
    // Capas en orden: cada capa recibe la salida de la anterior.
    std::vector<DenseLayer> layers_;

public:
    // Construye una red que espera una entrada de tamaño input_size.
    explicit NeuralNetwork(std::size_t input_size);

    // Agrega una capa densa al final de la red.
    void add_layer(std::size_t neurons, ActivationType activation);

    // Propaga la entrada por todas las capas y devuelve la salida final.
    Vector<double> forward_propagation(const Vector<double>& input) const;

    // propaga hacia delante guardando el cache de cada capa para entrenamiento
    std::vector<LayerData> forward_training(const Vector<double>& input) const;
};

// Convierte las puntuaciones de salida final en probabilidades.
Vector<double> softmax(const Vector<double>& results);

// Medicion de error de la red neuronal mediante entropia cruzada
// probabilities: vector obtenido tras softmax
// correct_index: indice del vector que representa la respuesta correcta
double cross_entropy (const Vector<double>& probabilities, std::size_t correct_index);

// Obtiene el delta de la ultima capa para obtener el cambio del gradiente
// ultima salida de red -> softmax -> gradient delta (gd = p - y) 
Vector<double> gradient_delta(const Vector<double>& probabilities, std::size_t correct_index);

#endif // NEURALNETWORK_HPP
