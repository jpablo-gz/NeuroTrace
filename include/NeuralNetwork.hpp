#ifndef NEURALNETWORK_HPP
#define NEURALNETWORK_HPP

#include "DenseLayer.hpp"
#include "NeuroTraceError.hpp"
#include <algorithm>
#include <cstddef>
#include <vector>

// Clase amiga para almacenar y cargar modelo entrenado
class ModelStorage;

class NeuralNetwork {
private:
    friend class ModelStorage; // carga y almacen de modelos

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

    // retro-propagacion, aplicado a todas las capas en orden inverso.
    // layers_cache: el cache de todas las capas tras forward_training.
    // output_delta: el delta tras gradient delta en la ultima capa de la red.
    std::vector<LayerGradients> back_propagation(const std::vector<LayerData>& layers_cache, const Vector<double>& output_delta) const;

    // se recorren las capas y se reparametrizan todos los pesos y sesgos con los gradientes obtenidos
    void update_parameters(const std::vector<LayerGradients>& layers_gradients, const double& learning_rate);

    // Entrena la red con un ejemplo y devuelve la pérdida previa a la actualización.
    double train_epoch(const Vector<double>& input, std::size_t correct_index, const double& learning_rate);
};

// Convierte las puntuaciones de salida final en probabilidades.
Vector<double> softmax(const Vector<double>& results);

// Medicion de error de la red neuronal mediante entropia cruzada
// logits: ultima salida de la red neuronal
// correct_index: indice del vector que representa la respuesta correcta
double cross_entropy (const Vector<double>& logits, std::size_t correct_index);

// Obtiene el delta de la ultima capa para obtener el cambio del gradiente
// ultima salida de red -> softmax -> gradient delta (gd = p - y) 
Vector<double> gradient_delta(const Vector<double>& probabilities, std::size_t correct_index);

#endif // NEURALNETWORK_HPP
