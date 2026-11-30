#include "NeuralNetwork.hpp"
#include <cmath>

NeuralNetwork::NeuralNetwork(std::size_t input_size):
    input_size_(input_size),
    current_size_(input_size)
{
    if (input_size == 0){
        throw DimensionError(
            "(NeuralNetwork) El tamaño de entrada debe ser mayor a cero."
        );
    }
}

void NeuralNetwork::add_layer(std::size_t neurons, ActivationType activation){
    if (neurons == 0){
        throw DimensionError(
            "(NeuralNetwork) El numero de neuronas de una capa debe ser mayor a cero."
        );
    }
    // la nueva capa recibe de entrada la salida anterior
    layers_.push_back(DenseLayer(current_size_, neurons, activation));
    // actualizamos el tamaño de la salida actual
    current_size_ = neurons;
}

Vector<double> NeuralNetwork::forward_propagation(const Vector<double>& input) const {
    // revisamos que el tamaño del input corresponda con el tamaño esperado
    if (input.size() != input_size_){
        throw DimensionError(
            "(NeuralNetwork) El tamaño de entrada no coincide con el esperado por la red."
        );
    }

    // revisemos que la red contenga capas
    if (layers_.empty()) {
        throw InvalidInputError(
            "(NeuralNetwork) Agrega al menos una capa a la red para propagar."
        );
    }

    Vector<double> output = input;
    
    // recorremos todas las capas de la red neuronal (la salida de uno es la entrada del siguiente)
    for (const DenseLayer& layer : layers_){
        output = layer.forward(output);
    }
    
    return output;
}

std::vector<LayerData> NeuralNetwork::forward_training(const Vector<double>& input) const {
    // revisamos que el tamaño del input corresponda con el tamaño esperado
    if (input.size() != input_size_){
        throw DimensionError(
            "(NeuralNetwork) El tamaño de entrada no coincide con el esperado por la red."
        );
    }

    // revisemos que la red contenga capas
    if (layers_.empty()) {
        throw InvalidInputError(
            "(NeuralNetwork) Agrega al menos una capa a la red para propagar."
        );
    }

    Vector<double> output = input;
    // Guardamos el cache del forward de cada capa
    std::vector<LayerData> layersCache;
    layersCache.reserve(layers_.size());
    
    // recorremos todas las capas de la red neuronal (la salida de uno es la entrada del siguiente)
    for (const DenseLayer& layer : layers_){
        layersCache.push_back(layer.forward_training(output));
        output = layersCache.back().a_;
    }
    
    return layersCache;
}

Vector<double> softmax(const Vector<double>& results){

    std::size_t size = results.size();
    // sumatoria de valores exponenciales (todos resultan positivos)
    double sum = 0.0;
    for (std::size_t j = 0; j < size; j++){
        sum += exp(results[j]);
    }

    Vector<double> output = results;

    // dividimos el exponencial de cada valor para obtener probabilidad de cada resultado
    for(std::size_t i = 0; i < size; i++){
        output[i] = exp(output[i])/sum;
    }

    return output;
}

double cross_entropy (const Vector<double>& probabilities, std::size_t correct_index){
    // checamos que el indice si corresponda a un indice real del vector
    if (correct_index >= probabilities.size()){
        throw IndexError(
            "(Cross-Entropy) Indice fuera del rango del vector de probabilidades."
        );
    }
    
    // probabilidad que corresponde al valor correcto
    const double correct_p =probabilities[correct_index];

    // valor es infinito o sale del rango de 0 a 1
    if (!isfinite(correct_p) || correct_p < 0.0 || correct_p > 1.0){
        throw InvalidInputError(
            "(Cross-Entropy) La probabilidad debe ser finita, y estar entre 0 y 1."
        );
    }

    // limite inferior cercano a 0, In(0) es infinito
    constexpr double epsilon = 1e-15; // max loss = 34.54

    // si la probabilidad es menor al limite inferior, usamos el limite inferior
    const double safe_p = (correct_p < epsilon)? epsilon : correct_p;

    // calculamos perdida -In(correct_index);
    return -std::log(safe_p);
}

Vector<double> gradient_delta(const Vector<double>& probabilities, const std::size_t correct_index) {
    // tamaño de vector
    const std::size_t vec_size = probabilities.size();

    // Verifica que el indice exista en vector
    if (correct_index >= vec_size){
        throw IndexError (
            "(NeuralNetwork) correct_index no entra dentro del rango del vector."
        );
    }

    // Vector delta del tamaño de probabilities
    Vector<double> delta = probabilities;

    // delta = probabilities - one_hot en correct_index
    delta[correct_index] -= 1.0;

    return delta;
}
