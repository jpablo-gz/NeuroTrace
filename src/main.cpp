#include <cstddef>
#include <iostream>
#include <vector>

#include "DenseLayer.hpp"
#include "NeuralNetwork.hpp"

// Test calculo de gradientes

int main() {
    const Vector<double> input{0.2, 0.7, 0.4};
    const std::size_t correct_index = 1;

    // Una capa para imprimir y revisar sus gradientes.
    DenseLayer layer(3, 3, ActivationType::LINEAR);

    const LayerData layerCache = layer.forward_training(input);
    const Vector<double> probabilities = softmax(layerCache.z_);
    const double loss = cross_entropy(probabilities, correct_index);
    const Vector<double> delta = gradient_delta(probabilities, correct_index);

    const LayerGradients gradients = layer.calculate_gradients(layerCache, delta);

    std::cout << "=== Una capa densa ===\n";
    std::cout << "Entrada x: " << layerCache.x_ << '\n';
    std::cout << "Logits z: " << layerCache.z_ << '\n';
    std::cout << "Salida a: " << layerCache.a_ << '\n';
    std::cout << "Probabilidades: " << probabilities << '\n';
    std::cout << "Indice correcto: " << correct_index << '\n';
    std::cout << "Entropia cruzada: " << loss << '\n';
    std::cout << "Delta: " << delta << '\n';
    std::cout << "Gradientes de pesos:\n" << gradients.d_weights_;
    std::cout << "Gradientes de sesgos: " << gradients.d_biases_ << '\n';

    // Una red para revisar que forward_training guarde un caché por capa.
    NeuralNetwork network(3);
    network.add_layer(4, ActivationType::RELU);
    network.add_layer(3, ActivationType::LINEAR);

    const std::vector<LayerData> networkCaches = network.forward_training(input);

    std::cout << "\n=== Cachés de NeuralNetwork ===\n";
    for (std::size_t i = 0; i < networkCaches.size(); ++i) {
        std::cout << "Capa " << i << ":\n";
        std::cout << "  x: " << networkCaches[i].x_ << '\n';
        std::cout << "  z: " << networkCaches[i].z_ << '\n';
        std::cout << "  a: " << networkCaches[i].a_ << '\n';
    }

    const Vector<double> networkProbabilities =
        softmax(networkCaches.back().z_);
    const double networkLoss =
        cross_entropy(networkProbabilities, correct_index);
    const Vector<double> networkDelta =
        gradient_delta(networkProbabilities, correct_index);

    std::cout << "Logits finales: " << networkCaches.back().z_ << '\n';
    std::cout << "Probabilidades finales: "
              << networkProbabilities << '\n';
    std::cout << "Entropia cruzada de la red: "
              << networkLoss << '\n';
    std::cout << "Delta de salida de la red: "
              << networkDelta << '\n';

    return 0;
}