#include "NeuralNetwork.hpp"
#include <iostream>

int main() {
    NeuralNetwork network(3);

    // Tres clases de salida; LINEAR en la última capa para producir logits.
    network.add_layer(5, ActivationType::RELU);
    network.add_layer(3, ActivationType::LINEAR);

    // Un ejemplo de entrenamiento y su clase correcta.
    const Vector<double> input{0.2, 0.7, 0.4};
    const std::size_t correct_index = 1;

    const double learning_rate = 0.05;
    const std::size_t epochs = 300;

    // Medimos la pérdida antes de entrenar.
    std::vector<LayerData> cache = network.forward_training(input);
    Vector<double> logits = cache.back().a_;
    std::cout << "Perdida inicial: "
              << cross_entropy(logits, correct_index) << '\n';

    // Ciclo de entrenamiento para este ejemplo.
    for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
        cache = network.forward_training(input);
        logits = cache.back().a_;

        Vector<double> probabilities = softmax(logits);
        Vector<double> output_delta =
            gradient_delta(probabilities, correct_index);

        std::vector<LayerGradients> gradients =
            network.back_propagation(cache, output_delta);

        network.update_parameters(gradients, learning_rate);

        // Mostramos la pérdida actualizada cada 50 iteraciones.
        if ((epoch + 1) % 50 == 0) {
            cache = network.forward_training(input);
            logits = cache.back().a_;

            std::cout << "Iteracion " << epoch + 1
                      << ", perdida: "
                      << cross_entropy(logits, correct_index) << '\n';
        }
    }

    // Revisamos la pérdida y las probabilidades finales.
    cache = network.forward_training(input);
    logits = cache.back().a_;

    Vector<double> probabilities = softmax(logits);

    std::cout << "Perdida final: "
              << cross_entropy(logits, correct_index) << '\n';
    std::cout << "Probabilidades finales: "
              << probabilities << '\n';

    return 0;
}