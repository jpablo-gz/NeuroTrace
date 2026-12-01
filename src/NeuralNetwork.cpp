#include "NeuralNetwork.hpp"
#include <cmath>

NeuralNetwork::NeuralNetwork(std::size_t input_size):
    input_size_(input_size),
    current_size_(input_size)
{
    if (input_size == 0){
        throw DimensionError(
            "(NeuralNetwork::NeuralNetwork) El tamaño de entrada debe ser mayor a cero."
        );
    }
}

void NeuralNetwork::add_layer(std::size_t neurons, ActivationType activation){
    if (neurons == 0){
        throw DimensionError(
            "(NeuralNetwork::add_layer) El número de neuronas de una capa debe ser mayor a cero."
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
            "(NeuralNetwork::forward_propagation) El tamaño de entrada no coincide con el esperado por la red."
        );
    }

    // revisemos que la red contenga capas
    if (layers_.empty()) {
        throw InvalidInputError(
            "(NeuralNetwork::forward_propagation) Agrega al menos una capa a la red para propagar."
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
            "(NeuralNetwork::forward_training) El tamaño de entrada no coincide con el esperado por la red."
        );
    }

    // revisemos que la red contenga capas
    if (layers_.empty()) {
        throw InvalidInputError(
            "(NeuralNetwork::forward_training) Agrega al menos una capa a la red para propagar."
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

std::vector<LayerGradients> NeuralNetwork::back_propagation(const std::vector<LayerData>& layers_cache, const Vector<double>& output_delta) const {
    // verificamos que la red contenga capas
    if (layers_.size() == 0) {
        throw DimensionError(
            "(back_propagation) la red actualmente no tiene capas." 
        );
    }

    // verificamos que ninguno de los dos vectores este vacio
    if (layers_cache.size() == 0 || output_delta.size() == 0) {
        throw DimensionError(
            "(back_propagation) uno de los dos vectores recibidos esta vacio."
        );
    }

    // verificamos que haya exactamente un cache por capa
    if (layers_cache.size() != layers_.size()) {
        throw DimensionError(
            "(back_propagation) el vector layers_cache no concuerda en tamaño con la cantidad de capas en la red."
        );
    }

    // verificamos que el tamaño de output delta coincida con el numero de neuronas en la ultima capa
    if (output_delta.size() != layers_.back().get_neuronsCount()){
        throw DimensionError(
            "(back_propagation) el tamaño de output_delta no concuerda con el numero de neuronas de la ultima capa."
        );
    }

    // inicializacion del vector de resultados
    std::vector<LayerGradients> layers_gradients;
    layers_gradients.reserve(layers_.size());

    Vector<double> gradient = output_delta;

    for (std::size_t i = layers_.size(); i > 0; --i) {
        const std::size_t j = i - 1;

        LayerBackData back_data = layers_[j].backward(layers_cache[j], gradient);

        layers_gradients.push_back(back_data.gradients_);
        gradient = back_data.input_gradient_;
    }

    // Dejamos el vector en el mismo orden que las capas de la red.
    std::reverse(layers_gradients.begin(), layers_gradients.end());

    return layers_gradients;
}

void NeuralNetwork::update_parameters(const std::vector<LayerGradients>& layers_gradients, const double& learning_rate) {
    // La red debe tener capas para poder actualizar sus parámetros.
    if (layers_.empty()) {
        throw InvalidInputError(
            "(NeuralNetwork::update_parameters) La red no tiene capas."
        );
    }

    // Debe recibirse un conjunto de gradientes por cada capa.
    if (layers_gradients.size() != layers_.size()) {
        throw DimensionError(
            "(NeuralNetwork::update_parameters) La cantidad de gradientes no coincide con la cantidad de capas."
        );
    }

    // Cada capa actualiza sus propios pesos y sesgos.
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        layers_[i].re_parameterize(layers_gradients[i], learning_rate);
    }
}

double NeuralNetwork::train_epoch(const Vector<double>& input, std::size_t correct_index, const double& learning_rate) {
    // Ejecutamos la propagación y guardamos los cachés necesarios para calcular los gradientes.
    std::vector<LayerData> cache = forward_training(input);

    // La salida de la última capa contiene los logits.
    const Vector<double>& logits = cache.back().a_;

    // Medimos la pérdida antes de modificar los parámetros.
    const double loss = cross_entropy(logits, correct_index);

    // Convertimos los logits en probabilidades.
    Vector<double> probabilities = softmax(logits);

    // Calculamos el gradiente inicial de la capa de salida.
    Vector<double> output_delta = gradient_delta(probabilities, correct_index);

    // Calculamos los gradientes de pesos y sesgos de todas las capas.
    std::vector<LayerGradients> gradients = back_propagation(cache, output_delta);

    // Aplicamos los gradientes para actualizar pesos y sesgos.
    update_parameters(gradients, learning_rate);

    // Devolvemos la pérdida calculada antes de la actualización.
    return loss;
}

Vector<double> softmax(const Vector<double>& results){
    std::size_t size = results.size();
    // revisamos que el vactor no este vacio
    if (size == 0){
        throw DimensionError(
            "(softmax) El vector de resultados no puede estar vacío."
        );
    }

    // obtenemos el mayor resultado del vector
    double max_r = results[0];
    for (std::size_t i = 1; i < size; ++i) {
        if (results[i] > max_r) {
            max_r = results[i];
        }
    }

    Vector<double> output(size);
    // sumatoria de valores exponenciales (todos resultan positivos)
    double sum = 0.0;
    for (std::size_t j = 0; j < size; j++){
        const double exp_value = std::exp(results[j] - max_r);
        output[j] = exp_value;
        sum += exp_value;
    }

    // dividimos el exponencial de cada valor para obtener probabilidad de cada resultado
    for(std::size_t i = 0; i < size; i++){
        output[i] /= sum;
    }

    return output;
}

double cross_entropy (const Vector<double>& logits, std::size_t correct_index){
    std::size_t size_l = logits.size();

    // checamos que el vactor no este vacio
    if (size_l == 0) {
        throw DimensionError(
            "(cross_entropy) El vector recibido no puede estar vacio"
        );
    }

    // checamos que el indice si corresponda a un indice real del vector
    if (correct_index >= size_l){
        throw IndexError(
            "(cross_entropy) Índice fuera del rango del vector."
        );
    }

    // Buscamos el logit más grande para estabilizar el cálculo y evitar que exp(logit) se desborde.
    double max_l = logits[0];
    for (std::size_t m = 1; m < size_l; ++m) {
        if (logits[m] > max_l) {
            max_l = logits[m];
        }
    }

    // exp(logit - máximo). se mantiene asi para no llegar a un desbordamiento
    double sum_exp = 0.0;
    for (std::size_t i = 0; i < size_l; ++i){
        sum_exp += std::exp(logits[i] - max_l);
    }

    // Calculamos la entropía cruzada para la clase correcta, con el ajuste de estabilidad (+maximo)
    return std::log(sum_exp) + max_l - logits[correct_index];
}

Vector<double> gradient_delta(const Vector<double>& probabilities, const std::size_t correct_index) {
    // tamaño de vector
    const std::size_t vec_size = probabilities.size();

    // Verifica que el indice exista en vector
    if (correct_index >= vec_size){
        throw IndexError (
            "(gradient_delta) correct_index está fuera del rango del vector."
        );
    }

    // Vector delta del tamaño de probabilities
    Vector<double> delta = probabilities;

    // delta = probabilities - one_hot en correct_index
    delta[correct_index] -= 1.0;

    return delta;
}