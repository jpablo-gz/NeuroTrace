// includes:
#include "DenseLayer.hpp"

// Metodos privados:

// derivada de activacion de una sola neurona
// z_out: salida sin activacion, a_out: salida tras activacion
double DenseLayer::activation_derivative(double z_out, double a_out) const {
    // utilizamos la derivada del metodo de activacion correspondiente
    switch (activation_) {
        case ActivationType::RELU:
            return (z_out > 0)? 1.0 : 0.0; // 1 si z > 0, si no 0
        case ActivationType::SIGMOID:
            return a_out * (1.0 - a_out);
        case ActivationType::TANH:
            return 1.0 - (a_out * a_out);
        case ActivationType::LINEAR:
            return 1.0;
        default:
            throw InvalidInputError(
                "(DenseLayer::activation_derivative) Tipo de activación no válido."
            );
    }
}

// Metodos publicos:

// Constructor:
DenseLayer::DenseLayer(std::size_t input_size, std::size_t neuronsCount, ActivationType activation):
    input_size_(input_size),
    neuronsCount_(neuronsCount),
    weights_(Matrix<double>(neuronsCount, input_size)),
    biases_(Vector<double>(neuronsCount, 0.0)), // Inicializamos los sesgos en cero
    activation_(activation)
{
    // Inicializacion Xavier de los pesos
    // 1.- Calcular L
    double L = std::sqrt(6.0 / (input_size_ + neuronsCount_));
    // 2.- crear generador de números aleatorios
    std::random_device rd;
    std::mt19937 gen(rd());
    // 3.- crear distribución uniforme entre -L y L
    std::uniform_real_distribution<double> dis(-L, L);
    // 4.- inicializar pesos con valores aleatorios entre -L y L
    for (std::size_t i = 0; i < neuronsCount_; i++){
        for (std::size_t j = 0; j < input_size_; j++){
            weights_(i, j) = dis(gen);
        }
    }
}

// forward propagation (recibe un vector de entrada y devuelve un vector de salida):
Vector<double> DenseLayer::forward(const Vector<double>& input) const{
    // revisamos que se reciba la cantidad de entrada esperada
    if (input.size() != input_size_) {
        throw DimensionError(
            "(DenseLayer::forward) Dimensiones incompatibles para la propagación hacia adelante."
        );
    }

    // obtener valores de salida de la capa densa a = f(Wx + b)
    // 1.- calcular Wx (multiplicacion de pesos por valores de entrada)
    Vector<double> output = this->weights_ * input; // Multiplicación de la matriz de pesos por los valores de entrada
    // 2.- sumar el sesgo b
    output += this->biases_; // Suma del sesgo a la salida
    // 3.- aplicar la función de activación f
    for (std::size_t i = 0; i < output.size(); i++){
        switch (activation_) {
            case ActivationType::RELU:
                output[i] = std::max(0.0, output[i]);
                break;
            case ActivationType::SIGMOID:
                output[i] = 1.0 / (1.0 + std::exp(-output[i]));
                break;
            case ActivationType::TANH:
                output[i] = std::tanh(output[i]);
                break;
            case ActivationType::LINEAR:
                continue; // No se realiza ninguna transformación, se mantiene el valor original
            default:
                throw InvalidInputError(
                    "(DenseLayer::forward) Tipo de activación no válido."
                );
        }
    }

    return output;
}

LayerData DenseLayer::forward_training(const Vector<double>& input) const {
    if (input.size() != input_size_) {
        throw DimensionError(
            "(DenseLayer::forward_training) Dimensiones incompatibles para la propagación hacia adelante."
        );
    }

    // Calculamos z
    Vector<double> z = this->weights_ * input; // Multiplicación de la matriz de pesos por los valores de entrada
    z += this->biases_; // Suma del sesgo a la salida
    
    // Calculamos a (output), valores sesgados tras activacion
    Vector<double> output = z;
    for (std::size_t i = 0; i < output.size(); i++){
        switch (activation_) {
            case ActivationType::RELU:
                output[i] = std::max(0.0, output[i]);
                break;
            case ActivationType::SIGMOID:
                output[i] = 1.0 / (1.0 + std::exp(-output[i]));
                break;
            case ActivationType::TANH:
                output[i] = std::tanh(output[i]);
                break;
            case ActivationType::LINEAR:
                continue; // No se realiza ninguna transformación, se mantiene el valor original
            default:
                throw InvalidInputError(
                    "(DenseLayer::forward_training) Tipo de activación no válido."
                );
        }
    }

    return LayerData{input, z, output};
}

LayerGradients DenseLayer::calculate_gradients(const LayerData& cache, const Vector<double>& delta) const {
    // el tamaño de la entrada de la capa debe ser igual al tamaño esperado por la misma
    if (cache.x_.size() != input_size_) {
        throw DimensionError(
            "(DenseLayer::calculate_gradients) El tamaño del cache.x_ no coincide con las entradas de la capa."
        );
    }

    // comprobamos que delta tenga tantos valores como neuronas tiene la capa
    if (delta.size() != neuronsCount_) {
        throw DimensionError(
            "(DenseLayer::calculate_gradients) El tamaño de delta no coincide con las neuronas de la capa."
        );
    }

    // z_ y a_ deben tener un valor por neurona
    if (cache.z_.size() != neuronsCount_ || cache.a_.size() != neuronsCount_) {
        throw DimensionError(
            "(DenseLayer::calculate_gradients) Los tamaños de cache.z_ y cache.a_ no coinciden con el número de neuronas de la capa."
        );
    }

    // Matriz de gradientes de pesos, tamaño neurons x input size
    Matrix<double> d_weights(neuronsCount_, input_size_);

    // recorremos cada neurona i, y entrada j, aplicamos el delta a cada entrada de la capa para obtener el gradiente de los pesos.
    for(std::size_t i = 0; i < neuronsCount_; ++i){
        for (std::size_t j = 0; j < input_size_; ++j){
            d_weights(i, j) = delta[i] * cache.x_[j];
        }
    }

    // El gradiente de cada sesgo es el delta de su neurona
    Vector<double> d_biases = delta;

    return LayerGradients{d_weights, d_biases};
}

LayerBackData DenseLayer::backward(const LayerData& cache, const Vector<double>& gradient_next) const {
    // Debe llegar un gradiente por cada neurona de la capa
    if (gradient_next.size() != neuronsCount_) {
        throw DimensionError(
            "(DenseLayer::backward) el gradiente recibido no concuerda con el numero de neuronas."
        );
    }

    // validamos que cache.z_ y cache.a_ tengan el mismo tamaño que el numero de neuronas en la capa.
    if (cache.z_.size() != neuronsCount_ || cache.a_.size() != neuronsCount_){
        throw DimensionError(
            "(DenseLayer::backward) el tamaño del vector de salida en cache no concuerda con el numero de neuronas en la capa."
        );
    }

    // Convertimos el gradiente de entrada en el delta local
    // dL/dz = (dL/da) * f'(z).
    Vector<double> delta(neuronsCount_);

    for (std::size_t i = 0; i < neuronsCount_; ++i){
        delta[i] = gradient_next[i] * activation_derivative(cache.z_[i], cache.a_[i]);
    }

    // calculamos los gradientes de pesos y sesgos de esta capa
    LayerGradients gradients = calculate_gradients(cache, delta);

    // calculamos el gradiente respecto a cada entrada de la capa, este resultado se pasa a la capa anterior
    Vector<double> input_gradients(input_size_, 0.0);

    for (std::size_t j = 0; j < input_size_; ++j){
        for (std::size_t i = 0; i < neuronsCount_; ++i){
            input_gradients[j] += weights_(i, j) * delta[i];
        }
    }

    // Devolvemos gradientes de parametros y gradientes de entrada para luego modificar pesos y sesgos.
    return LayerBackData{gradients, input_gradients};
}

void DenseLayer::re_parameterize(const LayerGradients& gradients, const double& learning_rate) {
    if (learning_rate <= 0 || !isfinite(learning_rate)) {
        throw InvalidInputError(
            "(DenseLayer::re_parameterize) learning_rate debe de ser positivo, diferente a 0 y finito."
        );
    }

    if (gradients.d_weights_.size() != weights_.size() || gradients.d_biases_.size() != biases_.size()){
        throw DimensionError(
            "(DenseLayer::re_parameterize) el tamaño de los vectores de pesos y sesgos no coinciden con el tamaño en la capa"
        );
    }

    // Actualizamos cada peso: peso = peso - tasa_de_aprendizaje * gradiente.
    for (std::size_t i = 0; i < neuronsCount_; ++i) {
        for (std::size_t j = 0; j < input_size_; ++j) {
            weights_(i, j) -= learning_rate * gradients.d_weights_(i, j);
        }
    }

    // Actualizamos cada sesgo con la misma regla.
    for (std::size_t i = 0; i < neuronsCount_; ++i) {
        biases_[i] -= learning_rate * gradients.d_biases_[i];
    }
}