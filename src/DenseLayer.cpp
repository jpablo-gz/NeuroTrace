// includes:
#include "DenseLayer.hpp"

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
            "(DenseLayer) Dimensiones incompatibles para la propagación hacia adelante."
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
                    "(DenseLayer) Tipo de activación no válido."
                );
        }
    }

    return output;
}

LayerData DenseLayer::forward_training(const Vector<double>& input) const {
    if (input.size() != input_size_) {
        throw DimensionError(
            "(DenseLayer) Dimensiones incompatibles para la propagación hacia adelante."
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
                    "(DenseLayer) Tipo de activación no válido."
                );
        }
    }

    return LayerData{input, z, output};
}

LayerGradients DenseLayer::calculate_gradients(const LayerData& cache, const Vector<double>& delta) const {
    // el tamaño de la entrada de la capa debe ser igual al tamaño esperado por la misma
    if (cache.x_.size() != input_size_) {
        throw DimensionError(
            "(DenseLayer) El tamaño del cache.x_ no coincide con las entradas de la capa."
        );
    }

    // comprobamos que delta tenga tantos valores como neuronas tiene la capa
    if (delta.size() != neuronsCount_) {
        throw DimensionError(
            "(DenseLayer) El tamaño de delta no coincide con las neuronas de la capa."
        );
    }

    // z_ y a_ deben tener un valor por neurona
    if (cache.z_.size() != neuronsCount_ || cache.a_.size() != neuronsCount_) {
        throw DimensionError(
            "(DenseLayer) Las salidas x_ y a_ no coinciden con el numero de neuronas de la capa."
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