#include <iostream>
#include "Matrix.hpp"
#include "DenseLayer.hpp"
#include "NeuralNetwork.hpp"

int main()
{
    DenseLayer layer(2, 3, ActivationType::RELU);
    Vector<double> input(2);
    input[0] = 1.0;
    input[1] = 2.0;
    Vector<double> output = layer.forward(input);
    std::cout << output << std::endl; // Imprime el vector de salida
    std::cout << std::endl;
    return 0;
}