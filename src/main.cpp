// includes:
#include <cstddef>
#include <iostream>
#include <vector>
#include "DenseLayer.hpp"
#include "NeuralNetwork.hpp"

int main() {

    DenseLayer capa1(4, 3, ActivationType::RELU);
    DenseLayer capa2(3, 5, ActivationType::SIGMOID);
    DenseLayer capa3(4, 6, ActivationType::TANH);
    DenseLayer capa4(3, 2, ActivationType::LINEAR);

    std::cout << capa1.test(0.75, 0.75) << std::endl;
    std::cout << capa2.test(-1.2, 0.231475) << std::endl;
    std::cout << capa3.test(3.2, 0.996682) << std::endl;
    std::cout << capa4.test(4.0, 4.0) << std::endl;
 
    return 0;
}