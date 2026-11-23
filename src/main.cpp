#include <iostream>
#include "../include/Matrix.hpp"

int main()
{
    Matrix<float> weights(2, 3);

    weights(0, 0) = 1.0f;
    weights(0, 1) = 2.0f;
    weights(0, 2) = 3.0f;

    weights(1, 0) = 4.0f;
    weights(1, 1) = 5.0f;
    weights(1, 2) = 6.0f;

    Vector<float> input{1.0f, 2.0f, 3.0f};
    Vector<float> output = weights * input;

    std::cout << output << '\n';
    return 0;
}