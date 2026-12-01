#ifndef MODELSTORAGE_HPP
#define MODELSTORAGE_HPP

// includes:
#include "NeuralNetwork.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <type_traits>
#include <string>

class ModelStorage {
public:
    // guarda pesos y sesgos de red actual en un archivo binario
    static void save(const NeuralNetwork& network, const std::string& file_path);

    // devuelve una red reconstruida, con su arquitectura, pesos y sesgos
    static NeuralNetwork load(const std::string& file_path);
};

#endif