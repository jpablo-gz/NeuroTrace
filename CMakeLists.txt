cmake_minimum_required(VERSION 3.16)

project(NeuroTrace
    VERSION 0.1.0
    DESCRIPTION "NeuroTrace"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(SFML 3 REQUIRED COMPONENTS Graphics)

add_executable(NeuroTrace
    src/main.cpp
    src/DenseLayer.cpp
    src/NeuralNetwork.cpp
    src/ModelStorage.cpp
    src/MnistDataset.cpp
    src/ImagePreprocessor.cpp
    src/DrawingWindow.cpp
)

target_include_directories(NeuroTrace PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(NeuroTrace PRIVATE SFML::Graphics)
