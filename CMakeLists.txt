cmake_minimum_required(VERSION 3.18)
project(sim1d LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(sim1d_core STATIC cpp/src/solver.cpp cpp/src/dynamics.cpp cpp/src/tunnel.cpp cpp/src/solver2d.cpp)
target_include_directories(sim1d_core PUBLIC cpp/include)
set_target_properties(sim1d_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)  # la factorización en 2D reparte el trabajo en hilos
target_link_libraries(sim1d_core PUBLIC Threads::Threads)
if(MSVC)
  # /utf-8: los mensajes y comentarios del código llevan tildes.
  target_compile_options(sim1d_core PUBLIC /utf-8 PRIVATE /W4)
else()
  # -ffp-contract=off: la aritmética doble-doble de band_matrix.hpp necesita que el
  # compilador no fusione sumas y productos por su cuenta.
  target_compile_options(sim1d_core PRIVATE -Wall -Wextra -ffp-contract=off)
endif()

set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(_core cpp/bindings/module.cpp)
target_link_libraries(_core PRIVATE sim1d_core)
install(TARGETS _core DESTINATION sim1d)
