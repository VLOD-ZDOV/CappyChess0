cmake_minimum_required(VERSION 3.24)
project(capablanca_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CUDA_ARCH "120" CACHE STRING "Target CUDA SM architecture (e.g. 120 for SM 12.0)")
set(CMAKE_CUDA_ARCHITECTURES ${CUDA_ARCH})

find_package(CUDAToolkit REQUIRED)
find_library(CUDNN_LIBRARY NAMES cudnn REQUIRED)
find_path(CUDNN_INCLUDE_DIR NAMES cudnn.h REQUIRED)

add_library(capablanca_cuda SHARED
    src/kernels.cu
    src/engine.cu
)

target_include_directories(capablanca_cuda
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CUDNN_INCLUDE_DIR}
)

target_compile_options(capablanca_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xcompiler -fPIC -Xcompiler -Wall>
)

target_link_libraries(capablanca_cuda PUBLIC
    CUDA::cudart
    CUDA::cublasLt
    ${CUDNN_LIBRARY}
)

set_target_properties(capablanca_cuda PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_SEPARABLE_COMPILATION OFF
)
