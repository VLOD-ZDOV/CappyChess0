cmake_minimum_required(VERSION 3.22.1)
project(capablanca_jni LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED RUST_ENGINE_LIB OR NOT EXISTS "${RUST_ENGINE_LIB}")
    message(FATAL_ERROR "RUST_ENGINE_LIB not found: ${RUST_ENGINE_LIB}")
endif()

add_library(capablanca_engine STATIC IMPORTED)
set_target_properties(capablanca_engine PROPERTIES
    IMPORTED_LOCATION "${RUST_ENGINE_LIB}"
)

add_library(capablanca_jni SHARED
    engine.cpp
    search_mobile.cpp
    jni_bridge.cpp
)

target_include_directories(capablanca_jni PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

find_library(log-lib log)

target_link_libraries(capablanca_jni
    capablanca_engine
    ${log-lib}
    m
    dl
)
