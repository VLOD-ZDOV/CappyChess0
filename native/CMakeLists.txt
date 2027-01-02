cmake_minimum_required(VERSION 3.21)
project(capablanca_gui LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
# A relative runtime path: the binary must not remember where it was built.
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
set(CMAKE_INSTALL_RPATH "$ORIGIN/lib")
# Link with the install rpath from the start: the build tree gets the same
# libraries copied next to the binary, so no path from this machine leaks in.
set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)
set(CMAKE_INCLUDE_CURRENT_DIR ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(Qt6 REQUIRED COMPONENTS Widgets Network Svg)
find_package(Threads REQUIRED)

# Directory that holds the ONNX Runtime headers and library: include/ and lib/.
# The installer ships a prebuilt copy; building from source needs either the
# NuGet package (build/native/include) or the ORT source include/ tree.
set(ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime root with include/ and lib/")

# --- Rust rules engine -----------------------------------------------------
set(ENGINE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../rust_engine)
set(ENGINE_TARGET_DIR ${CMAKE_BINARY_DIR}/cargo)
if(WIN32)
  set(ENGINE_LIB ${ENGINE_TARGET_DIR}/release/capablanca_engine.lib)
else()
  set(ENGINE_LIB ${ENGINE_TARGET_DIR}/release/libcapablanca_engine.a)
endif()
file(GLOB_RECURSE ENGINE_SRC ${ENGINE_DIR}/src/*.rs ${ENGINE_DIR}/Cargo.toml)
add_custom_command(
  OUTPUT ${ENGINE_LIB}
  DEPENDS ${ENGINE_SRC}
  # --remap-path-prefix keeps the build machine's home directory out of the
  # binary: Rust embeds source paths in panic locations.
  COMMAND ${CMAKE_COMMAND} -E env CARGO_TARGET_DIR=${ENGINE_TARGET_DIR}
          "RUSTFLAGS=--remap-path-prefix=$ENV{HOME}=/build"
          cargo build --release --no-default-features --features capi
          --manifest-path ${ENGINE_DIR}/Cargo.toml
  BYPRODUCTS ${ENGINE_TARGET_DIR}/release
  COMMENT "Building the Rust rules engine (cargo, feature capi)"
  VERBATIM)
add_custom_target(engine DEPENDS ${ENGINE_LIB})

# --- Sources ---------------------------------------------------------------
add_executable(capablanca-gui
  src/main.cpp
  src/mainwindow.cpp
  src/boardwidget.cpp
  src/engine.cpp
  src/fsf_engine.cpp
  src/gamelog.cpp
  src/net.cpp
  src/search.cpp
  src/analysispanel.cpp
  src/archive.cpp
  src/archivepanel.cpp
  src/cudadialog.cpp
  src/evalgraph.cpp
  src/netsync.cpp
  src/openingtheory.cpp
  src/theorypanel.cpp
  src/trainertab.cpp
  resources/pieces.qrc
)

target_include_directories(capablanca-gui PRIVATE include src)
add_dependencies(capablanca-gui engine)

if(ONNXRUNTIME_ROOT)
  target_include_directories(capablanca-gui PRIVATE ${ONNXRUNTIME_ROOT}/include)
  if(WIN32)
    set(ORT_LIB ${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib)
  else()
    set(ORT_LIB ${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so)
  endif()
  target_link_libraries(capablanca-gui PRIVATE ${ORT_LIB})
  # Copy every versioned SONAME and the dlopen-ed providers: the loader asks for
  # libonnxruntime.so.1, not the .so the link line used.
  file(GLOB ORT_RUNTIME_LIBS ${ONNXRUNTIME_ROOT}/lib/libonnxruntime*.so*)
  add_custom_command(TARGET capablanca-gui POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory $<TARGET_FILE_DIR:capablanca-gui>/lib)
  foreach(_lib ${ORT_RUNTIME_LIBS})
    add_custom_command(TARGET capablanca-gui POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_lib}
              $<TARGET_FILE_DIR:capablanca-gui>/lib)
  endforeach()
else()
  target_link_libraries(capablanca-gui PRIVATE onnxruntime)
endif()

target_link_libraries(capablanca-gui PRIVATE
  Qt6::Widgets
  Qt6::Network
  Qt6::Svg
  ${ENGINE_LIB}
  Threads::Threads
  ${CMAKE_DL_LIBS}
)
if(WIN32)
  target_link_libraries(capablanca-gui PRIVATE synchronization ntdll ws2_32 userenv bcrypt)
  set_target_properties(capablanca-gui PROPERTIES WIN32_EXECUTABLE TRUE)
  if(MSVC)
    target_link_options(capablanca-gui PRIVATE "/ENTRY:mainCRTStartup")
  endif()
else()
  target_link_libraries(capablanca-gui PRIVATE m)
endif()
