cmake_minimum_required(VERSION 3.18)
project(drum_detector LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(Threads REQUIRED)

# onnxruntime ships no cmake config, so we do it by hand: ONNXRUNTIME_DIR points
# at an extracted prebuilt (include/ + lib/), otherwise fall back to a system-
# wide install via the regular find paths.
if(DEFINED ENV{ONNXRUNTIME_DIR})
    set(ONNXRUNTIME_INCLUDE_DIR "$ENV{ONNXRUNTIME_DIR}/include")
    find_library(ONNXRUNTIME_LIBRARY NAMES onnxruntime
                 PATHS "$ENV{ONNXRUNTIME_DIR}/lib" NO_DEFAULT_PATH REQUIRED)
else()
    find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h REQUIRED)
    find_library(ONNXRUNTIME_LIBRARY NAMES onnxruntime REQUIRED)
endif()

add_library(drum_detector STATIC src/DrumDetector.cpp)
target_include_directories(drum_detector PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
    ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(drum_detector PUBLIC
    ${OpenCV_LIBS}
    ${ONNXRUNTIME_LIBRARY}
    Threads::Threads)

add_executable(example example/example.cpp)
target_link_libraries(example PRIVATE drum_detector)
