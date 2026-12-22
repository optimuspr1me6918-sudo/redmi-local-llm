cmake_minimum_required(VERSION 3.22.1)
project("localllm" CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(native-lib SHARED native-lib.cpp)

target_compile_options(native-lib PRIVATE -std=c++17 -O2 -fexceptions -frtti)

# CPU only: no Vulkan / OpenCL. ARMv7 hard-float filtering is handled by NDK for armeabi-v7a.
find_library(log-lib log)
target_link_libraries(native-lib ${log-lib})
