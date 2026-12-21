# On-device Quran recitation recognition: whisper.cpp (MIT licence) running the open
# tarteel-ai/whisper-base-ar-quran model (Apache-2.0), which the app downloads on first use.
cmake_minimum_required(VERSION 3.22.1)
project(almaher_whisper C CXX)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_BUILD_TYPE Release)

include(FetchContent)
set(WHISPER_CPP_TAG v1.7.4)
set(WHISPER_CPP_COMMIT 8a9ad7844d6e2a10cddf4b92de4089d7ac2b14a9)
FetchContent_Declare(whispercpp
        GIT_REPOSITORY https://github.com/ggml-org/whisper.cpp.git
        GIT_TAG ${WHISPER_CPP_TAG}
        GIT_SHALLOW TRUE)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
if (ANDROID_ABI STREQUAL "arm64-v8a")
    # Phones from about 2018 on (ARMv8.2 with dot-product and fp16). The app checks the
    # phone's processor before loading this library and falls back to Google otherwise.
    set(GGML_CPU_ARM_ARCH "armv8.2-a+dotprod+fp16" CACHE STRING "" FORCE)
endif ()

FetchContent_MakeAvailable(whispercpp)

# Make sure the source is exactly the reviewed release.
execute_process(COMMAND git rev-parse HEAD
        WORKING_DIRECTORY ${whispercpp_SOURCE_DIR}
        OUTPUT_VARIABLE FETCHED_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE)
if (NOT FETCHED_COMMIT STREQUAL WHISPER_CPP_COMMIT)
    message(FATAL_ERROR "whisper.cpp ${WHISPER_CPP_TAG} is ${FETCHED_COMMIT}, expected ${WHISPER_CPP_COMMIT}")
endif ()

add_library(almaher_whisper SHARED whisper_jni.c)
target_compile_options(almaher_whisper PRIVATE -O3)
target_link_libraries(almaher_whisper PRIVATE whisper log)
