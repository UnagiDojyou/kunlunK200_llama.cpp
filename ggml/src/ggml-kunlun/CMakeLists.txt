option(KUNLUN_USE_SYSTEM_LIBRARY "Use an installed KunlunK200 package instead of the submodule" OFF)
if(KUNLUN_USE_SYSTEM_LIBRARY)
    find_package(KunlunK200 0.8.0 CONFIG REQUIRED)
    set_property(TARGET KunlunK200::kunlunk200 PROPERTY IMPORTED_GLOBAL TRUE)
    message(STATUS "KunlunK200 package: ${KunlunK200_CONFIG}")
elseif(NOT TARGET KunlunK200::kunlunk200)
    set(kunlun_source "${CMAKE_CURRENT_SOURCE_DIR}/../../../vendor/KunlunK200")
    if(NOT EXISTS "${kunlun_source}/CMakeLists.txt")
        message(FATAL_ERROR "Initialize vendor/KunlunK200: git submodule update --init --recursive")
    endif()
    add_subdirectory("${kunlun_source}" "${CMAKE_BINARY_DIR}/kunlunk200")
endif()
ggml_add_backend_library(ggml-kunlun
    ggml-kunlun.cpp
    q4-activation-share.cpp
    q4-gate-up-pair.cpp
    attention.cpp
    llama7b-single-m1-decode.cpp
    generic-single-m1-decode.cpp
    generic-single-pp-prefill.cpp
    llama7b-single-pp-prefill.cpp
    tp-executor.cpp
    tp-q4.cpp
    tp-pair.cpp
    tp-attention.cpp
    tp-m1-decode.cpp
    tp-v7-attention.cpp
)
target_link_libraries(ggml-kunlun PRIVATE KunlunK200::kunlunk200)
# Only GGML_BACKEND_API and explicitly exported configuration entry points cross the DSO boundary.
set_target_properties(ggml-kunlun PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
