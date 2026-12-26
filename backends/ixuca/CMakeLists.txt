# backends/ixuca/CMakeLists.txt
# IXUCA (天数智芯 IXUCA) GPU backend using CoreX SDK
#
# Custom compilation: use CoreX clang++ (not CMake CUDA integration,
# since CMake doesn't recognize it as a valid CUDA compiler).

file(GLOB_RECURSE KERNEL_SOURCES "kernels/*.cu")
file(GLOB_RECURSE DEVICE_SOURCES "device/*.cpp")
file(GLOB_RECURSE REGISTRY_SOURCES "registry/*.cpp")

set(IXUCA_COREX_ROOT "/usr/local/corex"
    CACHE PATH "Iluvatar CoreX SDK root directory")
set(IXUCA_GPU_ARCH "ivcore11"
    CACHE STRING "Iluvatar CoreX GPU architecture for kernel compilation")
set(IXUCA_CLANGXX "${IXUCA_COREX_ROOT}/bin/clang++")
set(IXUCA_INCLUDE_DIR "${IXUCA_COREX_ROOT}/include")
set(IXUCA_LIB_DIR "${IXUCA_COREX_ROOT}/lib64")

# Step 1: Compile each .cu kernel to .o (without RDC — each kernel file is self-contained)
set(KERNEL_OBJECTS "")
foreach(_src ${KERNEL_SOURCES})
    file(RELATIVE_PATH _rel "${CMAKE_CURRENT_SOURCE_DIR}/kernels" "${_src}")
    string(REPLACE "/" "_" _obj_name "${_rel}")
    string(REPLACE ".cu" ".o" _obj_name "${_obj_name}")
    set(_obj "${CMAKE_CURRENT_BINARY_DIR}/kernels/${_obj_name}")
    list(APPEND KERNEL_OBJECTS ${_obj})
    add_custom_command(
        OUTPUT ${_obj}
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/kernels"
        COMMAND ${IXUCA_CLANGXX} -fPIC -std=c++17
            --cuda-gpu-arch=${IXUCA_GPU_ARCH}
            -Xclang -fcuda-allow-variadic-functions -mllvm --skip-double
            -I${IXUCA_INCLUDE_DIR}
            -I${CMAKE_CURRENT_SOURCE_DIR}/../../include
            -DINSIGHT_GPU_BACKEND_EXPORTS
            -DINSIGHT_IXUCA_BACKEND=1
            -c ${_src} -o ${_obj}
        DEPENDS ${_src}
        COMMENT "Building IXUCA kernel ${_rel}"
    )
endforeach()

# Step 2: Build the shared library (no device link needed without RDC)
add_library(insight_ixuca_backend SHARED
    ${KERNEL_OBJECTS}
    ${DEVICE_SOURCES}
    ${REGISTRY_SOURCES}
    init.cpp
)
target_compile_definitions(insight_ixuca_backend PRIVATE INSIGHT_GPU_BACKEND_EXPORTS)

target_include_directories(insight_ixuca_backend
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    PRIVATE ${IXUCA_INCLUDE_DIR}
)

target_link_directories(insight_ixuca_backend PRIVATE
    ${IXUCA_LIB_DIR}
    "${IXUCA_COREX_ROOT}/lib"
)
set_target_properties(insight_ixuca_backend PROPERTIES
    BUILD_RPATH "${IXUCA_LIB_DIR};${IXUCA_COREX_ROOT}/lib"
    INSTALL_RPATH "${IXUCA_LIB_DIR};${IXUCA_COREX_ROOT}/lib"
)

target_link_libraries(insight_ixuca_backend
    PRIVATE insight_core
    cudart cublas cufft curand cusolver cusparse
    ixthunk
)
