# llama-quantize-impl: quantize logic, reusable by app

set(TARGET llama-quantize-impl)

add_library(${TARGET} quantize.cpp)
set_target_properties(${TARGET} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC llama-common llama ${CMAKE_THREAD_LIBS_INIT})

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} LIBRARY)
endif()

# llama-quantize executable

set(TARGET llama-quantize)

add_executable(${TARGET} main.cpp)
target_link_libraries(${TARGET} PRIVATE llama-quantize-impl)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()

if (LLAMA_CHIRAL_OFFLINE)
    find_package(BLAS REQUIRED)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    find_library(CHIRAL_OPENBLAS NAMES openblas libopenblas.so.0)
    add_library(chiral-offline INTERFACE)
    if (CHIRAL_OPENBLAS)
        target_link_libraries(chiral-offline INTERFACE ${CHIRAL_OPENBLAS})
        target_compile_definitions(chiral-offline INTERFACE CHIRAL_OPENBLAS)
    else()
        target_link_libraries(chiral-offline INTERFACE ${BLAS_LIBRARIES})
    endif()
    target_link_libraries(chiral-offline INTERFACE OpenMP::OpenMP_CXX vendor::hash)
    target_compile_definitions(chiral-offline INTERFACE LLAMA_CHIRAL_OFFLINE)
    add_library(chiral-refine STATIC chiral-refine.cpp chiral-solver.cpp)
    target_link_libraries(chiral-refine PUBLIC chiral-offline llama-common llama)
    target_compile_features(chiral-refine PUBLIC cxx_std_17)
    target_link_libraries(llama-quantize PRIVATE chiral-refine)
    add_executable(test-chiral-offline test-chiral-offline.cpp ../imatrix/chiral-gram.cpp)
    target_link_libraries(test-chiral-offline PRIVATE chiral-refine)
    add_dependencies(test-chiral-offline llama-quantize llama-imatrix)
endif()
