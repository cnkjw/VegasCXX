cmake_minimum_required(VERSION 3.23)
project(VegasCXX VERSION 0.1.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(CMAKE_CXX_EXTENSIONS OFF)
add_library(vegas INTERFACE)
add_library(vegas::vegas ALIAS vegas)
target_compile_features(vegas INTERFACE cxx_std_23)
target_include_directories(vegas INTERFACE
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")

option(VEGAS_BUILD_TESTS "Build the dependency-free unit tests" ${PROJECT_IS_TOP_LEVEL})
if(VEGAS_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

option(VEGAS_BUILD_BENCHMARKS "Build the optional comparison drivers" OFF)
if(VEGAS_BUILD_BENCHMARKS)
    add_executable(vegas_benchmark benchmarks/vegas_benchmark.cpp)
    target_link_libraries(vegas_benchmark PRIVATE vegas::vegas)

    add_executable(sampling_benchmark benchmarks/sampling_benchmark.cpp)
    target_link_libraries(sampling_benchmark PRIVATE vegas::vegas)

    set(VEGAS_HEP_MC_SOURCE_DIR "" CACHE PATH "Path to a hep-mc source checkout")
    if(VEGAS_HEP_MC_SOURCE_DIR)
        if(NOT EXISTS "${VEGAS_HEP_MC_SOURCE_DIR}/include/hep/mc/vegas.hpp")
            message(FATAL_ERROR "VEGAS_HEP_MC_SOURCE_DIR must point to a hep-mc source checkout")
        endif()
        add_executable(hep_mc_benchmark benchmarks/hep_mc_benchmark.cpp)
        target_compile_features(hep_mc_benchmark PRIVATE cxx_std_23)
        target_include_directories(hep_mc_benchmark SYSTEM PRIVATE "${VEGAS_HEP_MC_SOURCE_DIR}/include")
    endif()

    find_package(GSL QUIET)
    if(GSL_FOUND)
        add_executable(gsl_benchmark benchmarks/gsl_benchmark.cpp)
        target_compile_features(gsl_benchmark PRIVATE cxx_std_23)
        target_link_libraries(gsl_benchmark PRIVATE GSL::gsl GSL::gslcblas)
    endif()
endif()

option(VEGAS_BUILD_DOCS "Enable the Sphinx documentation target" OFF)
if(VEGAS_BUILD_DOCS)
    add_subdirectory(docs)
endif()

set(vegas_package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/vegas")
configure_package_config_file(
    cmake/vegas-config.cmake.in "${CMAKE_CURRENT_BINARY_DIR}/vegas-config.cmake"
    INSTALL_DESTINATION "${vegas_package_dir}")
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/vegas-config-version.cmake"
    COMPATIBILITY SameMinorVersion ARCH_INDEPENDENT)

install(TARGETS vegas EXPORT vegas-targets)
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(EXPORT vegas-targets NAMESPACE vegas:: DESTINATION "${vegas_package_dir}")
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/vegas-config.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/vegas-config-version.cmake"
    DESTINATION "${vegas_package_dir}")
install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/VegasCXX")
