function(vegas_add_test name)
    add_executable("${name}" "${name}.cpp")
    target_link_libraries("${name}" PRIVATE vegas::vegas)
    add_test(NAME "${name}" COMMAND "${name}")
endfunction()

vegas_add_test(test_rng)
vegas_add_test(test_map)
vegas_add_test(test_statistics)
vegas_add_test(test_integrator)
vegas_add_test(test_sampling)
vegas_add_test(test_weighted)

# Keep the normal optimized test and independently check equality when FP
# contraction cannot vary between the two callback instantiations.
if(CMAKE_CXX_COMPILER_ID MATCHES "^(AppleClang|Clang|GNU)$" AND NOT MSVC)
    add_executable(test_weighted_exact test_weighted.cpp)
    target_link_libraries(test_weighted_exact PRIVATE vegas::vegas)
    target_compile_options(test_weighted_exact PRIVATE -ffp-contract=off)
    target_compile_definitions(test_weighted_exact PRIVATE VEGAS_TEST_EXACT)
    add_test(NAME test_weighted_exact COMMAND test_weighted_exact)
endif()
