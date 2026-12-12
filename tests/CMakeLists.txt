function(vegas_add_test name)
    add_executable("${name}" "${name}.cpp")
    target_link_libraries("${name}" PRIVATE vegas::vegas)
    add_test(NAME "${name}" COMMAND "${name}")
endfunction()

vegas_add_test(test_rng)
vegas_add_test(test_map)
