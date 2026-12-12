find_package(Doxygen REQUIRED)
find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)

configure_file(Doxyfile.in Doxyfile @ONLY)
add_custom_target(vegas_docs
    COMMAND Doxygen::doxygen "${CMAKE_CURRENT_BINARY_DIR}/Doxyfile"
    COMMAND "${CMAKE_COMMAND}" -E env
        "VEGAS_DOXYGEN_XML=${CMAKE_CURRENT_BINARY_DIR}/xml"
        "VEGAS_VERSION=${PROJECT_VERSION}"
        "${Python3_EXECUTABLE}" -m sphinx -b html -W -n
        "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/html"
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    COMMENT "Building the VegasCXX manual"
    VERBATIM)
