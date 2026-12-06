cmake_minimum_required(VERSION 3.20)
project(UavLandingSiteAssessment LANGUAGES CXX)

include(CTest)

add_library(landing src/landing.cpp)
target_include_directories(landing PUBLIC include)
target_compile_features(landing PUBLIC cxx_std_20)

add_executable(landing_demo main.cpp)
target_link_libraries(landing_demo PRIVATE landing)

add_executable(landing_decision tools/flight/decision.cpp)
target_link_libraries(landing_decision PRIVATE landing)

if(BUILD_TESTING)
    add_executable(landing_test tests/landing_test.cpp)
    target_link_libraries(landing_test PRIVATE landing)
    add_test(NAME landing_decisions COMMAND landing_test)
    add_test(NAME landing_demo_sequence COMMAND landing_demo)
    find_package(Python3 3.10 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME landing_lockstep
            COMMAND ${CMAKE_COMMAND} -E env LANDING_DECISION_TEST_BINARY=$<TARGET_FILE:landing_decision>
            ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tools/flight/test_lockstep.py)
        set_tests_properties(landing_lockstep PROPERTIES TIMEOUT 30)
    endif()
    set_tests_properties(landing_demo_sequence PROPERTIES
        PASS_REGULAR_EXPRESSION "200 ms: Descend.*201 ms: Hold.*202 ms: Align.*203 ms: Descend")
endif()

add_subdirectory(adapter)
