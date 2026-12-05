find_package(Threads REQUIRED)

add_library(velocity_watchdog velocity_watchdog.cpp)
target_compile_features(velocity_watchdog PUBLIC cxx_std_20)
target_include_directories(velocity_watchdog PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(velocity_watchdog PUBLIC Threads::Threads)

if(BUILD_TESTING)
    add_executable(velocity_watchdog_test velocity_watchdog_test.cpp)
    target_link_libraries(velocity_watchdog_test PRIVATE velocity_watchdog)
    add_test(NAME velocity_watchdog COMMAND velocity_watchdog_test)
    set_tests_properties(velocity_watchdog PROPERTIES TIMEOUT 5)
endif()
