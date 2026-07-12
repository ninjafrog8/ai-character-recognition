add_executable(application
    "main.cpp"
)

target_link_libraries(application PRIVATE SDL3::SDL3)

# ai - moves SDL3 dll to application so it links correctly
add_custom_command(TARGET application POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:SDL3::SDL3>" "$<TARGET_FILE_DIR:application>"
)
