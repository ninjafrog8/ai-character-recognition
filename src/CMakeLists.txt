#
# file(GLOB_RECURSE FILE_SOURCES 
#     "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp"
#     "${CMAKE_CURRENT_SOURCE_DIR}/*.h"
# )
#
# add_library(mylib STATIC
#     ${FILE_SOURCES}
# )
#
# target_include_directories(mylib PUBLIC
#     ${CMAKE_CURRENT_SOURCE_DIR}
# )


add_executable(application
    "main.cpp"
)

add_executable(run_train
    "run_train.cpp"
)

target_link_libraries(application PRIVATE SDL3::SDL3)
target_link_libraries(run_train PRIVATE SDL3::SDL3)

# target_link_libraries(application PUBLIC mylib)

# ai - moves SDL3 dll to application so it links correctly
add_custom_command(TARGET application POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:SDL3::SDL3>" "$<TARGET_FILE_DIR:application>"
)

