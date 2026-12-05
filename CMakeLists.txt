cmake_minimum_required(VERSION 3.25)
project(cave C)

add_executable(cave main.c lobby_data.c)
set_target_properties(cave PROPERTIES C_STANDARD 17 C_EXTENSIONS ON)
target_compile_options(cave PRIVATE -Wall -Wextra -Werror)
xsdk_add_shaders(cave cave.vert cave.frag)
xsdk_add_xex(cave)
