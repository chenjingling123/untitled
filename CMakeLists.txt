cmake_minimum_required(VERSION 3.16)
project(untitled VERSION 0.1 LANGUAGES CXX)

set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Qt6 REQUIRED COMPONENTS Widgets Sql)

# ONNX Runtime C++ SDK 路径（解压到此目录）
set(ORT_DIR "C:/onnxruntime" CACHE PATH "ONNX Runtime 根目录")

add_executable(untitled
    main.cpp
    mainwindow.cpp
    mainwindow.h
    onnx_inference.h
    onnx_inference.cpp
    detection_db.h
    detection_db.cpp
    train.py
)

target_compile_definitions(untitled PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)

target_include_directories(untitled PRIVATE ${ORT_DIR}/include)

target_link_libraries(untitled PRIVATE
    Qt6::Widgets
    Qt6::Sql
    "${ORT_DIR}/lib/onnxruntime.dll"
)

# 构建后将 onnxruntime.dll 和 providers_shared.dll 复制到 exe 目录
add_custom_command(TARGET untitled POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${ORT_DIR}/lib/onnxruntime.dll"
        $<TARGET_FILE_DIR:untitled>
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${ORT_DIR}/lib/onnxruntime_providers_shared.dll"
        $<TARGET_FILE_DIR:untitled>
)

if(WIN32)
    set_target_properties(untitled PROPERTIES WIN32_EXECUTABLE TRUE)
endif()

if(QT_VERSION_MAJOR EQUAL 6)
    qt_finalize_executable(untitled)
endif()
