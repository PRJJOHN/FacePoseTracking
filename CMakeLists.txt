cmake_minimum_required(VERSION 3.15)

project(EyeGazeTracker)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 設定 MSVC 使用 UTF-8 編碼
if(MSVC)
    add_compile_options(/utf-8)
endif()

# OpenCV (使用與 GL_RGB_Viewer 相同的路徑)
set(OpenCV_DIR "D:/lips_metric_project/flutter_vision_win_deps/opencv")
find_package(OpenCV REQUIRED)

# RealSense (手動設定，使用本地 Driver 目錄)
set(REALSENSE2_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/Driver/realsense2/include")
set(REALSENSE2_LIBRARY "${CMAKE_SOURCE_DIR}/Driver/realsense2/lib/x64/realsense2.lib")

# dlib
set(DLIB_DIR "${CMAKE_SOURCE_DIR}/dlib")
add_subdirectory(${DLIB_DIR}/dlib dlib_build)

include_directories(
    ${OpenCV_INCLUDE_DIRS}
    ${REALSENSE2_INCLUDE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${DLIB_DIR}
)

# 原始碼檔案
file(GLOB_RECURSE SRC_FILES CONFIGURE_DEPENDS src/*.cpp)
file(GLOB_RECURSE HEADER_FILES CONFIGURE_DEPENDS include/*.hpp include/*.h)

add_executable(${PROJECT_NAME}
    ${SRC_FILES}
    ${HEADER_FILES}
)

target_link_libraries(${PROJECT_NAME}
    ${OpenCV_LIBS}
    ${REALSENSE2_LIBRARY}
    dlib::dlib
)

# 複製模型文件到輸出目錄
add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${CMAKE_SOURCE_DIR}/shape_predictor_68_face_landmarks.dat"
    $<TARGET_FILE_DIR:${PROJECT_NAME}>
)

# 複製 DLL 到輸出目錄 (Windows)
if(WIN32)
    # 複製 RealSense DLLs
    add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_SOURCE_DIR}/Driver/realsense2/bin/x64/realsense2.dll"
        $<TARGET_FILE_DIR:${PROJECT_NAME}>
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_SOURCE_DIR}/Driver/realsense2/bin/x64/realsense2-ae.dll"
        $<TARGET_FILE_DIR:${PROJECT_NAME}>
    )

    # 複製 OpenCV DLLs
    set(OPENCV_BIN_DIR "D:/lips_metric_project/flutter_vision_win_deps/opencv/x64/vc16/bin")
    set(OPENCV_DLLS
        opencv_core460.dll
        opencv_highgui460.dll
        opencv_imgproc460.dll
        opencv_imgcodecs460.dll
        opencv_videoio460.dll
        opencv_video460.dll
        opencv_calib3d460.dll
        opencv_features2d460.dll
        opencv_flann460.dll
        opencv_objdetect460.dll
        opencv_dnn460.dll
    )

    foreach(DLL ${OPENCV_DLLS})
        add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${OPENCV_BIN_DIR}/${DLL}"
            $<TARGET_FILE_DIR:${PROJECT_NAME}>
        )
    endforeach()
endif()
