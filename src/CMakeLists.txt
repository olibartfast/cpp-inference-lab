add_library(foundation_stereo_lib STATIC foundation_stereo.cpp)
add_library(foundationstereo::foundation_stereo ALIAS foundation_stereo_lib)

target_compile_options(foundation_stereo_lib PRIVATE ${PROJECT_WARNING_FLAGS})
target_include_directories(foundation_stereo_lib
    PUBLIC "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
)
target_include_directories(foundation_stereo_lib SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS})
target_link_libraries(foundation_stereo_lib PUBLIC ${OpenCV_LIBS})

if(FOUNDATIONSTEREO_WITH_ONNX_RUNTIME)
    target_compile_definitions(foundation_stereo_lib PUBLIC FOUNDATIONSTEREO_WITH_ONNX_RUNTIME=1)
    target_include_directories(foundation_stereo_lib SYSTEM PRIVATE ${FOUNDATIONSTEREO_ONNXRUNTIME_INCLUDE_DIR})
    target_link_libraries(foundation_stereo_lib PUBLIC ${FOUNDATIONSTEREO_ONNXRUNTIME_LIBRARY})
    if(FOUNDATIONSTEREO_ONNXRUNTIME_LIBRARY_DIR)
        set_property(TARGET foundation_stereo_lib APPEND PROPERTY
            INTERFACE_LINK_DIRECTORIES "${FOUNDATIONSTEREO_ONNXRUNTIME_LIBRARY_DIR}")
        set_property(TARGET foundation_stereo_lib PROPERTY
            BUILD_RPATH "${FOUNDATIONSTEREO_ONNXRUNTIME_LIBRARY_DIR}")
        set_property(TARGET foundation_stereo_lib PROPERTY
            INSTALL_RPATH "${FOUNDATIONSTEREO_ONNXRUNTIME_LIBRARY_DIR}")
    endif()
endif()

if(FOUNDATIONSTEREO_USE_TENSORRT)
    target_compile_definitions(foundation_stereo_lib PUBLIC FOUNDATIONSTEREO_WITH_TENSORRT=1)
    target_include_directories(foundation_stereo_lib SYSTEM PRIVATE ${FOUNDATIONSTEREO_TENSORRT_INCLUDE_DIR})
    target_link_libraries(foundation_stereo_lib PUBLIC
        ${FOUNDATIONSTEREO_TENSORRT_LIBRARY}
        ${FOUNDATIONSTEREO_TENSORRT_ONNX_PARSER}
        ${FOUNDATIONSTEREO_CUDA_RUNTIME_LIBRARY}
    )
    get_filename_component(FOUNDATIONSTEREO_TENSORRT_LIBRARY_DIR
                           "${FOUNDATIONSTEREO_TENSORRT_LIBRARY}" DIRECTORY)
    if(FOUNDATIONSTEREO_TENSORRT_LIBRARY_DIR)
        set_property(TARGET foundation_stereo_lib APPEND PROPERTY
            INTERFACE_LINK_DIRECTORIES "${FOUNDATIONSTEREO_TENSORRT_LIBRARY_DIR}")
        set_property(TARGET foundation_stereo_lib PROPERTY
            BUILD_RPATH "${FOUNDATIONSTEREO_TENSORRT_LIBRARY_DIR}")
        set_property(TARGET foundation_stereo_lib PROPERTY
            INSTALL_RPATH "${FOUNDATIONSTEREO_TENSORRT_LIBRARY_DIR}")
    endif()
endif()
