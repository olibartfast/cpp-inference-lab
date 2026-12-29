add_library(depth_anything_v2_lib STATIC depth_anything_v2.cpp)
add_library(depthanythingv2::depth_anything_v2 ALIAS depth_anything_v2_lib)

target_compile_options(depth_anything_v2_lib PRIVATE ${PROJECT_WARNING_FLAGS})
target_include_directories(depth_anything_v2_lib
    PUBLIC "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
)
target_include_directories(depth_anything_v2_lib SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS})
target_link_libraries(depth_anything_v2_lib PUBLIC ${OpenCV_LIBS})

if(DEPTHANYTHINGV2_WITH_ONNX_RUNTIME)
    target_compile_definitions(depth_anything_v2_lib PUBLIC DEPTHANYTHINGV2_WITH_ONNX_RUNTIME=1)
    target_include_directories(depth_anything_v2_lib SYSTEM PRIVATE ${DEPTHANYTHINGV2_ONNXRUNTIME_INCLUDE_DIR})
    target_link_libraries(depth_anything_v2_lib PUBLIC ${DEPTHANYTHINGV2_ONNXRUNTIME_LIBRARY})
    if(DEPTHANYTHINGV2_ONNXRUNTIME_LIBRARY_DIR)
        set_property(TARGET depth_anything_v2_lib APPEND PROPERTY
            INTERFACE_LINK_DIRECTORIES "${DEPTHANYTHINGV2_ONNXRUNTIME_LIBRARY_DIR}")
        set_property(TARGET depth_anything_v2_lib PROPERTY
            BUILD_RPATH "${DEPTHANYTHINGV2_ONNXRUNTIME_LIBRARY_DIR}")
        set_property(TARGET depth_anything_v2_lib PROPERTY
            INSTALL_RPATH "${DEPTHANYTHINGV2_ONNXRUNTIME_LIBRARY_DIR}")
    endif()
endif()

if(DEPTHANYTHINGV2_USE_TENSORRT)
    target_compile_definitions(depth_anything_v2_lib PUBLIC DEPTHANYTHINGV2_WITH_TENSORRT=1)
    target_include_directories(depth_anything_v2_lib SYSTEM PRIVATE ${DEPTHANYTHINGV2_TENSORRT_INCLUDE_DIR})
    target_link_libraries(depth_anything_v2_lib PUBLIC
        ${DEPTHANYTHINGV2_TENSORRT_LIBRARY}
        ${DEPTHANYTHINGV2_TENSORRT_ONNX_PARSER}
        ${DEPTHANYTHINGV2_CUDA_RUNTIME_LIBRARY}
    )
    get_filename_component(DEPTHANYTHINGV2_TENSORRT_LIBRARY_DIR
                           "${DEPTHANYTHINGV2_TENSORRT_LIBRARY}" DIRECTORY)
    if(DEPTHANYTHINGV2_TENSORRT_LIBRARY_DIR)
        set_property(TARGET depth_anything_v2_lib APPEND PROPERTY
            INTERFACE_LINK_DIRECTORIES "${DEPTHANYTHINGV2_TENSORRT_LIBRARY_DIR}")
        set_property(TARGET depth_anything_v2_lib PROPERTY
            BUILD_RPATH "${DEPTHANYTHINGV2_TENSORRT_LIBRARY_DIR}")
        set_property(TARGET depth_anything_v2_lib PROPERTY
            INSTALL_RPATH "${DEPTHANYTHINGV2_TENSORRT_LIBRARY_DIR}")
    endif()
endif()
