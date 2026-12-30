set(FF_SOURCES
    core/preprocessing.cpp
    core/postprocessing.cpp
    depth/depth_frontend.cpp
)

if(FOUNDATIONFLOW_WITH_TORCH)
    list(APPEND FF_SOURCES
        models/weights.cpp
        models/dinov3.cpp
        models/pyramids.cpp
        models/rigid_prior.cpp
        models/fusion.cpp
        models/decoder.cpp
        models/engine.cpp
    )
endif()

add_library(ff_inference_lib STATIC ${FF_SOURCES})
add_library(foundationflow::inference ALIAS ff_inference_lib)

target_compile_options(ff_inference_lib PRIVATE ${PROJECT_WARNING_FLAGS})
target_include_directories(ff_inference_lib
    PUBLIC "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
    PRIVATE "${PROJECT_SOURCE_DIR}/src"
)
target_include_directories(ff_inference_lib SYSTEM PUBLIC "${OpenCV_INCLUDE_DIRS}")
target_link_libraries(ff_inference_lib PUBLIC ${OpenCV_LIBS})

if(FOUNDATIONFLOW_WITH_TORCH)
    target_compile_definitions(ff_inference_lib PUBLIC FOUNDATIONFLOW_WITH_TORCH=1)
    target_link_libraries(ff_inference_lib PUBLIC ${TORCH_LIBRARIES} PRIVATE nlohmann_json::nlohmann_json stio::torch)
    target_compile_options(ff_inference_lib PRIVATE ${TORCH_CXX_FLAGS})
    target_include_directories(ff_inference_lib SYSTEM PRIVATE ${TORCH_INCLUDE_DIRS})
endif()

if(FOUNDATIONFLOW_WITH_ONNX_RUNTIME)
    target_compile_definitions(ff_inference_lib PRIVATE FOUNDATIONFLOW_WITH_ONNX_RUNTIME=1)
    target_include_directories(ff_inference_lib SYSTEM PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
    target_link_libraries(ff_inference_lib PUBLIC ${ONNXRUNTIME_LIBRARY})
    if(ONNXRUNTIME_LIBRARY_DIR)
        set_property(TARGET ff_inference_lib APPEND PROPERTY INTERFACE_LINK_DIRECTORIES "${ONNXRUNTIME_LIBRARY_DIR}")
        get_target_property(_ff_existing_rpath ff_inference_lib BUILD_RPATH)
        if(NOT _ff_existing_rpath)
            set(_ff_existing_rpath "")
        endif()
        set_property(TARGET ff_inference_lib PROPERTY BUILD_RPATH "${_ff_existing_rpath};${ONNXRUNTIME_LIBRARY_DIR}")
        set_property(TARGET ff_inference_lib PROPERTY INSTALL_RPATH "${ONNXRUNTIME_LIBRARY_DIR}")
    endif()
endif()

if(FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS)
    target_compile_definitions(ff_inference_lib PRIVATE FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS=1)
    target_link_libraries(ff_inference_lib PUBLIC
        depthanythingv2::depth_anything_v2
        da3::inference
        foundationstereo::foundation_stereo
    )
endif()

# The external depth repositories can instead be built with their native TensorRT 11 backends
# (no ONNX Runtime needed): FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS=ON plus
# FOUNDATIONFLOW_DEPTH_USE_TENSORRT=ON and a pre-staged FOUNDATIONFLOW_TENSORRT_ROOTDIR.
if(FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS AND FOUNDATIONFLOW_DEPTH_USE_TENSORRT)
    target_compile_definitions(ff_inference_lib PRIVATE FOUNDATIONFLOW_DEPTH_TENSORRT=1)
    set(_ff_trt_library_dir "${FOUNDATIONFLOW_TENSORRT_ROOTDIR}/lib")
    target_link_directories(ff_inference_lib PUBLIC "${_ff_trt_library_dir}")
    target_link_options(ff_inference_lib INTERFACE "-Wl,-rpath,${_ff_trt_library_dir}")
    target_include_directories(ff_inference_lib SYSTEM PRIVATE "${FOUNDATIONFLOW_TENSORRT_ROOTDIR}/include")
endif()
