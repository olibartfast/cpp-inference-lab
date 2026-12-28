set(FF_SOURCES
    core/preprocessing.cpp
    core/postprocessing.cpp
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
    target_link_libraries(ff_inference_lib PUBLIC ${TORCH_LIBRARIES})
    target_compile_options(ff_inference_lib PRIVATE ${TORCH_CXX_FLAGS})
    target_include_directories(ff_inference_lib SYSTEM PRIVATE ${TORCH_INCLUDE_DIRS})
endif()
