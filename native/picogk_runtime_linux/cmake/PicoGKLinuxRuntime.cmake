# Build PicoGK C++20 OpenVDB runtime library (picogk.26.so + libpicogk.so symlink).
set(PICOGK_LEGACY_RUNTIME_DIR "${PICOGK_UPSTREAM_ROOT}/PicoGKRuntime")
set(PICOGK_IMGUI_DIR "${PICOGK_UPSTREAM_ROOT}/third_party/imgui")

file(GLOB_RECURSE PICOGK_LEGACY_SOURCES CONFIGURE_DEPENDS
    "${PICOGK_LEGACY_RUNTIME_DIR}/Source/*.cpp"
    "${PICOGK_LEGACY_RUNTIME_DIR}/Source/*.c")
if(NOT PICOGK_LEGACY_SOURCES)
    message(FATAL_ERROR "No PicoGKRuntime/Source files found under ${PICOGK_LEGACY_RUNTIME_DIR}")
endif()

set(PICOGK_IMGUI_SOURCES
    "${PICOGK_IMGUI_DIR}/imgui.cpp"
    "${PICOGK_IMGUI_DIR}/imgui_draw.cpp"
    "${PICOGK_IMGUI_DIR}/imgui_tables.cpp"
    "${PICOGK_IMGUI_DIR}/imgui_widgets.cpp"
    "${PICOGK_IMGUI_DIR}/imgui_demo.cpp"
    "${PICOGK_IMGUI_DIR}/backends/imgui_impl_glfw.cpp"
    "${PICOGK_IMGUI_DIR}/backends/imgui_impl_opengl3.cpp")

add_library(PicoGKRuntime SHARED ${PICOGK_LEGACY_SOURCES} ${PICOGK_IMGUI_SOURCES})

target_compile_definitions(PicoGKRuntime PRIVATE
    PICOGK_BUILD_LIBRARY
    $<$<CONFIG:Debug>:DEBUG_BUILD>)

target_include_directories(PicoGKRuntime
    PUBLIC "${PICOGK_LEGACY_RUNTIME_DIR}/API"
    PRIVATE
        "${PICOGK_LEGACY_RUNTIME_DIR}/Source"
        "${PICOGK_IMGUI_DIR}"
        "${PICOGK_IMGUI_DIR}/backends")

target_link_libraries(PicoGKRuntime PRIVATE PicoGK::PicoVDB glfw OpenGL::GL)

set_target_properties(PicoGKRuntime PROPERTIES
    OUTPUT_NAME "picogk.26"
    PREFIX ""
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/archive"
    LIBRARY_OUTPUT_DIRECTORY "${PICOGK_NATIVE_OUTPUT_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${PICOGK_NATIVE_OUTPUT_DIR}"
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
    DEBUG_POSTFIX "d")

foreach(_config DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set_target_properties(PicoGKRuntime PROPERTIES
        ARCHIVE_OUTPUT_DIRECTORY_${_config} "${CMAKE_CURRENT_BINARY_DIR}/archive/${_config}"
        LIBRARY_OUTPUT_DIRECTORY_${_config} "${PICOGK_NATIVE_OUTPUT_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_${_config} "${PICOGK_NATIVE_OUTPUT_DIR}")
endforeach()

if(UNIX)
    set_target_properties(PicoGKRuntime PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN")
endif()
set_target_properties(PicoGKRuntime PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH_USE_LINK_PATH FALSE)

if(UNIX)
    add_custom_command(TARGET PicoGKRuntime POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "$<TARGET_FILE:TBB::tbb>"
            "${PICOGK_NATIVE_OUTPUT_DIR}/$<TARGET_SONAME_FILE_NAME:TBB::tbb>"
        COMMAND "${CMAKE_COMMAND}" -E create_symlink
            "$<TARGET_FILE_NAME:PicoGKRuntime>"
            "${PICOGK_NATIVE_OUTPUT_DIR}/libpicogk.so"
        COMMENT "Staging oneTBB and libpicogk.so symlink alongside picogk.26.so")
endif()
