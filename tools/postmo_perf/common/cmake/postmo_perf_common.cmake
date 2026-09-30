include(CheckCXXCompilerFlag)

set(HOUMO_ENGINE_DIR $ENV{HOUMO_EXAMPLES_PATH}/utils/cpp/houmo_engine)
set(HOUMO_PLATFORM_ANDROID FALSE)
set(HOUMO_PLATFORM_WINDOWS FALSE)
set(HOUMO_PLATFORM_LINUX FALSE)
set(HOUMO_PLATFORM_NAME "unknown")
set(HOUMO_NEED_PTHREAD FALSE)
set(THIRDPARTY_PATH $ENV{HOUMO_EXAMPLES_PATH}/3rdparty)
set(POSTMO_PERF_ROOT ${CMAKE_CURRENT_LIST_DIR}/../..)

if(ANDROID_ABI)
  set(HOUMO_PLATFORM_ANDROID TRUE)
  include($ENV{HOUMO_EXAMPLES_PATH}/cmake/platforms/android.cmake)
elseif(MSVC)
  set(HOUMO_PLATFORM_WINDOWS TRUE)
  include($ENV{HOUMO_EXAMPLES_PATH}/cmake/platforms/windows.cmake)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(HOUMO_PLATFORM_LINUX TRUE)
  include($ENV{HOUMO_EXAMPLES_PATH}/cmake/platforms/linux.cmake)
elseif(CMAKE_SYSTEM_NAME STREQUAL "OHOS")
  set(HOUMO_PLATFORM_OHOS TRUE)
  include($ENV{HOUMO_EXAMPLES_PATH}/cmake/platforms/ohos.cmake)
else()
  message(FATAL_ERROR "Unsupported platform: ${CMAKE_SYSTEM_NAME}")
endif()

message(STATUS "HOUMO platform: ${HOUMO_PLATFORM_NAME}")

check_cxx_compiler_flag("${HOUMO_CXX17_FLAG}" SUPPORT_CXX17)
if(NOT SUPPORT_CXX17)
  message(FATAL_ERROR "C++17 is required to build ${PROJECT_NAME}")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_compile_options(${HOUMO_COMPILE_OPTIONS})
if(MSVC)
  add_compile_options(/DNOMINMAX /DEIGEN_MPL2_ONLY)
else()
  add_compile_options(-DEIGEN_MPL2_ONLY)
endif()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if(HOUMO_RELEASE_FLAGS)
  set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} ${HOUMO_RELEASE_FLAGS}")
endif()
if(HOUMO_DEBUG_FLAGS)
  set(CMAKE_CXX_FLAGS_DEBUG "${HOUMO_DEBUG_FLAGS}")
endif()

if(MSVC)
  set(ORIGINAL_CXX_FLAGS ${CMAKE_CXX_FLAGS})
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /wd4267 /wd4244")
endif()
include($ENV{HOUMO_EXAMPLES_PATH}/cmake/yaml-cpp.cmake)
if(MSVC)
  set(CMAKE_CXX_FLAGS ${ORIGINAL_CXX_FLAGS})
endif()

include("$ENV{HOUMO_EXAMPLES_PATH}/cmake/tcim_runtime.cmake")
include("$ENV{HOUMO_EXAMPLES_PATH}/cmake/houmo_engine.cmake")

include_directories(
  $ENV{HOUMO_SDK_PATH}/hal/export/include
  $ENV{HOUMO_SDK_PATH}/hal/include
  ${POSTMO_PERF_ROOT}/common/include
  ${THIRDPARTY_PATH}
)

link_directories(
  $ENV{HOUMO_SDK_PATH}/hal/lib
)

set(POSTMO_PERF_COMMON_SOURCES
  ${POSTMO_PERF_ROOT}/common/src/perf_dumper/perf_dumper.cc
  ${POSTMO_PERF_ROOT}/common/src/host_monitor/host_monitor.cc
  ${POSTMO_PERF_ROOT}/common/src/device_monitor/device_monitor.cc
)

function(postmo_perf_link_common target)
  set(PERF_LIBS
    ${TCIM_LIBRARY}
    yaml-cpp
    houmo_engine
  )
  if(HOUMO_NEED_PTHREAD)
    list(APPEND PERF_LIBS pthread)
  endif()
  if(NOT MSVC)
    list(APPEND PERF_LIBS hal_xh2a ${CMAKE_DL_LIBS})
  endif()
  if(HOUMO_EXTRA_LIBS)
    list(APPEND PERF_LIBS ${HOUMO_EXTRA_LIBS})
  endif()
  if(MSVC)
    list(APPEND PERF_LIBS libhal_xh2a ws2_32 Userenv ntdll Bcrypt kernel32)
  endif()
  target_link_libraries(${target} PRIVATE ${PERF_LIBS} ${ARGN})
endfunction()
