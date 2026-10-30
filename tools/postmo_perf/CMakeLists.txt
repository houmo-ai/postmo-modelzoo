cmake_minimum_required(VERSION 3.16.3)
project(postmo_perf)

include(${CMAKE_CURRENT_LIST_DIR}/common/cmake/postmo_perf_common.cmake)

include($ENV{HOUMO_EXAMPLES_PATH}/models/tts/qwen3-tts/cpp/cmake/qwen3_tts_frontend.cmake)
add_qwen3_tts_streaming_frontend(postmo_perf_qwen3_tts_frontend)
include(${CMAKE_CURRENT_SOURCE_DIR}/llm_perf/CMakeLists.txt)
include(${CMAKE_CURRENT_SOURCE_DIR}/asr_perf/CMakeLists.txt)
include(${CMAKE_CURRENT_SOURCE_DIR}/tts_perf/CMakeLists.txt)
include(${CMAKE_CURRENT_SOURCE_DIR}/embedding_perf/CMakeLists.txt)
include(${CMAKE_CURRENT_SOURCE_DIR}/reranker_perf/CMakeLists.txt)

set(POSTMO_PERF_SOURCES
  ${POSTMO_PERF_COMMON_SOURCES}
  postmo_perf.cc
  ${LLM_PERF_SOURCES}
  ${ASR_PERF_SOURCES}
  ${TTS_PERF_SOURCES}
  ${EMBEDDING_PERF_SOURCES}
  ${RERANKER_PERF_SOURCES}
)

add_executable(postmo_perf ${POSTMO_PERF_SOURCES})
target_include_directories(postmo_perf PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${LLM_PERF_INCLUDE_DIRS}
  ${ASR_PERF_INCLUDE_DIRS}
  ${TTS_PERF_INCLUDE_DIRS}
  ${EMBEDDING_PERF_INCLUDE_DIRS}
  ${RERANKER_PERF_INCLUDE_DIRS}
  ${CMAKE_CURRENT_SOURCE_DIR}/common/include
)
target_compile_definitions(postmo_perf PRIVATE
  POSTMO_PERF_LLM
  POSTMO_PERF_ASR
  POSTMO_PERF_TTS
)
postmo_perf_link_common(postmo_perf postmo_perf_qwen3_tts_frontend)

install(TARGETS postmo_perf DESTINATION .)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/convert_embed.py
        DESTINATION .
        PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE
                    GROUP_READ GROUP_EXECUTE
                    WORLD_READ WORLD_EXECUTE)
