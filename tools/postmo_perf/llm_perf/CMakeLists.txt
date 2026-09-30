set(LLM_PERF_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/src/utils/perf_tracker/inference_perf_tracker.cc
  ${CMAKE_CURRENT_LIST_DIR}/src/utils/HmEmbedding.cc
  ${CMAKE_CURRENT_LIST_DIR}/src/vlm/HmvllmInfer.cc
  ${CMAKE_CURRENT_LIST_DIR}/src/llm/HmllmInfer.cc
  ${CMAKE_CURRENT_LIST_DIR}/src/llm/HmllmInferMultiBatch.cc
  ${CMAKE_CURRENT_LIST_DIR}/llm_perf.cc
)

set(LLM_PERF_INCLUDE_DIRS
  ${CMAKE_CURRENT_LIST_DIR}
  ${CMAKE_CURRENT_LIST_DIR}/include
)
