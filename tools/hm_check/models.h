/*
 * Copyright (c) 2025 HOUMO AI
 *
 * File: models.h
 * Description:
 *   HM System Check Models Header File - Defines the EmbeddedModel structure
 * and function declarations for accessing embedded model data used in
 * system performance testing.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

/** Embedded model binary and the performance metadata used by hm-check. */
struct EmbeddedModel {
    /** Model identifier. */
    std::string name;
    /** Address of the embedded model binary. */
    const void *data;
    /** Size of the embedded model binary in bytes. */
    size_t size;
    /** Floating-point operations per model invocation, in TFLOP. */
    float compute_tflops_per_run{0};
    /** Bytes read by one model invocation. */
    int64_t read_data_size{0};
    /** Bytes written by one model invocation. */
    int64_t write_data_size{0};
};

/**
 * Find an embedded model by name.
 *
 * @param name Model identifier.
 * @return Model metadata and binary, or std::nullopt when it is not found.
 */
std::optional<EmbeddedModel> get_model(const std::string &name);
