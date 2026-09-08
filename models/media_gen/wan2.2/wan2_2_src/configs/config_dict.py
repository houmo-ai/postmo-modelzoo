# Copyright 2026 HOUMO AI
# SPDX-License-Identifier: Apache-2.0

class ConfigDict(dict):
    """Small attribute-access dictionary used by the vendored Wan configs."""

    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__
