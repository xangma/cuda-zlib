# Copyright (c) 2026 xangma
# SPDX-License-Identifier: MIT

"""JAX device convenience API for the native CUDA FFI backend."""

from . import _codec
from ._errors import BackendUnavailable


def _admit(device):
    _codec._validate_device(device)
    if type(device) is int:
        raise BackendUnavailable("CUDA JAX device required")
    return int(device.local_hardware_id)


def decompress_zlib(payload, expected_bytes, *, device, index=None):
    _admit(device)
    return _codec.decompress_zlib(payload, expected_bytes, device, index=index)


def compress_zlib(data, *, device, chunk_bytes=32768, return_index=False):
    _admit(device)
    return _codec.compress_zlib(
        data, device, chunk_bytes=chunk_bytes, return_index=return_index)


def compress_zlib_padded(data, *, device, chunk_bytes=32768, return_index=False):
    _admit(device)
    return _codec.compress_zlib_padded(
        data, device, chunk_bytes=chunk_bytes, return_index=return_index)


def decompress_zlib_checked(payload, expected_bytes, *, device, index=None):
    _admit(device)
    return _codec.decompress_zlib_checked(payload, expected_bytes, device, index=index)
