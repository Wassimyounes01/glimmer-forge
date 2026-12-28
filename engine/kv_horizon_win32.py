"""
Windows Win32 Direct-I/O HorizonKV (DC-Box) Engine for Glimmer 1.5's 13 NoPE Global Layers.

Solves the Unix fcntl / F_NOCACHE blocker on Windows documented in HKV research by
implementing native Win32 FILE_FLAG_NO_BUFFERING Direct-I/O with VirtualAlloc
4096-byte page/sector-aligned memory buffers spilling cold INT8 K/V blocks to NVMe
(configurable via GLIMMERFORGE_KV_HORIZON_DIR) with ZERO Windows OS page-cache bloat.

Architectural Exploitation of Glimmer 1.5:
  - 52 total layers = 39 SWA layers (window=2048, rope_theta=500000) +
    13 Global NoPE layers (indices 3,7,11,15,19,23,27,31,35,39,43,47,51, layer_rope_theta=0).
  - Because all 13 global layers use NoPE (layer_rope_theta == 0), stored K vectors are
    strictly position-invariant: cross-slot prefix reuse, non-contiguous top-k block
    selection, and DC-Box exact upper-bound pruning incur ZERO RoPE phase-rotation distortion!

Exact DC-Box Upper Bound (Dual-Channel Exact Min-Max + Midpoint Box-Bound):
  UB(q, B) = sum_d (q_d >= 0 ? q_d * k_max[d] : q_d * k_min[d])
           = dot(q, k_mid) + dot(|q|, k_rad)
  where k_min <= k_true <= k_max AND k_min <= k_deq <= k_max coordinatewise,
  guaranteeing ZERO false-negative bound violations (exact_dot <= UB(q, B) for 100% of queries).

Dependencies: Python 3.12 stdlib + numpy only (runs on both .convert and .venv).
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import heapq
import math
import os
import struct
import sys
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engine.config import load_config as _load_gf_config
from engine.maya_strata_guards import GlimmerArchSpec

# ---------------------------------------------------------------------------
# Win32 Constants & Strict 64-bit ctypes Function Prototypes
# ---------------------------------------------------------------------------

SECTOR_ALIGNMENT = 4096
DEFAULT_L4_ARCHIVE_DIR = Path(_load_gf_config()["kv_horizon_dir"])

GENERIC_READ = 0x80000000
GENERIC_WRITE = 0x40000000
FILE_SHARE_READ = 0x00000001
FILE_SHARE_WRITE = 0x00000002
CREATE_ALWAYS = 2
OPEN_EXISTING = 3
OPEN_ALWAYS = 4

FILE_ATTRIBUTE_NORMAL = 0x00000080
FILE_FLAG_WRITE_THROUGH = 0x80000000
FILE_FLAG_NO_BUFFERING = 0x20000000
FILE_FLAG_RANDOM_ACCESS = 0x10000000

FILE_BEGIN = 0
MEM_COMMIT = 0x1000
MEM_RESERVE = 0x2000
MEM_RELEASE = 0x8000
PAGE_READWRITE = 0x04

INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

_IS_WINDOWS = os.name == "nt"

if _IS_WINDOWS:
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _CreateFileW = _kernel32.CreateFileW
    _CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    _CreateFileW.restype = wintypes.HANDLE

    _ReadFile = _kernel32.ReadFile
    _ReadFile.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    ]
    _ReadFile.restype = wintypes.BOOL

    _WriteFile = _kernel32.WriteFile
    _WriteFile.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    ]
    _WriteFile.restype = wintypes.BOOL

    _SetFilePointerEx = _kernel32.SetFilePointerEx
    _SetFilePointerEx.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        wintypes.DWORD,
    ]
    _SetFilePointerEx.restype = wintypes.BOOL

    _FlushFileBuffers = _kernel32.FlushFileBuffers
    _FlushFileBuffers.argtypes = [wintypes.HANDLE]
    _FlushFileBuffers.restype = wintypes.BOOL

    _CloseHandle = _kernel32.CloseHandle
    _CloseHandle.argtypes = [wintypes.HANDLE]
    _CloseHandle.restype = wintypes.BOOL

    _VirtualAlloc = _kernel32.VirtualAlloc
    _VirtualAlloc.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        wintypes.DWORD,
        wintypes.DWORD,
    ]
    _VirtualAlloc.restype = ctypes.c_void_p

    _VirtualFree = _kernel32.VirtualFree
    _VirtualFree.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        wintypes.DWORD,
    ]
    _VirtualFree.restype = wintypes.BOOL

    _GetDiskFreeSpaceW = _kernel32.GetDiskFreeSpaceW
    _GetDiskFreeSpaceW.argtypes = [
        wintypes.LPCWSTR,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
    ]
    _GetDiskFreeSpaceW.restype = wintypes.BOOL


def align_up(value: int, alignment: int = SECTOR_ALIGNMENT) -> int:
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment ({alignment}) must be a power of 2")
    return (value + alignment - 1) & ~(alignment - 1)


def get_volume_sector_size(path: Path | str) -> int:
    """Query logical bytes-per-sector via Win32 GetDiskFreeSpaceW, clamped to >= 4096."""
    if not _IS_WINDOWS:
        return SECTOR_ALIGNMENT
    resolved = Path(path).resolve()
    drive = resolved.drive + "\\" if resolved.drive else "C:\\"
    spc = wintypes.DWORD(0)
    bps = wintypes.DWORD(0)
    fcl = wintypes.DWORD(0)
    tcl = wintypes.DWORD(0)
    ok = _GetDiskFreeSpaceW(drive, ctypes.byref(spc), ctypes.byref(bps), ctypes.byref(fcl), ctypes.byref(tcl))
    if not ok or bps.value <= 0:
        return SECTOR_ALIGNMENT
    return max(SECTOR_ALIGNMENT, int(bps.value))


class AlignedBuffer:
    """
    Page/sector-aligned memory buffer backed by Win32 VirtualAlloc (64 KiB aligned,
    strictly satisfying FILE_FLAG_NO_BUFFERING 4096-byte address & length alignment).
    """

    def __init__(self, size: int, alignment: int = SECTOR_ALIGNMENT) -> None:
        if size <= 0:
            raise ValueError("AlignedBuffer size must be > 0")
        self.alignment = max(SECTOR_ALIGNMENT, alignment)
        self.size = align_up(size, self.alignment)
        self._ptr: Optional[int] = None
        if not _IS_WINDOWS:
            raise OSError("Win32 VirtualAlloc requires Windows (os.name == 'nt').")
        ptr = _VirtualAlloc(None, self.size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
        if not ptr:
            err = ctypes.get_last_error()
            raise ctypes.WinError(err, f"VirtualAlloc({self.size}) failed")
        if ptr % self.alignment != 0:
            _VirtualFree(ptr, 0, MEM_RELEASE)
            raise RuntimeError(f"VirtualAlloc returned unaligned address 0x{ptr:x}")
        self._ptr = int(ptr)

    @property
    def address(self) -> int:
        if self._ptr is None:
            raise RuntimeError("AlignedBuffer has already been freed")
        return self._ptr

    def write_bytes(self, data: bytes | bytearray | memoryview) -> None:
        raw = memoryview(data)
        n = len(raw)
        if n > self.size:
            raise ValueError(f"Payload ({n} B) exceeds AlignedBuffer size ({self.size} B)")
        src = (ctypes.c_ubyte * n).from_buffer_copy(raw)
        ctypes.memmove(self.address, src, n)
        if n < self.size:
            ctypes.memset(self.address + n, 0, self.size - n)

    def read_bytes(self, length: Optional[int] = None) -> bytes:
        n = self.size if length is None else int(length)
        if n < 0 or n > self.size:
            raise ValueError(f"Requested length ({n}) out of bounds (0..{self.size})")
        return ctypes.string_at(self.address, n)

    def close(self) -> None:
        if self._ptr is not None:
            _VirtualFree(self._ptr, 0, MEM_RELEASE)
            self._ptr = None

    def __enter__(self) -> "AlignedBuffer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class Win32DirectIOFile:
    """
    Native Windows Direct-I/O file handle opened with FILE_FLAG_NO_BUFFERING
    (and optional FILE_FLAG_WRITE_THROUGH) to completely bypass the Windows OS
    system file cache when spilling cold KV blocks to NVMe.
    """

    def __init__(
        self,
        path: Path | str,
        *,
        create_new: bool = False,
        write_through: bool = False,
        sector_alignment: Optional[int] = None,
    ) -> None:
        if not _IS_WINDOWS:
            raise OSError("Win32DirectIOFile requires Windows (os.name == 'nt').")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        detected = get_volume_sector_size(self.path)
        self.sector_alignment = max(detected, sector_alignment or SECTOR_ALIGNMENT)
        self.write_through = write_through
        self.flags = FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS
        if write_through:
            self.flags |= FILE_FLAG_WRITE_THROUGH

        disposition = CREATE_ALWAYS if create_new else OPEN_ALWAYS
        handle = _CreateFileW(
            str(self.path),
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            None,
            disposition,
            self.flags,
            None,
        )
        if handle is None or handle == INVALID_HANDLE_VALUE:
            err = ctypes.get_last_error()
            raise ctypes.WinError(err, f"CreateFileW Direct-I/O failed for {self.path}")
        self._handle: Optional[int] = int(handle)
        self.bytes_written_direct = 0
        self.bytes_read_direct = 0
        self.write_ops = 0
        self.read_ops = 0

    def _check_alignment(self, offset: int, size: int) -> None:
        if offset < 0 or offset % self.sector_alignment != 0:
            raise ValueError(
                f"Direct-I/O offset ({offset}) must be a non-negative multiple of "
                f"sector_alignment ({self.sector_alignment})"
            )
        if size <= 0 or size % self.sector_alignment != 0:
            raise ValueError(
                f"Direct-I/O transfer size ({size}) must be a positive multiple of "
                f"sector_alignment ({self.sector_alignment})"
            )

    def _seek(self, offset: int) -> None:
        if self._handle is None:
            raise RuntimeError("Win32DirectIOFile handle is closed")
        new_pos = ctypes.c_int64(0)
        ok = _SetFilePointerEx(self._handle, ctypes.c_int64(offset), ctypes.byref(new_pos), FILE_BEGIN)
        if not ok:
            err = ctypes.get_last_error()
            raise ctypes.WinError(err, f"SetFilePointerEx({offset}) failed")

    def pwrite_aligned(self, offset: int, buf: AlignedBuffer, size: Optional[int] = None) -> int:
        n = buf.size if size is None else int(size)
        self._check_alignment(offset, n)
        if n > buf.size:
            raise ValueError(f"Write size ({n}) exceeds AlignedBuffer size ({buf.size})")
        self._seek(offset)
        written = wintypes.DWORD(0)
        ok = _WriteFile(self._handle, ctypes.c_void_p(buf.address), n, ctypes.byref(written), None)
        if not ok:
            err = ctypes.get_last_error()
            raise ctypes.WinError(err, f"WriteFile Direct-I/O failed at offset={offset}, size={n}")
        if written.value != n:
            raise IOError(f"Short Direct-I/O write: wrote {written.value} of {n} bytes")
        self.bytes_written_direct += n
        self.write_ops += 1
        return int(written.value)

    def pread_aligned(self, offset: int, buf: AlignedBuffer, size: Optional[int] = None) -> int:
        n = buf.size if size is None else int(size)
        self._check_alignment(offset, n)
        if n > buf.size:
            raise ValueError(f"Read size ({n}) exceeds AlignedBuffer size ({buf.size})")
        self._seek(offset)
        read_n = wintypes.DWORD(0)
        ok = _ReadFile(self._handle, ctypes.c_void_p(buf.address), n, ctypes.byref(read_n), None)
        if not ok:
            err = ctypes.get_last_error()
            raise ctypes.WinError(err, f"ReadFile Direct-I/O failed at offset={offset}, size={n}")
        if read_n.value != n:
            raise IOError(f"Short Direct-I/O read: read {read_n.value} of {n} bytes at offset={offset}")
        self.bytes_read_direct += n
        self.read_ops += 1
        return int(read_n.value)

    def pwrite_bytes(self, offset: int, payload: bytes) -> int:
        aligned_len = align_up(len(payload), self.sector_alignment)
        self._check_alignment(offset, aligned_len)
        with AlignedBuffer(aligned_len, self.sector_alignment) as buf:
            buf.write_bytes(payload)
            return self.pwrite_aligned(offset, buf, aligned_len)

    def pread_bytes(self, offset: int, size: int) -> bytes:
        self._check_alignment(offset, size)
        with AlignedBuffer(size, self.sector_alignment) as buf:
            self.pread_aligned(offset, buf, size)
            return buf.read_bytes(size)

    def flush(self) -> None:
        if self._handle is not None:
            _FlushFileBuffers(self._handle)

    def close(self) -> None:
        if self._handle is not None:
            _CloseHandle(self._handle)
            self._handle = None

    def __enter__(self) -> "Win32DirectIOFile":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Exact DC-Box Quantized Block & Exact Dual-Channel Upper/Lower Bounds
# ---------------------------------------------------------------------------

_BLOCK_MAGIC = b"GHKV"
_BLOCK_VERSION = 1
_HEADER_STRUCT = struct.Struct("<4sIIIIII")  # magic, ver, layer_idx, block_id, n_tokens, crc32, reserved


@dataclass
class DCBoxSummary:
    """
    Compact RAM-resident Dual-Channel Bounding Box for one KV block in one Global NoPE layer.
    Shapes: k_min, k_max, k_mid, k_rad all have shape (num_kv_heads, head_dim) in float32.
    """

    layer_idx: int
    block_id: int
    n_tokens: int
    k_min: np.ndarray  # float32 [H_kv, D]
    k_max: np.ndarray  # float32 [H_kv, D]
    k_mid: np.ndarray  # float64 [H_kv, D]
    k_rad: np.ndarray  # float64 [H_kv, D]
    disk_offset: int = -1
    content_hash: str = ""

    @property
    def ram_bytes(self) -> int:
        # Production index stores compact float32 k_min + k_max (2048 B for H_kv=2, D=128)
        return int(self.k_min.nbytes + self.k_max.nbytes)


@dataclass
class QuantizedKVBlock:
    """INT8 symmetric-per-token-per-head quantized KV block + exact DC-Box metadata."""

    layer_idx: int
    block_id: int
    n_tokens: int
    k_int8: np.ndarray    # int8 [T, H_kv, D]
    v_int8: np.ndarray    # int8 [T, H_kv, D]
    k_scale: np.ndarray   # float32 [T, H_kv]
    v_scale: np.ndarray   # float32 [T, H_kv]
    dcbox: DCBoxSummary

    def dequantize_k(self) -> np.ndarray:
        return self.k_int8.astype(np.float32) * self.k_scale[:, :, None]

    def dequantize_v(self) -> np.ndarray:
        return self.v_int8.astype(np.float32) * self.v_scale[:, :, None]

    @property
    def payload_bytes(self) -> int:
        return int(
            self.k_int8.nbytes + self.v_int8.nbytes + self.k_scale.nbytes + self.v_scale.nbytes
        )


def quantize_kv_block_with_dcbox(
    *,
    layer_idx: int,
    block_id: int,
    keys_fp32: np.ndarray,
    values_fp32: np.ndarray,
    content_hash: str = "",
) -> QuantizedKVBlock:
    """
    Quantize a [T, H_kv, D] FP32 K/V block to INT8 with per-token-per-head symmetric scale,
    and build an exact DC-Box enclosing BOTH original FP32 keys and dequantized INT8 keys.
    """
    k = np.asarray(keys_fp32, dtype=np.float32)
    v = np.asarray(values_fp32, dtype=np.float32)
    if k.ndim != 3 or v.ndim != 3 or k.shape != v.shape:
        raise ValueError(f"Expected matching 3D [T, H_kv, D] K/V tensors; got K={k.shape}, V={v.shape}")

    t_len = k.shape[0]
    k_max_abs = np.max(np.abs(k), axis=-1)
    v_max_abs = np.max(np.abs(v), axis=-1)
    k_scale = np.where(k_max_abs > 1e-8, k_max_abs / 127.0, 1.0).astype(np.float32)
    v_scale = np.where(v_max_abs > 1e-8, v_max_abs / 127.0, 1.0).astype(np.float32)

    k_int8 = np.clip(np.rint(k / k_scale[:, :, None]), -127, 127).astype(np.int8)
    v_int8 = np.clip(np.rint(v / v_scale[:, :, None]), -127, 127).astype(np.int8)

    k_deq = k_int8.astype(np.float32) * k_scale[:, :, None]

    # Exact dual-channel hull enclosing BOTH FP32 original keys AND INT8 reconstructed keys
    k_min = np.minimum(np.min(k, axis=0), np.min(k_deq, axis=0)).astype(np.float32)
    k_max = np.maximum(np.max(k, axis=0), np.max(k_deq, axis=0)).astype(np.float32)

    k_min_64 = k_min.astype(np.float64)
    k_max_64 = k_max.astype(np.float64)
    k_mid = 0.5 * (k_min_64 + k_max_64)
    k_rad = 0.5 * (k_max_64 - k_min_64)

    dcbox = DCBoxSummary(
        layer_idx=layer_idx,
        block_id=block_id,
        n_tokens=t_len,
        k_min=k_min,
        k_max=k_max,
        k_mid=k_mid,
        k_rad=k_rad,
        content_hash=content_hash,
    )
    return QuantizedKVBlock(
        layer_idx=layer_idx,
        block_id=block_id,
        n_tokens=t_len,
        k_int8=k_int8,
        v_int8=v_int8,
        k_scale=k_scale,
        v_scale=v_scale,
        dcbox=dcbox,
    )


def dcbox_upper_bound_piecewise(
    query: np.ndarray,
    k_min: np.ndarray,
    k_max: np.ndarray,
) -> np.ndarray:
    """
    Exact Dual-Channel Box upper bound (piecewise form, float64 exact accumulation):
      UB(q, B) = sum_d (q_d >= 0 ? q_d * k_max[d] : q_d * k_min[d])

    Supports:
      - query: [D], k_min/k_max: [..., D] -> returns [...]
      - query: [..., D], k_min/k_max: [..., D] -> returns [...]
    """
    q64 = np.asarray(query, dtype=np.float64)
    lo64 = np.asarray(k_min, dtype=np.float64)
    hi64 = np.asarray(k_max, dtype=np.float64)
    terms = np.where(q64 >= 0.0, q64 * hi64, q64 * lo64)
    return np.sum(terms, axis=-1)


def dcbox_lower_bound_piecewise(
    query: np.ndarray,
    k_min: np.ndarray,
    k_max: np.ndarray,
) -> np.ndarray:
    """Exact Dual-Channel Box lower bound: LB(q, B) = sum_d (q_d >= 0 ? q_d * k_min[d] : q_d * k_max[d])."""
    q64 = np.asarray(query, dtype=np.float64)
    lo64 = np.asarray(k_min, dtype=np.float64)
    hi64 = np.asarray(k_max, dtype=np.float64)
    terms = np.where(q64 >= 0.0, q64 * lo64, q64 * hi64)
    return np.sum(terms, axis=-1)


def dcbox_upper_bound_midpoint(
    query: np.ndarray,
    k_mid: np.ndarray,
    k_rad: np.ndarray,
) -> np.ndarray:
    """
    Algebraically equivalent Midpoint-Radius form of DC-Box upper bound:
      UB(q, B) = dot(q, k_mid) + dot(|q|, k_rad)
    Fast for batched GEMV over thousands of archived blocks.
    """
    q64 = np.asarray(query, dtype=np.float64)
    mid64 = np.asarray(k_mid, dtype=np.float64)
    rad64 = np.asarray(k_rad, dtype=np.float64)
    return np.sum(q64 * mid64, axis=-1) + np.sum(np.abs(q64) * rad64, axis=-1)


def dcbox_gqa_block_upper_bounds(
    query_heads: np.ndarray,
    k_mins: np.ndarray,
    k_maxs: np.ndarray,
    *,
    num_q_heads: int = 32,
    num_kv_heads: int = 2,
) -> np.ndarray:
    """
    Compute exact DC-Box upper bounds for Glimmer's 16:1 GQA layout.

    Args:
      query_heads: [H_q, D] (e.g. [32, 128])
      k_mins:      [N_blocks, H_kv, D]
      k_maxs:      [N_blocks, H_kv, D]

    Returns:
      ub_per_block_per_qhead: float64 [N_blocks, H_q]
    """
    q = np.asarray(query_heads, dtype=np.float64)
    lo = np.asarray(k_mins, dtype=np.float64)
    hi = np.asarray(k_maxs, dtype=np.float64)
    gqa = num_q_heads // num_kv_heads
    if q.shape[0] != num_q_heads or lo.shape[1] != num_kv_heads:
        raise ValueError(f"GQA mismatch: Q={q.shape}, k_min={lo.shape}")
    # Expand [N_blocks, H_kv, D] -> [N_blocks, H_q, D] via repeat along KV head axis
    lo_exp = np.repeat(lo, gqa, axis=1)
    hi_exp = np.repeat(hi, gqa, axis=1)
    return dcbox_upper_bound_piecewise(q[None, :, :], lo_exp, hi_exp)


# ---------------------------------------------------------------------------
# Tier 2: Win32 Direct-I/O L4 DC-Box Archive (per Global NoPE Layer)
# ---------------------------------------------------------------------------


class Win32HorizonL4LayerStore:
    """
    Direct-I/O NVMe L4 archive for ONE Glimmer Global NoPE layer.

    Layout on disk (fixed sector-aligned slot_stride per block):
      [0 .. 28)                  Header struct (magic, ver, layer_idx, block_id, n_tokens, crc32, reserved)
      [28 .. meta_end)           k_scale (fp32), v_scale (fp32), k_min (fp32), k_max (fp32)
      [meta_aligned .. k_end)    k_int8 (int8 [block_tokens, H_kv, D])
      [k_end .. v_end)           v_int8 (int8 [block_tokens, H_kv, D])
      [v_end .. slot_stride)     zero padding to exact 4096-byte sector multiple
    """

    def __init__(
        self,
        layer_idx: int,
        archive_dir: Path | str = DEFAULT_L4_ARCHIVE_DIR,
        *,
        block_tokens: int = 64,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        create_new: bool = True,
        write_through: bool = False,
    ) -> None:
        self.layer_idx = layer_idx
        self.archive_dir = Path(archive_dir)
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        self.block_tokens = block_tokens
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

        self.file_path = self.archive_dir / f"glimmer_nope_L{layer_idx:02d}.hkv"
        self.io = Win32DirectIOFile(
            self.file_path,
            create_new=create_new,
            write_through=write_through,
        )
        self.sector_alignment = self.io.sector_alignment

        # Fixed byte geometry for padded block slots
        self._scale_bytes = block_tokens * num_kv_heads * 4
        self._box_bytes = num_kv_heads * head_dim * 4
        self._meta_raw_bytes = _HEADER_STRUCT.size + 2 * self._scale_bytes + 2 * self._box_bytes
        self._meta_aligned_bytes = align_up(self._meta_raw_bytes, self.sector_alignment)
        self._kv_single_bytes = block_tokens * num_kv_heads * head_dim
        self.slot_stride = align_up(
            self._meta_aligned_bytes + 2 * self._kv_single_bytes,
            self.sector_alignment,
        )

        # RAM-resident DC-Box index for zero-I/O exact pruning
        self._summaries: Dict[int, DCBoxSummary] = {}
        self._next_slot_idx = 0
        self._io_buf = AlignedBuffer(self.slot_stride, self.sector_alignment)

        # Telemetry
        self.blocks_archived = 0
        self.blocks_fetched = 0
        self.blocks_pruned = 0

    def _pack_block(self, block: QuantizedKVBlock) -> bytes:
        t = block.n_tokens
        if t > self.block_tokens:
            raise ValueError(f"Block n_tokens ({t}) exceeds store block_tokens ({self.block_tokens})")

        # Pad partial tail blocks to fixed block_tokens layout
        k_pad = np.zeros((self.block_tokens, self.num_kv_heads, self.head_dim), dtype=np.int8)
        v_pad = np.zeros((self.block_tokens, self.num_kv_heads, self.head_dim), dtype=np.int8)
        ks_pad = np.ones((self.block_tokens, self.num_kv_heads), dtype=np.float32)
        vs_pad = np.ones((self.block_tokens, self.num_kv_heads), dtype=np.float32)

        k_pad[:t] = block.k_int8
        v_pad[:t] = block.v_int8
        ks_pad[:t] = block.k_scale
        vs_pad[:t] = block.v_scale

        meta_body = (
            ks_pad.tobytes()
            + vs_pad.tobytes()
            + block.dcbox.k_min.astype(np.float32).tobytes()
            + block.dcbox.k_max.astype(np.float32).tobytes()
        )
        kv_body = k_pad.tobytes() + v_pad.tobytes()
        crc = zlib.crc32(meta_body)
        crc = zlib.crc32(kv_body, crc) & 0xFFFFFFFF

        header = _HEADER_STRUCT.pack(
            _BLOCK_MAGIC,
            _BLOCK_VERSION,
            self.layer_idx,
            block.block_id,
            t,
            crc,
            0,
        )
        buf = bytearray(self.slot_stride)
        buf[0 : _HEADER_STRUCT.size] = header
        buf[_HEADER_STRUCT.size : _HEADER_STRUCT.size + len(meta_body)] = meta_body
        buf[self._meta_aligned_bytes : self._meta_aligned_bytes + len(kv_body)] = kv_body
        return bytes(buf)

    def _unpack_block(self, raw: bytes) -> QuantizedKVBlock:
        magic, ver, layer_idx, block_id, n_tokens, expected_crc, _ = _HEADER_STRUCT.unpack_from(raw, 0)
        if magic != _BLOCK_MAGIC or ver != _BLOCK_VERSION:
            raise ValueError(f"Corrupt HKV block header: magic={magic!r}, ver={ver}")
        if layer_idx != self.layer_idx:
            raise ValueError(f"Layer mismatch: expected {self.layer_idx}, got {layer_idx}")

        meta_len = 2 * self._scale_bytes + 2 * self._box_bytes
        meta_start = _HEADER_STRUCT.size
        meta_body = raw[meta_start : meta_start + meta_len]
        kv_start = self._meta_aligned_bytes
        kv_body = raw[kv_start : kv_start + 2 * self._kv_single_bytes]

        actual_crc = zlib.crc32(kv_body, zlib.crc32(meta_body)) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(
                f"CRC32 mismatch on layer {layer_idx} block {block_id}: "
                f"expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
            )

        p = 0
        ks = np.frombuffer(meta_body[p : p + self._scale_bytes], dtype=np.float32).reshape(
            self.block_tokens, self.num_kv_heads
        )[:n_tokens].copy()
        p += self._scale_bytes
        vs = np.frombuffer(meta_body[p : p + self._scale_bytes], dtype=np.float32).reshape(
            self.block_tokens, self.num_kv_heads
        )[:n_tokens].copy()
        p += self._scale_bytes
        k_min = np.frombuffer(meta_body[p : p + self._box_bytes], dtype=np.float32).reshape(
            self.num_kv_heads, self.head_dim
        ).copy()
        p += self._box_bytes
        k_max = np.frombuffer(meta_body[p : p + self._box_bytes], dtype=np.float32).reshape(
            self.num_kv_heads, self.head_dim
        ).copy()

        k_int8 = np.frombuffer(kv_body[0 : self._kv_single_bytes], dtype=np.int8).reshape(
            self.block_tokens, self.num_kv_heads, self.head_dim
        )[:n_tokens].copy()
        v_int8 = np.frombuffer(kv_body[self._kv_single_bytes : 2 * self._kv_single_bytes], dtype=np.int8).reshape(
            self.block_tokens, self.num_kv_heads, self.head_dim
        )[:n_tokens].copy()

        lo64 = k_min.astype(np.float64)
        hi64 = k_max.astype(np.float64)
        summary = DCBoxSummary(
            layer_idx=layer_idx,
            block_id=block_id,
            n_tokens=n_tokens,
            k_min=k_min,
            k_max=k_max,
            k_mid=0.5 * (lo64 + hi64),
            k_rad=0.5 * (hi64 - lo64),
        )
        return QuantizedKVBlock(
            layer_idx=layer_idx,
            block_id=block_id,
            n_tokens=n_tokens,
            k_int8=k_int8,
            v_int8=v_int8,
            k_scale=ks,
            v_scale=vs,
            dcbox=summary,
        )

    def write_block(self, block: QuantizedKVBlock) -> DCBoxSummary:
        if block.block_id in self._summaries:
            offset = self._summaries[block.block_id].disk_offset
        else:
            offset = self._next_slot_idx * self.slot_stride
            self._next_slot_idx += 1

        packed = self._pack_block(block)
        self._io_buf.write_bytes(packed)
        self.io.pwrite_aligned(offset, self._io_buf, self.slot_stride)
        block.dcbox.disk_offset = offset
        self._summaries[block.block_id] = block.dcbox
        self.blocks_archived = len(self._summaries)
        return block.dcbox

    def read_block(self, block_id: int) -> QuantizedKVBlock:
        summary = self._summaries.get(block_id)
        if summary is None or summary.disk_offset < 0:
            raise KeyError(f"Block {block_id} not found in L4 layer {self.layer_idx}")
        self.io.pread_aligned(summary.disk_offset, self._io_buf, self.slot_stride)
        raw = self._io_buf.read_bytes(self.slot_stride)
        block = self._unpack_block(raw)
        block.dcbox.disk_offset = summary.disk_offset
        block.dcbox.content_hash = summary.content_hash
        self.blocks_fetched += 1
        return block

    def retrieve_exact_topk(
        self,
        query: np.ndarray,
        *,
        kv_head: int = 0,
        top_k: int = 4,
    ) -> Tuple[List[Tuple[float, QuantizedKVBlock]], Dict[str, int]]:
        """
        Exact DC-Box Branch-and-Bound Top-K Block Retrieval via Win32 Direct-I/O.

        Zero false-negative guarantee:
          1. Computes exact DC-Box UB(q, B) for all archived blocks in RAM (zero disk I/O).
          2. Iterates blocks in strictly descending order of UB(q, B).
          3. Stops as soon as UB(q, B_next) <= tau_k (the k-th largest exact max-token
             dot product observed so far), guaranteeing no pruned block can enter top-k!
        """
        if not self._summaries or top_k <= 0:
            return [], {"total_blocks": len(self._summaries), "fetched": 0, "pruned": 0}

        q64 = np.asarray(query, dtype=np.float64)
        if q64.shape != (self.head_dim,):
            raise ValueError(f"Expected query shape ({self.head_dim},), got {q64.shape}")

        block_ids = list(self._summaries.keys())
        k_mins = np.stack([self._summaries[bid].k_min[kv_head] for bid in block_ids], axis=0)
        k_maxs = np.stack([self._summaries[bid].k_max[kv_head] for bid in block_ids], axis=0)
        ubs = dcbox_upper_bound_piecewise(q64[None, :], k_mins, k_maxs)

        order = np.argsort(-ubs, kind="mergesort")
        top_heap: List[Tuple[float, int, QuantizedKVBlock]] = []  # min-heap of size <= top_k
        fetched = 0
        pruned = 0

        for idx_pos, idx in enumerate(order):
            ub_val = float(ubs[idx])
            if len(top_heap) >= top_k and ub_val <= top_heap[0][0]:
                pruned = len(order) - idx_pos
                break

            bid = block_ids[int(idx)]
            blk = self.read_block(bid)
            fetched += 1
            k_deq = blk.dequantize_k()[:, kv_head, :].astype(np.float64)
            exact_score = float(np.max(k_deq @ q64))

            if len(top_heap) < top_k:
                heapq.heappush(top_heap, (exact_score, bid, blk))
            elif exact_score > top_heap[0][0]:
                heapq.heapreplace(top_heap, (exact_score, bid, blk))

        self.blocks_pruned += pruned
        results = sorted(
            [(score, blk) for score, _, blk in top_heap],
            key=lambda x: -x[0],
        )
        stats = {
            "total_blocks": len(block_ids),
            "fetched": fetched,
            "pruned": pruned,
        }
        return results, stats

    @property
    def disk_bytes_allocated(self) -> int:
        return self._next_slot_idx * self.slot_stride

    @property
    def ram_index_bytes(self) -> int:
        return sum(s.ram_bytes for s in self._summaries.values())

    def close(self) -> None:
        self._io_buf.close()
        self.io.close()


# ---------------------------------------------------------------------------
# Tier 1: Pinned RAM Radix Prefix Tree (NoPE Cross-Slot Zero-Distortion Reuse)
# ---------------------------------------------------------------------------


@dataclass
class _RadixEntry:
    prefix_hash: str
    block_id: int
    layer_idx: int
    block: QuantizedKVBlock
    ref_slots: set = field(default_factory=set)


class PinnedRAMRadixPrefixCache:
    """
    Tier 1 RAM Radix Prefix Tree for Glimmer's 13 NoPE Global layers.

    Because Glimmer's global layers have layer_rope_theta == 0, identical prefix
    blocks can be shared across arbitrary slots and positions with ZERO RoPE
    phase rotation distortion.
    """

    def __init__(self, max_bytes: int = 512 * 1024 * 1024) -> None:
        self.max_bytes = max_bytes
        self._entries: OrderedDict[Tuple[int, str], _RadixEntry] = OrderedDict()
        self._bytes_used = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def lookup(self, layer_idx: int, prefix_hash: str, slot_id: int = 0) -> Optional[QuantizedKVBlock]:
        key = (layer_idx, prefix_hash)
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        self.hits += 1
        entry.ref_slots.add(slot_id)
        self._entries.move_to_end(key)
        return entry.block

    def insert(
        self,
        layer_idx: int,
        prefix_hash: str,
        block: QuantizedKVBlock,
        slot_id: int = 0,
    ) -> List[QuantizedKVBlock]:
        """Insert block into Tier 1; returns any LRU-evicted blocks to spill to Tier 2 L4."""
        key = (layer_idx, prefix_hash)
        if key in self._entries:
            self._entries[key].ref_slots.add(slot_id)
            self._entries.move_to_end(key)
            return []

        entry = _RadixEntry(
            prefix_hash=prefix_hash,
            block_id=block.block_id,
            layer_idx=layer_idx,
            block=block,
            ref_slots={slot_id},
        )
        self._entries[key] = entry
        self._bytes_used += block.payload_bytes

        evicted: List[QuantizedKVBlock] = []
        while self._bytes_used > self.max_bytes and len(self._entries) > 1:
            _, old = self._entries.popitem(last=False)
            self._bytes_used -= old.block.payload_bytes
            self.evictions += 1
            evicted.append(old.block)
        return evicted

    @property
    def bytes_used(self) -> int:
        return self._bytes_used

    @property
    def num_blocks(self) -> int:
        return len(self._entries)


# ---------------------------------------------------------------------------
# 3-Tier Hybrid KV Horizon Manager (Glimmer 13 NoPE + 39 SWA Accounting)
# ---------------------------------------------------------------------------


class HybridKVHorizonManager:
    """
    3-Tier Hybrid KV Horizon Manager tailored to Glimmer 1.5 (52 layers):
      - 39 SWA layers stay strictly bounded in VRAM (sliding_window=2048 * parallel_slots).
      - 13 Global NoPE layers (layer_rope_theta=0) cascade seamlessly across:
          * Tier 0: Hot VRAM exact global window
          * Tier 1: Pinned RAM Radix Prefix Tree (cross-slot zero-RoPE-distortion reuse)
          * Tier 2: Win32 Direct-I/O L4 DC-Box NVMe Archive (zero OS page-cache bloat)
    """

    def __init__(
        self,
        *,
        arch: Optional[GlimmerArchSpec] = None,
        archive_dir: Path | str = DEFAULT_L4_ARCHIVE_DIR,
        block_tokens: int = 64,
        tier0_max_blocks_per_layer: int = 16,
        tier1_max_bytes: int = 256 * 1024 * 1024,
        parallel_slots: int = 6,
        kv_dtype: str = "q8_0",
        managed_layers: Optional[Sequence[int]] = None,
        create_new: bool = True,
    ) -> None:
        self.arch = arch if arch is not None else GlimmerArchSpec.from_config()
        self.archive_dir = Path(archive_dir)
        self.block_tokens = block_tokens
        self.tier0_max_blocks_per_layer = tier0_max_blocks_per_layer
        self.parallel_slots = parallel_slots
        self.kv_dtype = kv_dtype

        # Strictly validate that ONLY NoPE global layers enter HorizonKV tiering!
        target_layers = tuple(managed_layers) if managed_layers is not None else self.arch.global_nope_layers
        invalid = [l for l in target_layers if l not in self.arch.global_nope_layers]
        if invalid:
            raise ValueError(
                f"Refusing to place RoPE SWA layers {invalid} into NoPE HorizonKV tiering! "
                f"Valid Global NoPE layers: {list(self.arch.global_nope_layers)}"
            )
        self.managed_layers: Tuple[int, ...] = target_layers

        # Tier 0: Hot VRAM exact blocks per NoPE layer (LRU)
        self.tier0_vram: Dict[int, OrderedDict[int, QuantizedKVBlock]] = {
            l: OrderedDict() for l in self.managed_layers
        }
        # Tier 1: Pinned RAM Radix Prefix Tree
        self.tier1_ram = PinnedRAMRadixPrefixCache(max_bytes=tier1_max_bytes)
        # Tier 2: Win32 Direct-I/O L4 DC-Box NVMe stores (lazily or eagerly opened)
        self.tier2_nvme: Dict[int, Win32HorizonL4LayerStore] = {
            l: Win32HorizonL4LayerStore(
                l,
                archive_dir=self.archive_dir,
                block_tokens=block_tokens,
                num_kv_heads=self.arch.num_key_value_heads,
                head_dim=self.arch.head_dim,
                create_new=create_new,
            )
            for l in self.managed_layers
        }
        self._next_block_id: Dict[int, int] = {l: 0 for l in self.managed_layers}

    def ingest_global_block(
        self,
        layer_idx: int,
        keys_fp32: np.ndarray,
        values_fp32: np.ndarray,
        *,
        prefix_hash: Optional[str] = None,
        slot_id: int = 0,
    ) -> Tuple[int, str]:
        """
        Ingest a new KV block for a Global NoPE layer.
        Checks Tier 1 Radix Prefix cache first (cross-slot reuse); on miss, quantizes
        with exact DC-Box, inserts into Tier 0 VRAM, and cascades cold blocks Tier 0 -> Tier 1 -> Tier 2 Direct-I/O!
        Returns (block_id, source_tier).
        """
        if layer_idx not in self.tier0_vram:
            raise ValueError(f"Layer {layer_idx} is not in managed Global NoPE layers {self.managed_layers}")

        # Tier 1 cross-slot prefix reuse check (zero RoPE distortion on NoPE layers!)
        if prefix_hash is not None:
            reused = self.tier1_ram.lookup(layer_idx, prefix_hash, slot_id=slot_id)
            if reused is not None:
                self._promote_to_tier0(layer_idx, reused)
                return reused.block_id, "tier1_radix_hit"

        bid = self._next_block_id[layer_idx]
        self._next_block_id[layer_idx] += 1
        phash = prefix_hash or f"L{layer_idx}_B{bid}"
        blk = quantize_kv_block_with_dcbox(
            layer_idx=layer_idx,
            block_id=bid,
            keys_fp32=keys_fp32,
            values_fp32=values_fp32,
            content_hash=phash,
        )
        self._promote_to_tier0(layer_idx, blk, slot_id=slot_id)
        return bid, "tier0_new"

    def _promote_to_tier0(
        self,
        layer_idx: int,
        block: QuantizedKVBlock,
        *,
        slot_id: int = 0,
    ) -> None:
        t0 = self.tier0_vram[layer_idx]
        t0[block.block_id] = block
        t0.move_to_end(block.block_id)

        while len(t0) > self.tier0_max_blocks_per_layer:
            _, cold_blk = t0.popitem(last=False)
            evicted_from_t1 = self.tier1_ram.insert(
                layer_idx,
                cold_blk.dcbox.content_hash or f"L{layer_idx}_B{cold_blk.block_id}",
                cold_blk,
                slot_id=slot_id,
            )
            # Also spill any blocks evicted from Tier 1 to Tier 2 Direct-I/O NVMe
            for spill_blk in evicted_from_t1:
                self.tier2_nvme[spill_blk.layer_idx].write_block(spill_blk)

    def spill_tier1_to_nvme(self, layer_idx: Optional[int] = None) -> int:
        """Explicitly flush cold Tier 1 blocks for a layer (or all layers) to Tier 2 Direct-I/O NVMe."""
        flushed = 0
        keys_to_spill = [
            k for k in list(self.tier1_ram._entries.keys())
            if layer_idx is None or k[0] == layer_idx
        ]
        for k in keys_to_spill:
            entry = self.tier1_ram._entries.pop(k)
            self.tier1_ram._bytes_used -= entry.block.payload_bytes
            self.tier2_nvme[entry.layer_idx].write_block(entry.block)
            flushed += 1
        return flushed

    def retrieve_topk_hybrid(
        self,
        layer_idx: int,
        query: np.ndarray,
        *,
        kv_head: int = 0,
        top_k: int = 4,
    ) -> Tuple[List[Tuple[float, int, str]], Dict[str, int]]:
        """
        Retrieve exact top-k blocks across Tier 0 (VRAM) + Tier 1 (RAM) + Tier 2 (Direct-I/O NVMe)
        for a Global NoPE layer, using exact DC-Box pruning on Tier 2!
        Returns list of (exact_max_dot, block_id, tier_name) sorted descending.
        """
        q64 = np.asarray(query, dtype=np.float64)
        candidates: List[Tuple[float, int, str]] = []
        seen: set[int] = set()

        # Tier 0 exact VRAM
        for bid, blk in self.tier0_vram[layer_idx].items():
            k_deq = blk.dequantize_k()[:, kv_head, :].astype(np.float64)
            candidates.append((float(np.max(k_deq @ q64)), bid, "tier0_vram"))
            seen.add(bid)

        # Tier 1 RAM
        for (l_idx, _), entry in self.tier1_ram._entries.items():
            if l_idx == layer_idx and entry.block_id not in seen:
                k_deq = entry.block.dequantize_k()[:, kv_head, :].astype(np.float64)
                candidates.append((float(np.max(k_deq @ q64)), entry.block_id, "tier1_ram"))
                seen.add(entry.block_id)

        # Tier 2 Direct-I/O L4 exact branch-and-bound retrieval
        t2_results, t2_stats = self.tier2_nvme[layer_idx].retrieve_exact_topk(
            q64, kv_head=kv_head, top_k=top_k
        )
        for score, blk in t2_results:
            if blk.block_id not in seen:
                candidates.append((score, blk.block_id, "tier2_nvme_direct_io"))
                seen.add(blk.block_id)

        candidates.sort(key=lambda x: -x[0])
        return candidates[:top_k], t2_stats

    def memory_accounting(self, *, ubatch_size: int = 256) -> Dict[str, object]:
        """Exact byte-level memory accounting across Glimmer's 39 SWA + 13 Global NoPE layers."""
        # Fixed 39 SWA layers in VRAM (sliding_window=2048 + ubatch per slot)
        kv_elem_per_layer = self.arch.kv_elements_per_token_per_layer_single
        bytes_per_elem = 2.0 if self.kv_dtype in ("f16", "bf16") else (1.0625 if self.kv_dtype == "q8_0" else 0.5625)
        swa_bytes_per_tok = int(round(self.arch.num_swa_layers * 2 * kv_elem_per_layer * bytes_per_elem))
        swa_vram_bytes = self.parallel_slots * (self.arch.sliding_window + ubatch_size) * swa_bytes_per_tok

        tier0_global_bytes = sum(
            blk.payload_bytes for d in self.tier0_vram.values() for blk in d.values()
        )
        tier1_ram_bytes = self.tier1_ram.bytes_used
        tier2_nvme_bytes = sum(s.disk_bytes_allocated for s in self.tier2_nvme.values())
        tier2_ram_index_bytes = sum(s.ram_index_bytes for s in self.tier2_nvme.values())
        direct_bytes_written = sum(s.io.bytes_written_direct for s in self.tier2_nvme.values())
        direct_bytes_read = sum(s.io.bytes_read_direct for s in self.tier2_nvme.values())

        return {
            "glimmer_total_layers": self.arch.num_hidden_layers,
            "swa_layers_count": self.arch.num_swa_layers,
            "global_nope_layers_count": self.arch.num_global_nope_layers,
            "managed_nope_layers": list(self.managed_layers),
            "rope_distortion_on_global": 0.0,
            "swa_vram_bytes": swa_vram_bytes,
            "tier0_vram_global_bytes": tier0_global_bytes,
            "tier0_total_vram_bytes": swa_vram_bytes + tier0_global_bytes,
            "tier1_ram_radix_bytes": tier1_ram_bytes,
            "tier1_radix_hits": self.tier1_ram.hits,
            "tier1_radix_misses": self.tier1_ram.misses,
            "tier2_dcbox_index_ram_bytes": tier2_ram_index_bytes,
            "tier2_nvme_allocated_bytes": tier2_nvme_bytes,
            "tier2_direct_io_bytes_written": direct_bytes_written,
            "tier2_direct_io_bytes_read": direct_bytes_read,
            "os_page_cache_bypassed": True,
            "sector_alignment_bytes": SECTOR_ALIGNMENT,
        }

    def close(self) -> None:
        for store in self.tier2_nvme.values():
            store.close()

    def __enter__(self) -> "HybridKVHorizonManager":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
