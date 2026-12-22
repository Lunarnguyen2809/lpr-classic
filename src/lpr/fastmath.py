# OWNER: SHARED
"""Nhân ma trận với số luồng BLAS giới hạn (cuối kỳ, tối ưu tốc độ)."""
from __future__ import annotations

import functools
import threading

import numpy as np
from threadpoolctl import ThreadpoolController

BLAS_THREADS = 4   # để mặc định (mọi nhân) thì chậm hơn nhiều lần với ma trận cỡ dùng ở đây, xem notes.md

_LOCK = threading.Lock()   # giới hạn luồng là trạng thái chung của tiến trình: hai nơi cùng đổi sẽ trả lại sai


@functools.lru_cache(maxsize=1)
def _controller() -> ThreadpoolController:
    return ThreadpoolController()      # dò thư viện BLAS một lần, vài ms


def matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a @ b, dùng tối đa BLAS_THREADS luồng."""
    with _LOCK, _controller().limit(limits=BLAS_THREADS, user_api="blas"):
        return a @ b
