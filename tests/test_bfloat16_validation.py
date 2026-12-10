"""Tests for replaying and comparing bfloat16 tensors, which numpy cannot type."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from onnx import numpy_helper

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "tools" / "python"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from emx_ort_test_materializer.validation import (
    BFLOAT16_DTYPE,
    as_comparable_array,
    compare_arrays,
    is_float_like,
    requires_ort_value_feed,
)


def test_bfloat16_counts_as_floating_point_despite_numpy_classification() -> None:
    """numpy reports bfloat16 as a void dtype, so the float check cannot rely on it."""
    assert not np.issubdtype(BFLOAT16_DTYPE, np.inexact)
    assert is_float_like(BFLOAT16_DTYPE)
    assert is_float_like(np.dtype(np.float32))
    assert not is_float_like(np.dtype(np.int32))


def test_bfloat16_arrays_are_widened_for_comparison() -> None:
    """Comparison widens bfloat16 to float32 and leaves other dtypes untouched."""
    bfloat16_array = np.array([1.5, -2.25], dtype=BFLOAT16_DTYPE)
    assert as_comparable_array(bfloat16_array).dtype == np.dtype(np.float32)

    float32_array = np.array([1.5, -2.25], dtype=np.float32)
    assert as_comparable_array(float32_array) is float32_array


def test_bfloat16_outputs_compare_within_captured_tolerance() -> None:
    """Replayed bfloat16 outputs honour the tolerance ORT captured for the case."""
    expected = np.array([1.0, 2.0], dtype=BFLOAT16_DTYPE)
    actual = np.array([1.008, 2.0], dtype=BFLOAT16_DTYPE)

    matches, detail = compare_arrays(actual, expected, atol=0.016, rtol=0.0)
    assert matches, detail

    matches, _ = compare_arrays(actual, expected, atol=1e-6, rtol=0.0)
    assert not matches


def test_bfloat16_inputs_are_fed_as_ort_values() -> None:
    """ORT cannot build a bfloat16 tensor from numpy, so replay must feed OrtValues."""
    tensor = numpy_helper.from_array(np.array([1.0, 2.0], dtype=BFLOAT16_DTYPE), "x")
    assert requires_ort_value_feed(tensor)

    float32_tensor = numpy_helper.from_array(np.array([1.0, 2.0], dtype=np.float32), "x")
    assert not requires_ort_value_feed(float32_tensor)
