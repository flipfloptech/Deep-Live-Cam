"""Centralized platform + accelerator detection.

Imported once at startup to expose typed flags the rest of the codebase
can branch on without re-querying `platform`, `torch.cuda`, or
`onnxruntime.get_available_providers()` repeatedly.

The banner printed by :func:`print_banner` is the single user-facing
report of which code path the app will take.
"""
from __future__ import annotations

import importlib.metadata as _importlib_metadata
import os
import platform as _platform
import sys
from typing import List, Optional, Tuple

IS_WINDOWS: bool = _platform.system() == "Windows"
IS_MACOS: bool = _platform.system() == "Darwin"
IS_LINUX: bool = _platform.system() == "Linux"
IS_APPLE_SILICON: bool = IS_MACOS and _platform.machine() == "arm64"


def _detect_torch_cuda() -> bool:
    try:
        import torch  # noqa: WPS433 — local import, avoid hard dep at module load
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _detect_torch_rocm() -> bool:
    try:
        import torch  # noqa: WPS433 — local import, avoid hard dep at module load
        return bool(getattr(torch.version, "hip", None)) and bool(torch.cuda.is_available())
    except Exception:
        return False


def _detect_onnx_providers() -> List[str]:
    try:
        import onnxruntime
        return list(onnxruntime.get_available_providers())
    except Exception:
        return []


HAS_TORCH_CUDA: bool = _detect_torch_cuda()
HAS_TORCH_ROCM: bool = _detect_torch_rocm()
ONNX_PROVIDERS: List[str] = _detect_onnx_providers()
HAS_CUDA_PROVIDER: bool = "CUDAExecutionProvider" in ONNX_PROVIDERS
HAS_ROCM_PROVIDER: bool = "ROCMExecutionProvider" in ONNX_PROVIDERS
HAS_MIGRAPHX_PROVIDER: bool = "MIGraphXExecutionProvider" in ONNX_PROVIDERS
HAS_AMD_ROCM_PROVIDER: bool = HAS_ROCM_PROVIDER or HAS_MIGRAPHX_PROVIDER
HAS_COREML_PROVIDER: bool = "CoreMLExecutionProvider" in ONNX_PROVIDERS
HAS_DML_PROVIDER: bool = "DmlExecutionProvider" in ONNX_PROVIDERS
HAS_OPENVINO_PROVIDER: bool = "OpenVINOExecutionProvider" in ONNX_PROVIDERS

# OpenVINO execution-provider config shared by every ONNX session builder.
# AUTO:GPU,NPU,CPU lets OpenVINO pick the best available device in priority
# order (Intel GPU → NPU → CPU).
OPENVINO_PROVIDER_CONFIG = (
    "OpenVINOExecutionProvider",
    {"device_type": "AUTO:GPU,NPU,CPU"},
)


def installed_onnxruntime_packages() -> List[str]:
    """Return installed onnxruntime distribution names (e.g. onnxruntime-rocm)."""
    found: List[str] = []
    for dist_name in (
        "onnxruntime",
        "onnxruntime-gpu",
        "onnxruntime-rocm",
        "onnxruntime-directml",
        "onnxruntime-openvino",
        "onnxruntime-coreml",
        "onnxruntime-silicon",
    ):
        try:
            ver = _importlib_metadata.version(dist_name)
            found.append(f"{dist_name}=={ver}")
        except _importlib_metadata.PackageNotFoundError:
            pass
    return found


def detect_provider_conflict() -> Optional[str]:
    """Detect conflicting ONNX Runtime wheels installed in the same environment.

    Installing ``onnxruntime-rocm`` on top of ``onnxruntime-gpu`` (installed by
    ``requirements.txt``) leaves behind ``onnxruntime-gpu``'s ABI-tagged C++
    extension (``onnxruntime_pybind11_state.cpython-*.so``), which Python loads
    ahead of ``onnxruntime-rocm``'s untagged ``onnxruntime_pybind11_state.so``.
    The result is that ``ROCMExecutionProvider`` is silently hidden.
    """
    pkgs = installed_onnxruntime_packages()
    names = {p.split("==", 1)[0] for p in pkgs}
    if "onnxruntime-rocm" in names and ("onnxruntime-gpu" in names or "onnxruntime" in names):
        other = sorted(names - {"onnxruntime-rocm"})
        return (
            f"Conflicting ONNX Runtime packages detected ({', '.join(pkgs)}). "
            f"{', '.join(other)} can shadow onnxruntime-rocm so ROCMExecutionProvider "
            "is not exposed. Fix by running: "
            "pip uninstall -y onnxruntime onnxruntime-gpu onnxruntime-rocm && "
            "pip install -r requirements-rocm.txt"
        )
    if not HAS_AMD_ROCM_PROVIDER:
        try:
            import onnxruntime
            capi_dir = os.path.join(os.path.dirname(onnxruntime.__file__), "capi")
            rocm_so = os.path.join(capi_dir, "libonnxruntime_providers_rocm.so")
            if os.path.isfile(rocm_so):
                return (
                    "libonnxruntime_providers_rocm.so is present in site-packages, "
                    "but another ONNX Runtime build is shadowing it. Fix by running: "
                    "pip uninstall -y onnxruntime onnxruntime-gpu onnxruntime-rocm && "
                    "pip install -r requirements-rocm.txt"
                )
        except Exception:
            pass
    return None


def camera_backends() -> List[Tuple[int, int]]:
    """Return an ordered list of ``(device_index, cv2_backend)`` attempts.

    Windows prefers MSMF (60fps capable) with DirectShow as fallback.
    macOS/Linux use the default backend (AVFoundation / V4L2).
    """
    import cv2
    if IS_WINDOWS:
        return [
            (0, cv2.CAP_MSMF),
            (0, cv2.CAP_DSHOW),
            (0, cv2.CAP_ANY),
        ]
    return [(0, cv2.CAP_ANY)]


def accelerator_label() -> str:
    if HAS_CUDA_PROVIDER:
        return "CUDA (NVIDIA)"
    if HAS_ROCM_PROVIDER:
        return "ROCm (AMD)"
    if HAS_MIGRAPHX_PROVIDER:
        return "MIGraphX (AMD ROCm)"
    if IS_APPLE_SILICON and HAS_COREML_PROVIDER:
        return "CoreML (Apple Neural Engine)"
    if HAS_COREML_PROVIDER:
        return "CoreML"
    if HAS_OPENVINO_PROVIDER:
        return "OpenVINO (Intel)"
    if HAS_DML_PROVIDER:
        return "DirectML"
    return "CPU"


def print_banner() -> None:
    """Print a one-line summary of the platform + accelerator selection."""
    os_label = f"{_platform.system()} {_platform.machine()}"
    print(
        f"[platform] {os_label} | python {sys.version.split()[0]} | "
        f"accelerator: {accelerator_label()} | providers: {ONNX_PROVIDERS}",
        flush=True,
    )
    conflict = detect_provider_conflict()
    if conflict:
        print(f"[platform] WARNING: {conflict}", flush=True)
