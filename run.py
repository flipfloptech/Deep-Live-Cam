#!/usr/bin/env python3

import os
import sys

# Add the project root to PATH so bundled ffmpeg/ffprobe are found
project_root = os.path.dirname(os.path.abspath(__file__))
os.environ["PATH"] = project_root + os.pathsep + os.environ.get("PATH", "")

# On Windows, register NVIDIA CUDA DLL directories so onnxruntime-gpu can
# find cuDNN/cublas. Python 3.8+ ignores PATH for extension-module native deps —
# os.add_dll_directory() is required. Also keep PATH for child processes/ffmpeg.
if sys.platform == "win32":
    _site_packages = os.path.join(sys.prefix, "Lib", "site-packages")
    _torch_lib = os.path.join(_site_packages, "torch", "lib")
    _candidate_dirs = [_torch_lib]
    # cu132 wheels bundle their own CUDA and cuDNN DLLs. Do not register
    # stale cu12 wheels alongside them, especially same-named cuDNN 9 DLLs.
    if os.path.isfile(os.path.join(_torch_lib, "cudart64_13.dll")):
        _toolkit = os.environ.get("CUDA_PATH_V13_2")
        if _toolkit and os.path.isdir(_toolkit):
            os.environ["CUDA_PATH"] = os.environ["CUDA_HOME"] = _toolkit
            _candidate_dirs.extend([os.path.join(_toolkit, "bin"), os.path.join(_toolkit, "bin", "x64")])
    else:
        _nvidia_dir = os.path.join(_site_packages, "nvidia")
        if os.path.isdir(_nvidia_dir):
            for _pkg in os.listdir(_nvidia_dir):
                _bin_dir = os.path.join(_nvidia_dir, _pkg, "bin")
                if os.path.isdir(_bin_dir):
                    _candidate_dirs.append(_bin_dir)
    _dll_handles = []
    for _d in reversed(_candidate_dirs):
        if os.path.isdir(_d):
            os.environ["PATH"] = _d + os.pathsep + os.environ["PATH"]
            try:
                _dll_handles.append(os.add_dll_directory(_d))
            except OSError:
                pass

    # On Windows, register OpenVINO DLL directories so onnxruntime's
    # OpenVINOExecutionProvider can find openvino.dll.  This must happen
    # before any ONNX InferenceSession is created.  Failure is non-fatal:
    # OpenVINO simply isn't installed, and onnxruntime will fall back to CPU.
    try:
        from onnxruntime.tools.add_openvino_win_libs import (  # type: ignore[import-untyped]  # noqa: E501
            add_openvino_libs_to_path,
        )
        add_openvino_libs_to_path()
    except ImportError:
        # onnxruntime build without the OpenVINO tooling module — no-op.
        pass
    except FileNotFoundError:
        # OpenVINO site-packages dir absent — no-op.
        pass
    except SystemExit as exc:
        # add_openvino_libs_to_path() calls sys.exit() when OpenVINO libs
        # can't be located (e.g. OPENVINO_LIB_PATHS unset).  Log the message
        # it raised with so the failure is visible, but keep startup alive.
        print(
            f"[startup] OpenVINO DLL registration skipped: {exc}",
            flush=True,
        )

# On Linux, pre-load NVIDIA / AMD ROCm shared libraries shipped inside the
# active environment (pip wheels) or custom ROCm installations.
# LD_LIBRARY_PATH cannot be set after Python starts, so we use ctypes.CDLL
# with RTLD_GLOBAL instead. This makes symbols available to onnxruntime when
# it dlopens its CUDA, ROCm, or MIGraphX provider.
if sys.platform.startswith("linux"):
    import ctypes
    import glob
    import sysconfig

    def _prepend_ld_library_path(lib_dir: str) -> None:
        ldp = os.environ.get("LD_LIBRARY_PATH", "")
        if lib_dir not in ldp.split(os.pathsep):
            os.environ["LD_LIBRARY_PATH"] = (
                lib_dir + (os.pathsep + ldp if ldp else "")
            )

    _purelib = sysconfig.get_path("purelib") or ""
    _platlib = sysconfig.get_path("platlib") or ""
    _site_dirs = list(dict.fromkeys(d for d in (_platlib, _purelib) if d and os.path.isdir(d)))

    for _site in _site_dirs:
        _nvidia_dir = os.path.join(_site, "nvidia")
        if os.path.isdir(_nvidia_dir):
            for _pkg in os.listdir(_nvidia_dir):
                _lib_dir = os.path.join(_nvidia_dir, _pkg, "lib")
                if not os.path.isdir(_lib_dir):
                    continue
                _prepend_ld_library_path(_lib_dir)
                for _so in sorted(glob.glob(os.path.join(_lib_dir, "lib*.so*"))):
                    try:
                        ctypes.CDLL(_so, mode=ctypes.RTLD_GLOBAL)
                    except OSError:
                        pass

    # Only probe/preload ROCm libraries when a ROCm/MIGraphX ORT provider is
    # installed or a custom ROCM_PATH / pip-bundled ROCm SDK is present.
    _has_rocm_ep_so = any(
        os.path.isfile(os.path.join(_site, "onnxruntime", "capi", "libonnxruntime_providers_rocm.so"))
        for _site in _site_dirs
    )
    _has_migraphx_ep_so = any(
        os.path.isfile(os.path.join(_site, "onnxruntime", "capi", "libonnxruntime_providers_migraphx.so"))
        for _site in _site_dirs
    )
    _has_rocm_ort_so = _has_rocm_ep_so or _has_migraphx_ep_so

    if _has_rocm_ort_so:
        # Must be set BEFORE libMIOpen / libhsa-runtime are loaded.
        # MIOpen's default NORMAL find mode runs live kernel benchmarking
        # (EvaluateInvokers), which fails with "Invalid elapsed time detected"
        # on RDNA 3.5 / newer ROCm stacks and stalls startup. FAST mode uses
        # FindDB/heuristic lookup and can still be overridden by the user.
        os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

        # Prebuilt onnxruntime-rocm (<=1.22) wheels do not include gfx115x
        # (RDNA 3.5: Strix Point / Strix Halo) code objects and fail with
        # hipErrorInvalidDeviceFunction unless overridden to gfx1100.
        if _has_rocm_ep_so and not _has_migraphx_ep_so and "HSA_OVERRIDE_GFX_VERSION" not in os.environ:
            for _kfd_prop in sorted(glob.glob("/sys/class/kfd/kfd/topology/nodes/*/properties")):
                try:
                    with open(_kfd_prop, "r", encoding="utf-8") as _fh:
                        for _line in _fh:
                            if _line.startswith("gfx_target_version "):
                                _gfx = int(_line.split()[1])
                                if 110500 <= _gfx < 110600:
                                    _gfx_major = _gfx // 10000
                                    _gfx_minor = (_gfx // 100) % 100
                                    _gfx_step = _gfx % 100
                                    os.environ["HSA_OVERRIDE_GFX_VERSION"] = "11.0.0"
                                    print(
                                        f"[startup] AMD RDNA 3.5 GPU (gfx{_gfx_major}{_gfx_minor}{_gfx_step}) "
                                        "detected with ROCMExecutionProvider; setting HSA_OVERRIDE_GFX_VERSION=11.0.0",
                                        flush=True,
                                    )
                                    break
                except (OSError, ValueError):
                    pass
                if "HSA_OVERRIDE_GFX_VERSION" in os.environ:
                    break

    _rocm_lib_dirs = []
    for _env_key in ("ROCM_PATH", "ROCM_HOME"):
        _rocm_root = os.environ.get(_env_key)
        if _rocm_root:
            _candidate = os.path.join(_rocm_root, "lib")
            if os.path.isdir(_candidate) and _candidate not in _rocm_lib_dirs:
                _rocm_lib_dirs.append(_candidate)
    if _has_rocm_ort_so and os.path.isdir("/opt/rocm/lib") and "/opt/rocm/lib" not in _rocm_lib_dirs:
        _rocm_lib_dirs.append("/opt/rocm/lib")
    for _site in _site_dirs:
        for _pattern in ("_rocm_sdk_*", "rocm_sdk_*"):
            for _sdk_dir in sorted(glob.glob(os.path.join(_site, _pattern))):
                _candidate = os.path.join(_sdk_dir, "lib")
                if os.path.isdir(_candidate) and _candidate not in _rocm_lib_dirs:
                    _rocm_lib_dirs.append(_candidate)

    _ROCM_CORE_LIBS = (
        "libamdhip64.so*",
        "libhipblas.so*",
        "libMIOpen.so*",
        "libhipfft.so*",
        "librocm_smi64.so*",
        "libroctracer64.so*",
        "libmigraphx_c.so*",
    )
    for _lib_dir in _rocm_lib_dirs:
        _prepend_ld_library_path(_lib_dir)
        # Preload only the core runtime libraries needed by ORT's ROCm/MIGraphX
        # providers so we avoid loading hundreds of unrelated ROCm/LLVM libs.
        for _lib_glob in _ROCM_CORE_LIBS:
            for _so in sorted(glob.glob(os.path.join(_lib_dir, _lib_glob))):
                if not os.path.isfile(_so):
                    continue
                try:
                    ctypes.CDLL(_so, mode=ctypes.RTLD_GLOBAL)
                    break
                except OSError:
                    pass

from modules import platform_info
platform_info.print_banner()

from modules import core

if __name__ == '__main__':
    core.run()
