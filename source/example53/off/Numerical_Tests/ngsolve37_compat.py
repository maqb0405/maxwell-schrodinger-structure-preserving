"""Compatibility bootstrap for Python 3.7 installations of NGSolve.

Recent Python versions provide ``os.add_dll_directory`` and need no changes.
For Python 3.7 on Windows, this module locates NGSolve relative to the active
interpreter. Set ``NGSOLVE_PYTHON_ROOT`` only when NGSolve is installed under a
different Python root.
"""

import importlib.util
import os
import sys
import ctypes
import site


def _find_site_packages(pyroot):
    candidates = []
    try:
        candidates.extend(site.getsitepackages())
    except AttributeError:
        pass
    candidates.extend(
        [
            os.path.join(pyroot, "Lib", "site-packages"),
            os.path.join(pyroot, "lib", "site-packages"),
        ]
    )
    for candidate in candidates:
        if os.path.isdir(os.path.join(candidate, "ngsolve")):
            return candidate
    raise RuntimeError(
        "NGSolve could not be located. Install the dependencies from "
        "requirements.txt or set NGSOLVE_PYTHON_ROOT to the Python root "
        "containing Lib/site-packages/ngsolve."
    )


def bootstrap_ngsolve37():
    if os.name != "nt" or hasattr(os, "add_dll_directory"):
        return

    pyroot = os.environ.get("NGSOLVE_PYTHON_ROOT", sys.prefix)
    site_packages = _find_site_packages(pyroot)
    netgen_dir = os.path.join(site_packages, "netgen")
    ngsolve_dir = os.path.join(site_packages, "ngsolve")
    libbin_dir = os.path.join(pyroot, "Library", "bin")

    os.add_dll_directory = lambda path: None
    dll_dirs = [path for path in (libbin_dir, netgen_dir, ngsolve_dir, pyroot) if os.path.isdir(path)]
    os.environ["PATH"] = os.pathsep.join(dll_dirs + [os.environ.get("PATH", "")])

    cfg_path = os.path.join(ngsolve_dir, "config.py")
    spec = importlib.util.spec_from_file_location("ngsolve.config", cfg_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.USE_MKL = False
    sys.modules["ngsolve.config"] = module

    ctypes.CDLL(os.path.join(netgen_dir, "libngsolve.dll"))
    ctypes.CDLL(os.path.join(ngsolve_dir, "ngslib.pyd"))
