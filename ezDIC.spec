# -*- mode: python ; coding: utf-8 -*-

"""PyInstaller onedir specification for the GUI and headless CLI.

The two entrypoints intentionally share one portable directory.  The GUI is a
windowed executable; ``ezDIC-cli.exe`` is a console executable that exposes the
same headless CLI contract as ``python ezdic_cli.py`` in a source checkout.
"""

import argparse
from importlib.metadata import PackageNotFoundError
from pathlib import Path
import sys

from PyInstaller.utils.hooks import (
    collect_data_files, collect_delvewheel_libs_directory, collect_dynamic_libs, copy_metadata,
)


# PyInstaller executes a spec in a generated namespace without ``__file__``;
# ``SPECPATH`` is the documented absolute directory of this spec.
PROJECT_ROOT = Path(SPECPATH).resolve()


def source_file(relative_path: str) -> str:
    return str(PROJECT_ROOT / relative_path)


parser = argparse.ArgumentParser()
parser.add_argument("--industrial", action="store_true", help="bundle the Basler and GenTL user-space SDKs on Windows")
industrial = parser.parse_args().industrial
industrial_datas = []
industrial_binaries = []
industrial_hooks = []
if industrial:
    if sys.platform != "win32":
        parser.error("The industrial portable build targets Windows.")
    try:
        for package in ("pypylon", "genicam", "harvesters"):
            industrial_datas.extend(copy_metadata(package))
    except PackageNotFoundError as exc:
        parser.error(f"{exc.name} is missing. Install requirements-build-industrial.txt before building.")
    industrial_datas.extend(collect_data_files("genicam", includes=["licenses/*"]))
    industrial_binaries = collect_dynamic_libs("genicam")
    industrial_hooks = [source_file("scripts/pyinstaller")]


# Root-level documents are copied again by build_release.ps1 so the portable
# package remains self-describing even when a user starts it from a shell.
root_datas = [
    (source_file("README.md"), "."),
    (source_file("README_使用说明.txt"), "."),
    (source_file("RELEASE_NOTES_v0.2.0-dev.md"), "."),
    (source_file("VERSION.txt"), "."),
    (source_file("NOTICE_Attribution_and_Usage.txt"), "."),
    (source_file("LICENSE.txt"), "."),
    (source_file("CITATION.cff"), "."),
    (source_file("CONTRIBUTING.md"), "."),
    (source_file("SUPPORT.md"), "."),
    (source_file("schemas/run_config_v1.json"), "schemas"),
    (source_file("schemas/campaign_config_v1.json"), "schemas"),
    (source_file("schemas/capture_config_v1.json"), "schemas"),
    (source_file("docs/CAPTURE.md"), "docs"),
    (source_file("docs/CAPTURE_RESEARCH.md"), "docs"),
    (source_file("docs/CAPTURE_VALIDATION.md"), "docs"),
    (source_file("docs/validation/capture_backends_20261125.json"), "docs/validation"),
    (source_file("docs/validation/capture_desktop_20261125.json"), "docs/validation"),
    (source_file("docs/validation/capture_performance_20261125.json"), "docs/validation"),
    (source_file("assets/ui/capture-preview.png"), "assets/ui"),
    (source_file("assets/ui/capture-compact.png"), "assets/ui"),
    (source_file("assets/ui/capture-live-analysis.png"), "assets/ui"),
    (source_file("assets/ui/capture-review.png"), "assets/ui"),
    (source_file("examples/capture/install-smoke.json"), "examples/capture"),
    (source_file("examples/capture/speckle.json"), "examples/capture"),
    (source_file("examples/capture/live-rois.json"), "examples/capture"),
    (source_file("examples/capture/daq-event.json"), "examples/capture"),
    (source_file("docs/API.md"), "docs"),
    (source_file("docs/CAMPAIGN_WORKFLOW.md"), "docs"),
    (source_file("docs/CAMPAIGN_AI_README.md"), "docs"),
    (source_file("docs/2D_DIC_VALIDATION.md"), "docs"),
    (source_file("docs/NECKING_RELIABILITY_20261103.md"), "docs"),
    (source_file("docs/VIC2D_COMPARISON.md"), "docs"),
    (source_file("docs/AGENT_IMPLEMENTATION.md"), "docs"),
    (source_file("docs/AGENT_FIELD_ANALYSIS.md"), "docs"),
    (source_file("docs/AGENT_WORKFLOW.md"), "docs"),
    (source_file("docs/AGENT_INTERFACE.md"), "docs"),
    (source_file("docs/AGENT_UPGRADE_VALIDATION.md"), "docs"),
    (source_file("docs/AUTONOMOUS_ANALYSIS.md"), "docs"),
    (source_file("docs/REVIEW_PRO_20261026.md"), "docs"),
    (source_file("docs/REVIEW_20261030.md"), "docs"),
    (source_file("docs/UI_WORKBENCH.md"), "docs"),
    (source_file("docs/validation/dic_research_20261007.json"), "docs/validation"),
    (source_file("assets/validation/plate-hole-Eyy.png"), "assets/validation"),
    (source_file("assets/validation/necking_study_20261103.png"), "assets/validation"),
    (source_file("assets/ui/two-window-control.png"), "assets/ui"),
    (source_file("assets/ui/two-window-results.png"), "assets/ui"),
]
# Keep auditable source copies in the onedir bundle.  PyInstaller executes the
# modules from its archive, so these copies let the frozen smoke record stable
# source hashes even though ``module.__file__`` can point at a non-existent
# archive member rather than a filesystem file.
source_datas = [
    (source_file("dic_virtual_extensometer_gui_v7_multi_roi_range.py"), "sources"),
    (source_file("ezdic_core.py"), "sources"),
    (source_file("ezdic_cli.py"), "sources"),
    (source_file("ezdic_benchmark.py"), "sources"),
]
source_datas += [
    (str(path), "sources/" + str(path.parent.relative_to(PROJECT_ROOT)).replace("\\", "/"))
    for path in sorted((PROJECT_ROOT / "ezdic_gui").rglob("*.py"))
]
source_datas += [
    (str(path), "sources/" + str(path.parent.relative_to(PROJECT_ROOT)).replace("\\", "/"))
    for path in sorted((PROJECT_ROOT / "straintrace_campaign").rglob("*.py"))
]
source_datas += [
    (str(path), "sources/" + str(path.parent.relative_to(PROJECT_ROOT)).replace("\\", "/"))
    for path in sorted((PROJECT_ROOT / "straintrace_agent").rglob("*.py"))
]
source_datas += [
    (str(path), "sources/straintrace_thermal")
    for path in sorted((PROJECT_ROOT / "straintrace_thermal").glob("*.py"))
]
benchmark_datas = [
    # The JSON is runtime data; source copies are retained for audit hashes
    # when the package modules execute from the PyInstaller archive.
    (source_file("benchmarks/cases_v1.json"), "benchmarks"),
    (source_file("benchmarks/_common.py"), "sources/benchmarks"),
    (source_file("benchmarks/run_benchmark.py"), "sources/benchmarks"),
    (source_file("benchmarks/synthetic_cases.py"), "sources/benchmarks"),
]
capture_datas = [
    (str(path), "sources/" + path.parent.relative_to(PROJECT_ROOT).as_posix())
    for path in sorted((PROJECT_ROOT / "straintrace_capture").rglob("*.py"))
]
common_datas = (
    root_datas + source_datas + benchmark_datas + capture_datas
    + collect_data_files("matplotlib") + copy_metadata("scipy") + copy_metadata("cv2-enumerate-cameras")
    + industrial_datas
)
# These Windows wheels load DLLs relative to their own package. The same DLL
# basename can occur in all three, so dependency scanning alone loses locations.
common_binaries = list(industrial_binaries)
common_datas += collect_data_files("pyopencl")
for package in ("numpy", "pandas", "cv2_enumerate_cameras", "pyopencl"):
    common_datas, common_binaries = collect_delvewheel_libs_directory(
        package, datas=common_datas, binaries=common_binaries,
    )
common_hiddenimports = [
    "ezdic_core",
    "ezdic_cli",
    "ezdic_benchmark",
    "straintrace_thermal.cli",
    "openpyxl",
    "pyopencl",
    "pypdf",
    "ezdic_gui",
    "ezdic_gui.tooltips",
    "ezdic_gui.theme",
    "ezdic_gui.canvas",
    "ezdic_gui.viewers",
    "benchmarks",
    "benchmarks._common",
    "benchmarks.run_benchmark",
    "benchmarks.synthetic_cases",
    "straintrace_campaign",
    "straintrace_campaign.__main__",
    "straintrace_campaign._time_io",
    "straintrace_campaign.models",
    "straintrace_campaign.storage",
    "straintrace_campaign.workflow",
    "straintrace_campaign.cli",
    "straintrace_campaign.roi",
    "straintrace_campaign.numerics",
    "straintrace_campaign.alignment",
    "straintrace_campaign.delivery",
    "straintrace_campaign.gui",
    "straintrace_campaign.adapters",
    "straintrace_campaign.adapters.generic",
    "straintrace_campaign.adapters.desy",
    "straintrace_agent",
    "straintrace_agent.__main__",
    "straintrace_agent._io",
    "straintrace_agent._locks",
    "straintrace_agent._config",
    "straintrace_agent._inventory",
    "straintrace_agent._outputs",
    "straintrace_agent._verify",
    "straintrace_agent.api",
    "straintrace_agent.cli",
    "straintrace_agent.fields",
    "straintrace_agent.mechanics",
    "straintrace_agent.discovery",
    "straintrace_agent.regions",
    "straintrace_agent.reporting",
    "straintrace_agent.gui",
    "straintrace_capture.cameras.simulated",
    "straintrace_capture.cameras.uvc",
    "straintrace_capture.cameras.pylon",
    "straintrace_capture.cameras.gentl",
    "cv2_enumerate_cameras",
]
# The source workflow uses Tk and Matplotlib's Agg/Tk backends.  A developer
# machine may have multiple optional Qt bindings installed; excluding them
# avoids PyInstaller's hard error about collecting incompatible Qt bindings and
# keeps the portable bundle independent of unrelated environments.
common_excludes = [
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
    # Optional notebook/ML/parallel stacks can be installed globally but are
    # not imported by ezDIC; excluding them keeps the onedir build reproducible.
    "IPython",
    "jedi",
    "parso",
    "nbformat",
    "nbclient",
    "zmq",
    "torch",
    "numba",
    "llvmlite",
    "dask",
    "pyarrow",
    "fsspec",
    "win32com",
    "pythoncom",
    "pywintypes",
    "pytest",
    "yaml",
    "jsonschema",
]
common_excludes += (["pypylon.pylondataprocessing"] if industrial else ["pypylon", "harvesters", "genicam"])


gui_analysis = Analysis(
    [source_file("ezdic_frozen_entrypoint.py")],
    pathex=[str(PROJECT_ROOT)],
    binaries=common_binaries,
    datas=common_datas,
    hiddenimports=common_hiddenimports,
    hookspath=industrial_hooks,
    hooksconfig={},
    runtime_hooks=[],
    excludes=common_excludes,
    noarchive=False,
    optimize=0,
)
gui_pyz = PYZ(gui_analysis.pure)
gui_exe = EXE(
    gui_pyz,
    gui_analysis.scripts,
    [],
    exclude_binaries=True,
    name='ezDIC',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
capture_gui_exe = EXE(
    gui_pyz, gui_analysis.scripts, [], exclude_binaries=True,
    name="StrainTrace-Capture", console=False, upx=True,
)


cli_analysis = Analysis(
    [source_file("ezdic_cli_entrypoint.py")],
    pathex=[str(PROJECT_ROOT)],
    binaries=common_binaries,
    datas=common_datas,
    hiddenimports=common_hiddenimports,
    hookspath=industrial_hooks,
    hooksconfig={},
    runtime_hooks=[],
    excludes=common_excludes,
    noarchive=False,
    optimize=0,
)
cli_pyz = PYZ(cli_analysis.pure)
cli_exe = EXE(
    cli_pyz,
    cli_analysis.scripts,
    [],
    exclude_binaries=True,
    name='ezDIC-cli',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
capture_cli_exe = EXE(
    cli_pyz, cli_analysis.scripts, [], exclude_binaries=True,
    name="StrainTrace-Capture-cli", console=True, upx=True,
)


coll = COLLECT(
    gui_exe,
    cli_exe,
    capture_gui_exe,
    capture_cli_exe,
    gui_analysis.binaries,
    gui_analysis.datas,
    cli_analysis.binaries,
    cli_analysis.datas,
    strip=False,
    upx=not industrial,
    upx_exclude=[],
    name="ezDIC_Windows_x64_Industrial" if industrial else "ezDIC_Windows_x64",
)
