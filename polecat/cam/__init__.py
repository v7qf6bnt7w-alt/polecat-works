"""Stage 31 Computer-Aided Manufacturing (CAM) compiler & zero-tessellation LPBF slicer."""

from polecat.cam.toolpath_compiler import (
    CAM_KERNEL_AVAILABLE,
    CamExportPack,
    CamOverlayBundle,
    GCodeDialect,
    LatheProgram,
    LatheProgramProtocol,
    LpbfSliceResult,
    LpbfSliceStack,
    LpbfSliceStackProtocol,
    MotorCncPackResult,
    build_cam_overlay_bundle,
    compile_cnc_lathe_program,
    compile_motor_cnc_turn_pack,
    export_cam_slice_pack,
    slice_sdf_for_lpbf,
)

__all__ = [
    "CAM_KERNEL_AVAILABLE",
    "CamExportPack",
    "CamOverlayBundle",
    "GCodeDialect",
    "LatheProgram",
    "LatheProgramProtocol",
    "LpbfSliceResult",
    "LpbfSliceStack",
    "LpbfSliceStackProtocol",
    "MotorCncPackResult",
    "build_cam_overlay_bundle",
    "compile_cnc_lathe_program",
    "compile_motor_cnc_turn_pack",
    "export_cam_slice_pack",
    "slice_sdf_for_lpbf",
]
