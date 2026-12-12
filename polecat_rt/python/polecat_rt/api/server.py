"""FastAPI sidecar exposing Polecat Works solvers, WebSocket telemetry, and GLB artifacts.

Endpoints:
    * ``GET  /api/health`` - Liveness probe used by the Tauri v2 Rust sidecar manager.
    * ``GET  /api/catalog`` - Available propellants, materials, manufacturing profiles,
      and active ``calibration_version`` from :mod:`polecat_rt.database`.
    * ``POST /api/designs/run`` - Accepts :class:`~polecat_rt.config.DesignRequirements`
      + optimization/FEA/thermal/DFM flags, dispatches the Stages 1-11 pipeline to a
      background :class:`~concurrent.futures.ProcessPoolExecutor` so ``CalculiX`` and
      OpenCascade CAD never block the asyncio event loop, and returns ``run_id``.
    * ``WS   /ws/runs/{run_id}`` - Streams real-time JSON progress events
      (``stage``, ``progress_pct``, ``log_line``, ``intermediate_metrics``, ``status``).
    * ``GET  /api/memory/runs`` & ``GET /api/memory/champions`` - Queries
      ``polecat_memory.db`` for historical design lineage and Pareto champions.
    * ``GET  /api/artifacts/{run_id}/{filename}`` - Serves exported ``.glb``, ``.stl``,
      ``.vtk``, and ``.step`` files from ``outputs/``.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import multiprocessing
import os
import shutil
import sqlite3
import time
import uuid
import zipfile
from collections.abc import AsyncIterator, Callable, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import trimesh
import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from polecat_rt._paths import find_repo_root
from polecat_rt._version import __version__
from polecat_rt.cad_bridge.aerospike_generator import AerospikeCADResult, generate_aerospike_cad
from polecat_rt.cad_bridge.blueprint_generator import (
    BlueprintMetadata,
    BlueprintTheme,
    QualificationPackRequest,
    build_complete_manufacturing_qualification_pack,
    generate_engineering_blueprints,
)
from polecat_rt.cad_bridge.dfm_validator import (
    validate_aerospike_dfm,
    validate_dfm,
    validate_liquid_regen_dfm,
)
from polecat_rt.cad_bridge.drawing_pack import DrawingPackResult, generate_drawing_pack
from polecat_rt.cad_bridge.generator import generate_motor_cad
from polecat_rt.cad_bridge.kernel_router import (
    GeometryKernelMode,
    KernelAssemblyRequest,
    PicoGKPreset,
    build_picogk_voxel_assembly,
    inspect_and_load_vdb,
    is_picogk_available,
    route_geometry_kernel,
)
from polecat_rt.cad_bridge.liquid_generator import generate_liquid_regen_cad
from polecat_rt.cad_bridge.mesh_exporter import export_cad_and_fea_glb
from polecat_rt.cad_bridge.shape_kernel import build_monolithic_injector_crown
from polecat_rt.cad_bridge.turbopump_generator import TurbopumpCADResult, generate_turbopump_cad
from polecat_rt.config import (
    ClosureType,
    DesignRequirements,
    EngineCycle,
    FeedArchitecture,
    HybridMotorConfig,
    HybridPortGeometry,
    InjectorType,
    LiquidEngineConfig,
    ManufacturingProfile,
    MaterialId,
    NozzleArchitecture,
    PropellantId,
    PropellantPairId,
    PropulsionRegime,
)
from polecat_rt.daq.digital_twin import (
    DigitalTwinComparator,
    build_predicted_twin_envelope,
)
from polecat_rt.daq.stream_bridge import (
    BaseDAQTransport,
    DAQStreamBridge,
    ReplaySimulatorTransport,
    SerialTransport,
    UDPTransport,
)
from polecat_rt.database import (
    ensure_database,
    get_material_info,
    get_propellant_props,
    list_bipropellant_pairs,
    list_materials,
    list_propellants,
    resolve_db_path,
)
from polecat_rt.external_solvers.rocketpy_twin import (
    FlightMissionResult,
    VehicleAirframeConfig,
    simulate_flight_mission,
)
from polecat_rt.external_solvers.structural_check import verify_structure_fea
from polecat_rt.external_solvers.su2_nozzle import NozzleCFDResult, run_nozzle_cfd
from polecat_rt.external_solvers.thermal_coupling import (
    DEFAULT_POST_BURN_SOAK_S,
    run_coupled_thermo_structural_fea,
)
from polecat_rt.fluids.feed_network import FeedNetworkAnalysis, analyze_feed_network
from polecat_rt.fluids.turbopump import TurbopumpDesign, size_turbopump_gg_cycle
from polecat_rt.learning.optimizer import optimize_engine_architecture
from polecat_rt.learning.retroactive_engine import (
    classify_impulse_class,
    get_pareto_champions,
    groove_stress_multiplier,
    mine_engineering_rules,
    promote_pareto_archive,
    retroactive_audit,
    thermal_soak_knockdown,
)
from polecat_rt.learning.surrogate_model import retrain_if_ready
from polecat_rt.memory.design_store import (
    DesignRunRecord,
    DesignRunStatus,
    get_design_run,
    list_design_runs,
    query_nearest_designs,
    record_design_run,
    resolve_memory_db_path,
    update_run_cfd_metrics,
)
from polecat_rt.solvers.aerospike_moc import solve_aerospike_moc
from polecat_rt.solvers.ballistics_1d import (
    DEFAULT_CASING_WALL_TEMP_K,
    DEFAULT_THERMAL_LINER_THICKNESS_M,
    solve_ballistics_1d,
)
from polecat_rt.solvers.base_propulsion import solve_propulsion
from polecat_rt.solvers.cht_optimizer import (
    CHTOptimizationConstraints,
    optimize_regen_channels_cht,
)
from polecat_rt.solvers.cycle_hardware import (
    CycleHardwareRequest,
    synthesize_cycle_hardware,
)
from polecat_rt.solvers.engine_cycles import solve_engine_cycle
from polecat_rt.solvers.fasteners_threads import solve_closure_mechanics
from polecat_rt.solvers.monolithic_synthesizer import (
    AKL5_PRESET_SPEC,
    MonolithicSynthesisRequest,
    synthesize_monolithic_engine,
)

__all__ = [
    "DEFAULT_OUTPUTS_ROOT",
    "CHTOptimizePayload",
    "CatalogMaterialItem",
    "CatalogPropellantItem",
    "CatalogPropellantPairItem",
    "CatalogResponse",
    "ChampionItemResponse",
    "CycleHardwareSynthesizePayload",
    "DesignRunItemResponse",
    "DesignRunRequest",
    "DesignRunSubmittedResponse",
    "FluidsEvalRequest",
    "HealthResponse",
    "MonolithicSynthesizePayload",
    "PicoGKVoxelKernelRequest",
    "QualificationPackPayload",
    "RunProgressEvent",
    "app",
    "build_picogk_voxel_assembly",
    "create_app",
    "main",
]

DEFAULT_OUTPUTS_ROOT: Final[Path] = find_repo_root(__file__) / "outputs"
_TERMINAL_EVENT_STATUSES: Final[frozenset[str]] = frozenset(
    {
        "CONVERGED",
        "FEA_STRESS_FAIL",
        "THERMAL_SOAK_FAIL",
        "DFM_FAIL",
        "ERROR",
    }
)


# --------------------------------------------------------------------------- #
# Pydantic v2 Request / Response Schemas
# --------------------------------------------------------------------------- #
class HealthResponse(BaseModel):
    """Liveness response returned by ``GET /api/health``."""

    model_config = ConfigDict(frozen=True)

    status: str = "ok"
    service: str = "polecat-works-sidecar"
    version: str = __version__


class CatalogPropellantItem(BaseModel):
    """Propellant catalog metadata for UI dropdowns and tooltips."""

    model_config = ConfigDict(frozen=True)

    propellant_id: str
    name: str
    density_kg_m3: float
    c_star_ideal_m_s: float
    gamma: float
    flame_temp_K: float
    burn_rate_coeff_a: float
    pressure_exponent_n: float


class CatalogMaterialItem(BaseModel):
    """Material catalog metadata for casing and nozzle dropdowns."""

    model_config = ConfigDict(frozen=True)

    material_id: str
    name: str
    category: str
    is_brittle: bool
    reference_density_kg_m3: float
    max_service_temp_K: float
    cte_mean_per_K: float


class CatalogPropellantPairItem(BaseModel):
    """Liquid/Hybrid propellant pair metadata for regime-aware dropdowns."""

    model_config = ConfigDict(frozen=True)

    pair_id: str
    name: str
    regime: str
    oxidizer_name: str
    fuel_name: str
    of_min: float
    of_max: float
    of_nominal: float


class CatalogResponse(BaseModel):
    """Full catalog payload returned by ``GET /api/catalog``."""

    model_config = ConfigDict(frozen=True)

    propellants: list[CatalogPropellantItem]
    propellant_pairs: list[CatalogPropellantPairItem]
    propulsion_regimes: list[str]
    feed_architectures: list[str]
    engine_cycles: list[str]
    closure_types: list[str]
    nozzle_architectures: list[str]
    materials: list[CatalogMaterialItem]
    casing_materials: list[CatalogMaterialItem]
    manufacturing_profiles: list[str]
    geometry_kernels: list[str] = Field(default_factory=list)
    picogk_available: bool = False
    active_calibration_version: str


class VehicleAirframePayload(BaseModel):
    """Vehicle airframe & launch-rail config for 6-DoF RocketPy flight evaluation."""

    airframe_mass_kg: float = Field(default=3.2, gt=0.2, le=5000.0)
    caliber_m: float = Field(default=0.085, ge=0.02, le=2.0)
    length_m: float = Field(default=1.65, ge=0.3, le=30.0)
    nose_length_m: float = Field(default=0.32, ge=0.05, le=5.0)
    fin_count: int = Field(default=4, ge=3, le=8)
    rail_length_m: float = Field(default=3.0, ge=0.5, le=30.0)
    launch_altitude_m: float = Field(default=250.0, ge=-100.0, le=5000.0)

    def to_airframe_config(self) -> VehicleAirframeConfig:
        return VehicleAirframeConfig(
            airframe_mass_kg=self.airframe_mass_kg,
            caliber_m=self.caliber_m,
            length_m=self.length_m,
            nose_length_m=self.nose_length_m,
            fin_count=self.fin_count,
            rail_length_m=self.rail_length_m,
            launch_altitude_m=self.launch_altitude_m,
        )


class PicoGKVoxelKernelRequest(BaseModel):
    """Payload accepted by ``POST /api/picogk/voxel-kernel``."""

    kernel_mode: GeometryKernelMode = GeometryKernelMode.PICOGK_OPENVDB
    preset: PicoGKPreset = PicoGKPreset.REGEN_JACKET_LATTICE
    outer_diameter_m: float = Field(default=0.075, ge=0.015, le=2.0)
    length_m: float = Field(default=0.18, ge=0.06, le=3.0)
    wall_thickness_m: float = Field(default=0.0045, ge=0.0015, le=0.05)
    throat_ratio: float = Field(default=0.42, ge=0.22, le=0.78)
    coolant_channel_count: int = Field(default=24, ge=8, le=120)
    helical_twist_deg: float = Field(default=18.0, ge=0.0, le=45.0)
    truncation_fraction: float = Field(default=0.32, ge=0.15, le=0.80)
    voxel_size_mm: float = Field(default=1.25, ge=0.35, le=4.0)
    material_id: str = "Al_6061_T6"
    chamber_pressure_Pa: float = Field(default=5.0e6, ge=2.0e5, le=3.0e7)
    propulsion_regime: PropulsionRegime = PropulsionRegime.LIQUID_REGEN
    nozzle_architecture: NozzleArchitecture = NozzleArchitecture.RAO_BELL
    run_fem: bool = True
    export_vdb: bool = True

    injector_architecture: str = "COAXIAL_SWIRL"
    ox_port_standard: str = "AN-8"
    fuel_port_standard: str = "AN-6"
    coolant_passes: int = Field(default=2, ge=1, le=2)

    def to_kernel_request(self) -> KernelAssemblyRequest:
        return KernelAssemblyRequest(
            kernel_mode=self.kernel_mode,
            preset=self.preset,
            outer_diameter_m=self.outer_diameter_m,
            length_m=self.length_m,
            wall_thickness_m=self.wall_thickness_m,
            throat_ratio=self.throat_ratio,
            coolant_channel_count=self.coolant_channel_count,
            helical_twist_deg=self.helical_twist_deg,
            truncation_fraction=self.truncation_fraction,
            voxel_size_mm=self.voxel_size_mm,
            material_id=self.material_id,
            chamber_pressure_Pa=self.chamber_pressure_Pa,
            propulsion_regime=self.propulsion_regime,
            nozzle_architecture=self.nozzle_architecture,
            run_fem=self.run_fem,
            export_vdb=self.export_vdb,
            injector_architecture=self.injector_architecture,
            ox_port_standard=self.ox_port_standard,
            fuel_port_standard=self.fuel_port_standard,
            coolant_passes=self.coolant_passes,
        )


class MonolithicSynthesizePayload(BaseModel):
    """Payload accepted by ``POST /api/monolithic/synthesize``."""

    preset_name: str = "AKL-5 Style 5 kN CuCrZr Toroidal Aerospike"
    propulsion_regime: PropulsionRegime = PropulsionRegime.LIQUID_REGEN
    nozzle_architecture: NozzleArchitecture = NozzleArchitecture.TOROIDAL_AEROSPIKE
    propellant_pair_id: PropellantPairId = PropellantPairId.LOX_ETHANOL_E100
    of_ratio: float = Field(default=1.65, ge=0.8, le=6.0)
    target_avg_thrust_N: float = Field(default=5000.0, gt=50.0, le=1.0e7)
    design_chamber_pressure_Pa: float = Field(default=3.5e6, ge=2.0e5, le=3.0e7)
    max_outer_diameter_m: float = Field(default=0.160, ge=0.030, le=2.0)
    burn_time_s: float = Field(default=12.0, gt=0.2, le=600.0)
    safety_factor: float = Field(default=1.5, ge=1.0, le=6.0)
    l_star_m: float = Field(default=1.05, ge=0.4, le=3.0)
    coolant_channel_count: int = Field(default=36, ge=12, le=120)
    helical_twist_deg: float = Field(default=20.0, ge=0.0, le=45.0)
    coolant_passes: int = Field(default=2, ge=1, le=2)
    aerospike_truncation_fraction: float = Field(default=0.32, ge=0.15, le=0.80)
    aerospike_expansion_ratio: float = Field(default=18.0, ge=4.0, le=80.0)
    injector_architecture: str = "COAXIAL_SWIRL"
    ox_port_standard: str = "AN-8"
    fuel_port_standard: str = "AN-6"
    casing_material_id: str = MaterialId.CUCRZR_INCONEL625_BIMETALLIC.value
    liner_material: str = "CuCrZr_Inconel625_Bimetallic"
    engine_cycle: EngineCycle = EngineCycle.PRESSURE_FED
    geometry_kernel: GeometryKernelMode = GeometryKernelMode.POLECAT_NATIVE
    voxel_size_mm: float = Field(default=1.45, ge=0.45, le=4.0)
    run_fem: bool = True
    export_vdb: bool = True
    run_cht_optimization: bool = False
    film_cooling_fraction: float = Field(default=0.0, ge=0.0, le=0.20)
    base_bleed_mass_fraction: float = Field(default=0.02, ge=0.0, le=0.12)

    def to_synthesis_request(self) -> MonolithicSynthesisRequest:
        mat_raw = self.casing_material_id.strip()
        if mat_raw.lower() in ("cucrzr", "grcop-42", "grcop42"):
            mat_id = MaterialId.CUCRZR_INCONEL625_BIMETALLIC
        else:
            try:
                mat_id = MaterialId(mat_raw)
            except ValueError:
                mat_id = MaterialId.CUCRZR_INCONEL625_BIMETALLIC
        return MonolithicSynthesisRequest(
            preset_name=self.preset_name,
            propulsion_regime=self.propulsion_regime,
            nozzle_architecture=self.nozzle_architecture,
            propellant_pair_id=self.propellant_pair_id,
            of_ratio=self.of_ratio,
            target_avg_thrust_N=self.target_avg_thrust_N,
            design_chamber_pressure_Pa=self.design_chamber_pressure_Pa,
            max_outer_diameter_m=self.max_outer_diameter_m,
            burn_time_s=self.burn_time_s,
            safety_factor=self.safety_factor,
            l_star_m=self.l_star_m,
            coolant_channel_count=self.coolant_channel_count,
            helical_twist_deg=self.helical_twist_deg,
            coolant_passes=self.coolant_passes,
            aerospike_truncation_fraction=self.aerospike_truncation_fraction,
            aerospike_expansion_ratio=self.aerospike_expansion_ratio,
            injector_architecture=self.injector_architecture,
            ox_port_standard=self.ox_port_standard,
            fuel_port_standard=self.fuel_port_standard,
            casing_material_id=mat_id,
            liner_material=self.liner_material,
            engine_cycle=self.engine_cycle,
            geometry_kernel=self.geometry_kernel,
            voxel_size_mm=self.voxel_size_mm,
            run_fem=self.run_fem,
            export_vdb=self.export_vdb,
            run_cht_optimization=self.run_cht_optimization,
            film_cooling_fraction=self.film_cooling_fraction,
            base_bleed_mass_fraction=self.base_bleed_mass_fraction,
        )


class CHTOptimizePayload(BaseModel):
    """Payload accepted by ``POST /api/cht/optimize`` (Stage 42 coupled 3D CHT tuner)."""

    x_m: list[float] | None = None
    r_inner_m: list[float] | None = None
    channel_count: int = Field(default=32, ge=6, le=120)
    initial_w_ch_m: float = Field(default=1.8e-3, ge=4.0e-4, le=8.0e-3)
    initial_h_ch_m: float = Field(default=2.2e-3, ge=4.0e-4, le=8.0e-3)
    initial_t_liner_m: float = Field(default=1.6e-3, ge=4.0e-4, le=5.0e-3)
    initial_helix_angle_deg: float = Field(default=14.0, ge=0.0, le=45.0)
    liner_material: str = "CuCrZr"
    chamber_pressure_Pa: float = Field(default=3.5e6, ge=2.0e5, le=3.0e7)
    chamber_temp_K: float = Field(default=3100.0, ge=800.0, le=4200.0)
    c_star_m_s: float = Field(default=1650.0, ge=600.0, le=2800.0)
    gamma: float = Field(default=1.21, ge=1.08, le=1.67)
    film_cooling_fraction: float = Field(default=0.0, ge=0.0, le=0.20)
    mdot_coolant_kg_s: float = Field(default=1.0, gt=0.02, le=200.0)
    coolant_inlet_temp_K: float = Field(default=293.15, ge=20.0, le=500.0)
    coolant_inlet_pressure_Pa: float = Field(default=4.6e6, ge=3.0e5, le=4.0e7)
    coolant_id: str = "Ethanol"
    nozzle_architecture: str = "RAO_BELL"
    aerospike_truncation_fraction: float = Field(default=0.32, ge=0.15, le=0.80)
    base_bleed_mass_fraction: float = Field(default=0.02, ge=0.0, le=0.12)
    max_wall_temp_K: float | None = None
    max_chf_ratio: float = Field(default=0.70, ge=0.30, le=0.95)
    max_pressure_drop_Pa: float = Field(default=1.25e6, ge=5.0e4, le=1.0e7)


class CycleHardwareSynthesizePayload(BaseModel):
    """Payload accepted by ``POST /api/cycle-hardware/synthesize`` (Stage 43)."""

    engine_cycle: EngineCycle = EngineCycle.FULL_FLOW_STAGED_COMBUSTION
    propellant_pair_id: PropellantPairId = PropellantPairId.LOX_METHANE
    of_ratio: float = Field(default=3.50, ge=0.8, le=6.0)
    target_avg_thrust_N: float = Field(default=25000.0, gt=200.0, le=1.0e7)
    design_chamber_pressure_Pa: float = Field(default=1.2e7, ge=5.0e5, le=3.5e7)
    chamber_outer_radius_m: float = Field(default=0.056, ge=0.020, le=0.60)
    chamber_length_m: float = Field(default=0.22, ge=0.08, le=1.50)
    backend_mode: GeometryKernelMode = GeometryKernelMode.POLECAT_PICOGK_FUSION
    voxel_size_mm: float = Field(default=2.0, ge=0.60, le=5.0)
    min_octree_cell_mm: float = Field(default=0.02, ge=0.02, le=1.0)
    include_hx_lattice: bool = True
    reconstruct_brep: bool = True
    export_vdb: bool = True
    export_step: bool = False


class QualificationPackPayload(BaseModel):
    """Payload accepted by ``POST /api/qualification-pack/export`` (Stage 44)."""

    propulsion_regime: PropulsionRegime = PropulsionRegime.LIQUID_REGEN
    nozzle_architecture: NozzleArchitecture = NozzleArchitecture.TOROIDAL_AEROSPIKE
    propellant_id: PropellantId = PropellantId.KNSO
    propellant_pair_id: PropellantPairId = PropellantPairId.LOX_ETHANOL_E100
    of_ratio: float = Field(default=1.65, ge=0.8, le=6.0)
    target_avg_thrust_N: float = Field(default=5000.0, gt=50.0, le=1.0e7)
    design_chamber_pressure_Pa: float = Field(default=3.5e6, ge=2.0e5, le=3.5e7)
    max_outer_diameter_m: float = Field(default=0.160, ge=0.04, le=2.0)
    burn_time_s: float = Field(default=12.0, gt=0.2, le=600.0)
    safety_factor: float = Field(default=1.5, ge=1.0, le=6.0)
    coolant_channel_count: int = Field(default=36, ge=12, le=120)
    helical_twist_deg: float = Field(default=20.0, ge=0.0, le=45.0)
    liner_material: str = "CuCrZr_Inconel625_Bimetallic"
    casing_material_id: str = MaterialId.CUCRZR_INCONEL625_BIMETALLIC.value
    engine_cycle: EngineCycle = EngineCycle.PRESSURE_FED
    ox_port_standard: str = "AN-8"
    fuel_port_standard: str = "AN-6"
    voxel_size_mm: float = Field(default=1.8, ge=0.60, le=4.0)
    part_number: str = "PCW-AKL5-4401"
    revision: str = "REV-A"
    primary_blueprint_theme: BlueprintTheme = "light"

    @field_validator("nozzle_architecture", mode="before")
    @classmethod
    def _normalize_nozzle_arch(cls, v: Any) -> Any:
        if isinstance(v, str) and v.strip().upper() == "DE_LAVAL_CONICAL":
            return NozzleArchitecture.CONICAL.value
        return v

    def to_pack_request(self) -> QualificationPackRequest:
        mat_raw = self.casing_material_id.strip()
        try:
            mat_id = MaterialId(mat_raw)
        except ValueError:
            mat_id = MaterialId.CUCRZR_INCONEL625_BIMETALLIC
        return QualificationPackRequest(
            propulsion_regime=self.propulsion_regime,
            nozzle_architecture=self.nozzle_architecture,
            propellant_id=self.propellant_id,
            propellant_pair_id=self.propellant_pair_id,
            of_ratio=self.of_ratio,
            target_avg_thrust_N=self.target_avg_thrust_N,
            design_chamber_pressure_Pa=self.design_chamber_pressure_Pa,
            max_outer_diameter_m=self.max_outer_diameter_m,
            burn_time_s=self.burn_time_s,
            safety_factor=self.safety_factor,
            coolant_channel_count=self.coolant_channel_count,
            helical_twist_deg=self.helical_twist_deg,
            liner_material=self.liner_material,
            casing_material_id=mat_id,
            engine_cycle=self.engine_cycle,
            ox_port_standard=self.ox_port_standard,
            fuel_port_standard=self.fuel_port_standard,
            voxel_size_mm=self.voxel_size_mm,
            part_number=self.part_number,
            revision=self.revision,
            primary_blueprint_theme=self.primary_blueprint_theme,
        )


class DesignRunRequest(BaseModel):
    """Payload accepted by ``POST /api/designs/run``."""

    target_avg_thrust_N: float = Field(default=800.0, gt=0.0, le=1.0e7)
    burn_time_s: float = Field(default=2.0, gt=0.0, le=600.0)
    max_outer_diameter_m: float = Field(default=0.075, ge=5.0e-3, le=5.0)
    design_chamber_pressure_Pa: float = Field(default=5.0e6, ge=2.0e5, le=3.0e7)
    safety_factor: float = Field(default=1.5, ge=1.0, le=10.0)
    propellant_id: PropellantId = PropellantId.KNSO
    casing_material_id: MaterialId = MaterialId.AL_6061_T6
    nozzle_material_id: MaterialId = MaterialId.ISOMOLDED_GRAPHITE
    theta_conv: float = Field(default=45.0, gt=5.0, lt=85.0)
    r_fillet: float = Field(default=1.5, gt=0.1, le=10.0)
    manufacturing_profile: ManufacturingProfile = ManufacturingProfile.CNC_LATHE_MILL
    self_learn: bool = False
    run_fea: bool = True
    run_thermal: bool = True
    run_cfd: bool = False
    run_flight: bool = True
    airframe: VehicleAirframePayload | None = None
    post_burn_soak_s: float = Field(default=DEFAULT_POST_BURN_SOAK_S, ge=0.0, le=120.0)
    propulsion_regime: PropulsionRegime = PropulsionRegime.SOLID
    propellant_pair_id: PropellantPairId | None = None
    of_ratio: float = Field(default=1.6, ge=1.0, le=4.5)
    l_star_m: float = Field(default=1.1, ge=0.4, le=3.0)
    coolant_channel_count: int = Field(default=32, ge=12, le=180)
    helical_twist_deg: float = Field(default=15.0, ge=0.0, le=45.0)
    injector_type: InjectorType = InjectorType.IMPINGING_DOUBLET
    liner_material: str = "CuCrZr"
    feed_architecture: FeedArchitecture = FeedArchitecture.PRESSURE_FED
    engine_cycle: EngineCycle = EngineCycle.PRESSURE_FED
    closure_type: ClosureType = ClosureType.SNAP_RING
    nozzle_architecture: NozzleArchitecture = NozzleArchitecture.RAO_BELL
    aerospike_truncation_fraction: float = Field(default=0.32, ge=0.15, le=0.80)
    aerospike_expansion_ratio: float = Field(default=18.0, ge=4.0, le=80.0)
    oxidizer_tank_pressure_Pa: float = Field(default=5.5e6, ge=2.5e6, le=9.0e6)
    hybrid_port_geometry: HybridPortGeometry = HybridPortGeometry.SINGLE_PORT
    geometry_kernel: GeometryKernelMode = GeometryKernelMode.POLECAT_NATIVE

    def to_design_requirements(self) -> DesignRequirements:
        liquid_cfg: LiquidEngineConfig | None = None
        hybrid_cfg: HybridMotorConfig | None = None
        if self.propulsion_regime is PropulsionRegime.LIQUID_REGEN:
            liq_pairs = (
                PropellantPairId.LOX_ETHANOL_E100,
                PropellantPairId.LOX_RP1,
                PropellantPairId.LOX_KEROSENE,
                PropellantPairId.LOX_METHANE,
                PropellantPairId.N2O_ETHANOL,
            )
            liq_pair = (
                self.propellant_pair_id
                if self.propellant_pair_id in liq_pairs
                else PropellantPairId.LOX_ETHANOL_E100
            )
            liquid_cfg = LiquidEngineConfig(
                propellant_pair_id=liq_pair,
                of_ratio=self.of_ratio,
                l_star_m=self.l_star_m,
                coolant_channel_count=self.coolant_channel_count,
                helical_twist_deg=self.helical_twist_deg,
                injector_type=self.injector_type,
                liner_material=self.liner_material,
                feed_architecture=self.feed_architecture,
                engine_cycle=self.engine_cycle,
            )
        elif self.propulsion_regime is PropulsionRegime.HYBRID:
            hyb_pairs = (
                PropellantPairId.N2O_HTPB,
                PropellantPairId.N2O_PARAFFIN,
                PropellantPairId.HYBRID_LOX_HTPB,
                PropellantPairId.HYBRID_LOX_PARAFFIN,
                PropellantPairId.HYBRID_LOX_METHANE_SOLID,
                PropellantPairId.HYBRID_LOX_KEROSENE_GEL,
            )
            hyb_pair = (
                self.propellant_pair_id
                if self.propellant_pair_id in hyb_pairs
                else PropellantPairId.N2O_HTPB
            )
            hybrid_cfg = HybridMotorConfig(
                propellant_pair_id=hyb_pair,
                oxidizer_tank_pressure_Pa=self.oxidizer_tank_pressure_Pa,
                port_geometry=self.hybrid_port_geometry,
                of_ratio_target=self.of_ratio,
                engine_cycle=self.engine_cycle,
            )

        return DesignRequirements(
            target_avg_thrust_N=self.target_avg_thrust_N,
            burn_time_s=self.burn_time_s,
            max_outer_diameter_m=self.max_outer_diameter_m,
            design_chamber_pressure_Pa=self.design_chamber_pressure_Pa,
            safety_factor=self.safety_factor,
            propellant_id=self.propellant_id,
            casing_material_id=self.casing_material_id,
            nozzle_material_id=self.nozzle_material_id,
            theta_conv=self.theta_conv,
            r_fillet=self.r_fillet,
            propulsion_regime=self.propulsion_regime,
            nozzle_architecture=self.nozzle_architecture,
            closure_type=self.closure_type,
            engine_cycle=self.engine_cycle,
            liquid_config=liquid_cfg,
            hybrid_config=hybrid_cfg,
        )


class DAQStartRequest(BaseModel):
    """Configuration payload for ``POST /api/daq/start``."""

    design_run_id: str | None = None
    transport: Literal["replay", "serial", "udp"] = "replay"
    armed: bool = True
    serial_port: str = "/dev/ttyUSB0"
    baudrate: int = Field(default=921600, ge=9600, le=4000000)
    udp_host: str = "127.0.0.1"
    udp_port: int = Field(default=9900, ge=0, le=65535)
    replay_csv_path: str | None = None
    sample_rate_hz: float = Field(default=200.0, ge=20.0, le=2000.0)
    time_scale: float = Field(default=1.0, ge=0.1, le=200.0)
    inject_anomaly: bool = False
    burn_rate_bias: float = Field(default=1.06, ge=0.5, le=2.0)
    eta_bias: float = Field(default=0.96, ge=0.5, le=1.5)


class DAQStartResponse(BaseModel):
    """Initial envelope and stream metadata returned by ``POST /api/daq/start``."""

    model_config = ConfigDict(frozen=True)

    test_run_id: str
    design_run_id: str | None
    transport: str
    state: str
    ws_url: str
    sample_rate_hz: float
    udp_bound_port: int | None = None
    predicted_envelope: dict[str, Any]


class DAQArmRequest(BaseModel):
    """Payload accepted by ``POST /api/daq/arm``."""

    test_run_id: str
    armed: bool = True


class DAQStopRequest(BaseModel):
    """Payload accepted by ``POST /api/daq/stop``."""

    test_run_id: str


class DAQCommitRequest(BaseModel):
    """Payload accepted by ``POST /api/daq/commit``."""

    test_run_id: str


class FluidsEvalRequest(BaseModel):
    """Payload accepted by ``POST /api/runs/{run_id}/fluids``."""

    feed_architecture: FeedArchitecture = FeedArchitecture.GAS_GENERATOR_PUMP_FED


class DesignRunSubmittedResponse(BaseModel):
    """Response returned immediately by ``POST /api/designs/run``."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    status: str = "QUEUED"
    ws_url: str


class RunProgressEvent(BaseModel):
    """Single WebSocket progress frame streamed by ``WS /ws/runs/{run_id}``."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    stage: str
    progress_pct: float
    log_line: str
    intermediate_metrics: dict[str, Any] = Field(default_factory=dict)
    status: str = "RUNNING"


class DesignRunItemResponse(BaseModel):
    """Serialized historical run from ``polecat_memory.db``."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    timestamp: str
    parent_run_id: str | None
    calibration_version: str
    status: str
    fea_iterations: int
    wall_clock_s: float
    thermal_soak_margin: float
    dfm_passed: bool
    dfm_profile: str
    requirements: dict[str, Any]
    geometry_params: dict[str, float]
    solved_metrics: dict[str, float]
    failure_diagnostic: dict[str, Any] | None = None


class ChampionItemResponse(BaseModel):
    """Serialized Pareto champion per total-impulse class."""

    model_config = ConfigDict(frozen=True)

    impulse_class: str
    run_id: str
    propellant_mass_fraction: float
    specific_impulse_s: float
    total_impulse_Ns: float
    dry_mass_kg: float
    propellant_mass_kg: float
    step_path: str
    report_path: str
    promoted_at_utc: str


# --------------------------------------------------------------------------- #
# Subprocess Pipeline Worker (runs inside ProcessPoolExecutor)
# --------------------------------------------------------------------------- #
class SaveLocalExportPayload(BaseModel):
    """Payload accepted by ``POST /api/export/save-local``."""

    artifact_url: str
    filename: str | None = None


class VdbPathInspectPayload(BaseModel):
    """Payload accepted by ``POST /api/vdb/inspect-path``."""

    path: str


def _serialize_cfd_result(run_id: str, cfd: NozzleCFDResult) -> dict[str, Any]:
    return {
        "Cf_cfd": float(cfd.Cf_cfd),
        "Cf_ideal": float(cfd.Cf_ideal),
        "eta_nozzle_cfd": float(cfd.eta_nozzle_cfd),
        "thrust_cfd_N": float(cfd.thrust_cfd_N),
        "thrust_coeff_cf": float(cfd.Cf_cfd),
        "max_mach": float(cfd.max_mach),
        "peak_wall_heat_flux_W_m2": float(cfd.peak_wall_heat_flux_W_m2),
        "flow_separation_detected": bool(cfd.flow_separation_detected),
        "separation_location_m": cfd.separation_location_m,
        "separation_reason": cfd.separation_reason,
        "iterations_completed": int(cfd.iterations_completed),
        "solver_backend": str(cfd.solver_backend),
        "mach_contour_url": f"/api/artifacts/{run_id}/mach_contour.png",
        "wall_x_m": [round(float(v), 5) for v in cfd.wall_x_m[::2]],
        "wall_pressure_Pa": [round(float(v), 1) for v in cfd.wall_pressure_Pa[::2]],
        "wall_heat_flux_W_m2": [round(float(v), 1) for v in cfd.wall_heat_flux_W_m2[::2]],
        "mach_field": list(cfd.mach_field),
        "pressure_field": list(cfd.pressure_field),
        "temperature_field": list(cfd.temperature_field),
        "wall_contours": [[round(float(px), 5), round(float(py), 5)] for px, py in cfd.wall_contours],
    }


def _serialize_flight_result(flight: FlightMissionResult) -> dict[str, Any]:
    return {
        "apogee_m": float(flight.apogee_m),
        "apogee_asl_m": float(flight.apogee_asl_m),
        "apogee_time_s": float(flight.apogee_time_s),
        "max_mach": float(flight.max_mach),
        "max_velocity_m_s": float(flight.max_velocity_m_s),
        "max_acceleration_m_s2": float(flight.max_acceleration_m_s2),
        "max_dynamic_pressure_Pa": float(flight.max_dynamic_pressure_Pa),
        "rail_exit_velocity_m_s": float(flight.rail_exit_velocity_m_s),
        "min_static_margin_calibers": float(flight.min_static_margin_calibers),
        "max_static_margin_calibers": float(flight.max_static_margin_calibers),
        "burnout_time_s": float(flight.burnout_time_s),
        "downrange_at_apogee_m": float(flight.downrange_at_apogee_m),
        "max_g": float(flight.max_g),
        "solver_backend": str(flight.solver_backend),
        "t_s": list(flight.t_s),
        "altitude_m": list(flight.altitude_m),
        "velocity_m_s": list(flight.velocity_m_s),
        "acceleration_m_s2": list(flight.acceleration_m_s2),
        "mach_profile": list(flight.mach_profile),
        "dynamic_pressure_Pa": list(flight.dynamic_pressure_Pa),
        "downrange_m": list(flight.downrange_m),
        "pitch_deg": list(flight.pitch_deg),
        "yaw_deg": list(flight.yaw_deg),
        "gimbal_pitch_deg": list(flight.gimbal_pitch_deg),
        "gimbal_yaw_deg": list(flight.gimbal_yaw_deg),
        "airframe": {
            "airframe_mass_kg": float(flight.airframe.airframe_mass_kg),
            "caliber_m": float(flight.airframe.caliber_m),
            "length_m": float(flight.airframe.length_m),
            "nose_length_m": float(flight.airframe.nose_length_m),
            "fin_count": int(flight.airframe.fin_count),
            "rail_length_m": float(flight.airframe.rail_length_m),
            "launch_altitude_m": float(flight.airframe.launch_altitude_m),
        },
    }


def _execute_aerospike_pipeline(
    *,
    run_id: str,
    req_model: DesignRunRequest,
    req: DesignRequirements,
    run_dir: Path,
    prop_db_path: Path,
    emit: Callable[..., None],
    t0: float,
) -> dict[str, Any]:
    """Execute Stage 18 Axisymmetric MOC aerospike solver, cooled CAD, and LPBF DFM."""
    emit(
        "Stage 2: Toroidal Aerospike Thermochemistry & MOC",
        28.0,
        f"Solving Prandtl-Meyer MOC expansion fan (eps={req_model.aerospike_expansion_ratio:.1f}, "
        f"trunc={req_model.aerospike_truncation_fraction * 100:.0f}%)...",
    )
    sol_base = solve_propulsion(req, db_path=prop_db_path)
    bal = sol_base.state.ballistics
    assert bal is not None
    struct = sol_base.state.structural
    assert struct is not None
    mass_b = sol_base.state.mass
    assert mass_b is not None

    gamma_val = float(sol_base.extra.get("gamma", 1.21))
    c_star_val = float(sol_base.extra.get("c_star_eff_m_s", 1620.0))
    if sol_base.state.propellant is not None:
        gamma_val = float(sol_base.state.propellant.gamma)
        c_star_val = float(sol_base.state.propellant.c_star_m_s)

    aerospike_sol = solve_aerospike_moc(
        chamber_pressure_Pa=float(req.design_chamber_pressure_Pa),
        expansion_ratio=float(req_model.aerospike_expansion_ratio),
        gamma=gamma_val,
        target_thrust_N=float(req.target_avg_thrust_N),
        c_star_m_s=c_star_val,
        truncation_fraction=float(req_model.aerospike_truncation_fraction),
    )

    stride = max(1, len(sol_base.t_s) // 48)
    trace_common: dict[str, Any] = {
        "t_s": [round(float(v), 4) for v in sol_base.t_s[::stride]],
        "Pc_bar": [round(float(v) * 1.0e-5, 3) for v in sol_base.P_c_Pa[::stride]],
        "F_thrust_N": [
            round(float(aerospike_sol.summary.sea_level_thrust_N), 2)
            for _ in sol_base.t_s[::stride]
        ],
        "Kn": [round(float(bal.initial_kn), 2) for _ in sol_base.t_s[::stride]],
        "max_Pc_Pa": float(bal.max_chamber_pressure_Pa),
        "total_impulse_Ns": float(aerospike_sol.summary.sea_level_thrust_N * req.burn_time_s),
        "specific_impulse_s": float(
            aerospike_sol.summary.sea_level_thrust_N
            / max(1.0e-6, aerospike_sol.mdot_kg_s * 9.80665)
        ),
    }

    emit(
        "Stage 4: Cooled Toroidal Cowl & Spike B-Rep CAD",
        62.0,
        "Sweeping cowl & central-spike helical channels + coaxial return in build123d...",
        trace_common,
    )
    aero_cad: AerospikeCADResult = generate_aerospike_cad(
        aerospike_sol,
        output_dir=run_dir,
        channel_count=min(24, int(req_model.coolant_channel_count)),
        helical_twist_deg=min(20.0, float(req_model.helical_twist_deg)),
        material_id=req.casing_material_id,
    )

    emit(
        "Stage 7: LPBF Toroidal Aerospike DFM Gate",
        88.0,
        f"Inspecting cowl & spike overhangs (>= 45 deg) and rib walls for "
        f"{req_model.manufacturing_profile.value}...",
    )
    aero_dfm = validate_aerospike_dfm(aero_cad, profile=req_model.manufacturing_profile)
    dfm_checks_payload = [
        {
            "check_name": c.check_name,
            "passed": c.passed,
            "observed_value": float(c.observed_value),
            "limit_value": float(c.limit_value),
            "units": c.units,
            "message": c.message,
        }
        for c in aero_dfm.checks
    ]
    fos_actual = struct.allowable_stress_Pa / max(1.0, struct.von_mises_stress_Pa)
    status_str = "CONVERGED" if aero_dfm.passed else "DFM_FAIL"

    alt_stride = max(1, len(aerospike_sol.altitude_m) // 35)
    aerospike_payload: dict[str, Any] = {
        **json.loads(aerospike_sol.summary.model_dump_json()),
        "contour_x_m": [round(float(v), 5) for v in aerospike_sol.x_trunc_m],
        "contour_r_m": [round(float(v), 5) for v in aerospike_sol.r_trunc_m],
        "altitude_km": [
            round(float(v) * 1.0e-3, 2) for v in aerospike_sol.altitude_m[::alt_stride]
        ],
        "F_aerospike_N": [round(float(v), 2) for v in aerospike_sol.F_aerospike_N[::alt_stride]],
        "F_rao_bell_N": [round(float(v), 2) for v in aerospike_sol.F_rao_bell_N[::alt_stride]],
        "F_base_N": [round(float(v), 2) for v in aerospike_sol.F_base_N[::alt_stride]],
    }

    final_metrics: dict[str, Any] = {
        **trace_common,
        "run_id": run_id,
        "propulsion_regime": req.propulsion_regime.value,
        "nozzle_architecture": NozzleArchitecture.TOROIDAL_AEROSPIKE.value,
        "status": status_str,
        "impulse_class": classify_impulse_class(trace_common["total_impulse_Ns"]),
        "dry_mass_kg": float(aero_cad.total_dry_mass_kg),
        "propellant_mass_fraction": float(mass_b.propellant_mass_fraction),
        "S_vm_max_Pa": float(struct.von_mises_stress_Pa),
        "barlow_hoop_stress_Pa": float(struct.hoop_stress_Pa),
        "allowable_stress_Pa": float(struct.allowable_stress_Pa),
        "fos_actual": float(fos_actual),
        "required_safety_factor": float(req.safety_factor),
        "safety_margin": float(struct.margin_of_safety),
        "peak_stress_coords_m": [0.0, 0.0, float(aero_cad.spec.chamber_length_m)],
        "von_mises_min_pa": float(aero_cad.von_mises_min_pa),
        "von_mises_max_pa": float(aero_cad.von_mises_max_pa),
        "temp_min_k": float(aero_cad.temp_min_k),
        "temp_max_k": float(aero_cad.temp_max_k),
        "thermal_soak_margin": 0.35,
        "peak_casing_temp_K": float(aero_cad.temp_min_k + 45.0),
        "peak_nozzle_temp_K": float(aero_cad.temp_max_k),
        "dfm_passed": bool(aero_dfm.passed),
        "dfm_profile": aero_dfm.profile.value,
        "dfm_violations": list(aero_dfm.violations),
        "dfm_checks": dfm_checks_payload,
        "mc_worst_case_fos": float(fos_actual),
        "mc_nominal_fos": float(fos_actual),
        "mc_sampled_fos": [round(float(fos_actual), 4)],
        "mc_sampled_von_mises_mpa": [round(float(struct.von_mises_stress_Pa) * 1.0e-6, 3)],
        "aerospike": aerospike_payload,
        "requirements": json.loads(req.model_dump_json()),
        "artifacts": {
            "telemetry_glb": f"/api/artifacts/{run_id}/{aero_cad.telemetry_glb_path.name}",
            "stress_glb": f"/api/artifacts/{run_id}/{aero_cad.stress_glb_path.name}",
            "thermal_glb": f"/api/artifacts/{run_id}/{aero_cad.thermal_glb_path.name}",
            "assembly_glb": f"/api/artifacts/{run_id}/{aero_cad.assembly_glb_path.name}",
            "assembly_step": f"/api/artifacts/{run_id}/{aero_cad.assembly_step_path.name}",
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(final_metrics, indent=2), encoding="utf-8")
    elapsed = time.perf_counter() - t0
    emit(
        "Complete",
        100.0,
        f"TOROIDAL_AEROSPIKE run {run_id} finished ({status_str}) in {elapsed:.2f}s.",
        final_metrics,
        status=status_str,
    )
    return final_metrics


def _execute_non_solid_pipeline(
    *,
    run_id: str,
    req_model: DesignRunRequest,
    req: DesignRequirements,
    run_dir: Path,
    mem_path: Path,
    prop_db_path: Path,
    emit: Callable[..., None],
    t0: float,
) -> dict[str, Any]:
    """Execute ``LIQUID_REGEN`` or ``HYBRID`` sizing, CAD/GLB generation, and DFM gate."""
    regime = req.propulsion_regime
    emit(
        f"Stage 2: {regime.value} Propulsion Solver",
        24.0,
        f"Solving {regime.value} internal ballistics, thermochemistry, and thermal load...",
    )
    sol = solve_propulsion(req, db_path=prop_db_path)
    active_state = sol.state
    bal = active_state.ballistics
    assert bal is not None
    struct = active_state.structural
    assert struct is not None
    mass_b = active_state.mass
    assert mass_b is not None

    stride = max(1, len(sol.t_s) // 48)
    trace_common: dict[str, Any] = {
        "t_s": [round(float(v), 4) for v in sol.t_s[::stride]],
        "Pc_bar": [round(float(v) * 1.0e-5, 3) for v in sol.P_c_Pa[::stride]],
        "F_thrust_N": [round(float(v), 2) for v in sol.F_thrust_N[::stride]],
        "Kn": [round(float(bal.initial_kn), 2) for _ in sol.t_s[::stride]],
        "max_Pc_Pa": float(bal.max_chamber_pressure_Pa),
        "total_impulse_Ns": float(bal.total_impulse_Ns),
        "specific_impulse_s": float(bal.specific_impulse_s),
        "x_axial_m": [round(float(v), 5) for v in sol.x_axial_m[::2]],
        "q_wall_W_m2": [round(float(v), 1) for v in sol.q_wall_W_m2[::2]],
    }

    if regime is PropulsionRegime.LIQUID_REGEN:
        emit(
            "Stage 4: Regenerative Chamber & Injector B-Rep CAD",
            58.0,
            "Sweeping helical/axial cooling channels, manifolds & injector plate (build123d)...",
            trace_common,
        )
        liq_cad = generate_liquid_regen_cad(sol, output_dir=run_dir, db_path=prop_db_path)
        emit(
            "Stage 7: LPBF Regenerative DFM Inspection",
            86.0,
            f"Checking rib >= 0.7 mm and >= 45 deg overhang "
            f"({req_model.manufacturing_profile.value})...",
        )
        liq_dfm = validate_liquid_regen_dfm(
            liq_cad,
            profile=req_model.manufacturing_profile,
        )
        emit(
            "Stage 8b: 1D Feed Network, MOC Surge & Turbopump Cycle",
            92.0,
            f"Solving {req_model.feed_architecture.value} hydraulic cascade, "
            "50 ms MOC water-hammer, and impeller/volute CAD...",
        )
        feed_analysis = analyze_feed_network(
            sol,
            feed_architecture=req_model.feed_architecture,
            db_path=prop_db_path,
        )
        tp_design: TurbopumpDesign | None = None
        tp_cad: TurbopumpCADResult | None = None
        if req_model.feed_architecture is FeedArchitecture.GAS_GENERATOR_PUMP_FED:
            tp_design = size_turbopump_gg_cycle(
                sol,
                feed_analysis=feed_analysis,
                db_path=prop_db_path,
            )
            tp_cad = generate_turbopump_cad(
                tp_design.summary,
                output_dir=run_dir,
                stage="oxidizer",
            )

        feed_payload, tp_payload, tp_artifacts = _serialize_feed_and_turbopump(
            run_id, feed_analysis, tp_design, tp_cad
        )
        rc = active_state.regen_cooling
        inj = active_state.liquid_injector
        assert rc is not None
        assert inj is not None

        dfm_checks_payload = [
            {
                "check_name": c.check_name,
                "passed": c.passed,
                "observed_value": float(c.observed_value),
                "limit_value": float(c.limit_value),
                "units": c.units,
                "message": c.message,
            }
            for c in liq_dfm.checks
        ]
        fos_actual = (struct.allowable_stress_Pa) / max(1.0, struct.von_mises_stress_Pa)
        status_str = "CONVERGED" if (liq_dfm.passed and rc.thermal_margin_ok) else "DFM_FAIL"
        artifacts_payload: dict[str, Any] = {
            "telemetry_glb": f"/api/artifacts/{run_id}/{liq_cad.telemetry_glb_path.name}",
            "stress_glb": f"/api/artifacts/{run_id}/{liq_cad.stress_glb_path.name}",
            "thermal_glb": f"/api/artifacts/{run_id}/{liq_cad.thermal_glb_path.name}",
            "assembly_glb": f"/api/artifacts/{run_id}/{liq_cad.assembly_glb_path.name}",
            "assembly_step": f"/api/artifacts/{run_id}/{liq_cad.assembly_step_path.name}",
            **tp_artifacts,
        }
        dry_mass_total = float(
            tp_design.summary.engine_dry_mass_total_kg
            if tp_design is not None
            else liq_cad.total_dry_mass_kg
        )
        final_metrics: dict[str, Any] = {
            **trace_common,
            "run_id": run_id,
            "propulsion_regime": regime.value,
            "feed_architecture": req_model.feed_architecture.value,
            "status": status_str,
            "impulse_class": classify_impulse_class(float(bal.total_impulse_Ns)),
            "dry_mass_kg": dry_mass_total,
            "propellant_mass_fraction": float(mass_b.propellant_mass_fraction),
            "S_vm_max_Pa": float(struct.von_mises_stress_Pa),
            "barlow_hoop_stress_Pa": float(struct.hoop_stress_Pa),
            "allowable_stress_Pa": float(struct.allowable_stress_Pa),
            "fos_actual": float(fos_actual),
            "required_safety_factor": float(req.safety_factor),
            "safety_margin": float(struct.margin_of_safety),
            "peak_stress_coords_m": [0.0, 0.0, float(sol.extra.get("z_throat_m", 0.1))],
            "von_mises_min_pa": float(liq_cad.von_mises_min_pa),
            "von_mises_max_pa": float(liq_cad.von_mises_max_pa),
            "temp_min_k": float(liq_cad.temp_min_k),
            "temp_max_k": float(liq_cad.temp_max_k),
            "thermal_soak_margin": float(1.0 / max(1.0e-3, rc.hot_wall_temp_ratio) - 1.0),
            "peak_casing_temp_K": float(rc.coolant_outlet_temp_K),
            "peak_nozzle_temp_K": float(rc.peak_hot_wall_temp_K),
            "dfm_passed": bool(liq_dfm.passed),
            "dfm_profile": liq_dfm.profile.value,
            "dfm_violations": list(liq_dfm.violations),
            "dfm_checks": dfm_checks_payload,
            "mc_worst_case_fos": float(fos_actual),
            "mc_nominal_fos": float(fos_actual),
            "mc_sampled_fos": [round(float(fos_actual), 4)],
            "mc_sampled_von_mises_mpa": [round(float(struct.von_mises_stress_Pa) * 1.0e-6, 3)],
            "regen_cooling": {
                **json.loads(rc.model_dump_json()),
                "T_wall_hot_K": [
                    round(float(v), 2)
                    for v in np.asarray(sol.extra["T_wall_hot_K"], dtype=float)[::2]
                ],
                "T_coolant_K": [
                    round(float(v), 2)
                    for v in np.asarray(sol.extra["T_coolant_K"], dtype=float)[::2]
                ],
            },
            "liquid_injector": json.loads(inj.model_dump_json()),
            "feed_network": feed_payload,
            "turbopump": tp_payload,
            "closure": (
                json.loads(active_state.closure.model_dump_json())
                if active_state.closure is not None
                else None
            ),
            "engine_cycle": (
                json.loads(active_state.engine_cycle.model_dump_json())
                if active_state.engine_cycle is not None
                else None
            ),
            "requirements": json.loads(req.model_dump_json()),
            "artifacts": artifacts_payload,
        }
    else:
        # HYBRID regime: motor CAD + GLB + geometric DFM
        emit(
            "Stage 4: Hybrid Motor Chamber & Nozzle CAD",
            58.0,
            "Generating hybrid motor casing, nozzle, bulkhead, and retaining ring STEP solids...",
            trace_common,
        )
        cad_res = generate_motor_cad(active_state, output_dir=run_dir, db_path=prop_db_path)
        emit(
            "Stage 7: Pre-Release DFM Inspection",
            86.0,
            f"Inspecting hybrid B-Rep solids for {req_model.manufacturing_profile.value}...",
        )
        dfm_rep = validate_dfm(
            cad_res,
            profile=req_model.manufacturing_profile,
            memory_db_path=mem_path,
            db_path=prop_db_path,
        )
        mesh_bundle = export_cad_and_fea_glb(cad_res, output_dir=run_dir)
        hr = active_state.hybrid_result
        assert hr is not None
        dfm_checks_payload = [
            {
                "check_name": c.check_name,
                "passed": c.passed,
                "observed_value": float(c.observed_value),
                "limit_value": float(c.limit_value),
                "units": c.units,
                "message": c.message,
            }
            for c in dfm_rep.checks
        ]
        fos_actual = struct.allowable_stress_Pa / max(1.0, struct.von_mises_stress_Pa)
        status_str = "CONVERGED" if struct.margin_of_safety >= 0.0 else "FEA_STRESS_FAIL"
        final_metrics = {
            **trace_common,
            "run_id": run_id,
            "propulsion_regime": regime.value,
            "status": status_str,
            "impulse_class": classify_impulse_class(float(bal.total_impulse_Ns)),
            "dry_mass_kg": float(cad_res.total_dry_mass_kg),
            "propellant_mass_fraction": float(mass_b.propellant_mass_fraction),
            "S_vm_max_Pa": float(struct.von_mises_stress_Pa),
            "barlow_hoop_stress_Pa": float(struct.hoop_stress_Pa),
            "allowable_stress_Pa": float(struct.allowable_stress_Pa),
            "fos_actual": float(fos_actual),
            "required_safety_factor": float(req.safety_factor),
            "safety_margin": float(struct.margin_of_safety),
            "peak_stress_coords_m": list(mesh_bundle.peak_stress_coords_m),
            "von_mises_min_pa": float(mesh_bundle.von_mises_min_pa),
            "von_mises_max_pa": float(mesh_bundle.von_mises_max_pa),
            "temp_min_k": float(mesh_bundle.temp_min_k),
            "temp_max_k": float(mesh_bundle.temp_max_k),
            "thermal_soak_margin": 0.45,
            "peak_casing_temp_K": float(DEFAULT_CASING_WALL_TEMP_K),
            "peak_nozzle_temp_K": 1150.0,
            "dfm_passed": bool(dfm_rep.passed),
            "dfm_profile": dfm_rep.profile.value,
            "dfm_violations": list(dfm_rep.violations),
            "dfm_checks": dfm_checks_payload,
            "mc_worst_case_fos": float(dfm_rep.monte_carlo.worst_case_safety_factor),
            "mc_nominal_fos": float(dfm_rep.monte_carlo.nominal_safety_factor),
            "mc_sampled_fos": [
                round(float(v), 4) for v in dfm_rep.monte_carlo.sampled_safety_factors
            ],
            "mc_sampled_von_mises_mpa": [
                round(float(v) * 1.0e-6, 3) for v in dfm_rep.monte_carlo.sampled_von_mises_Pa
            ],
            "hybrid_telemetry": {
                **json.loads(hr.model_dump_json()),
                "P_tank_bar": [
                    round(float(v) * 1.0e-5, 3)
                    for v in np.asarray(sol.extra["P_tank_Pa"], dtype=float)[::stride]
                ],
                "of_ratio_t": [
                    round(float(v), 3)
                    for v in np.asarray(sol.extra["of_ratio_t"], dtype=float)[::stride]
                ],
                "g_ox_kg_m2s": [
                    round(float(v), 1)
                    for v in np.asarray(sol.extra["g_ox_kg_m2s"], dtype=float)[::stride]
                ],
            },
            "closure": (
                json.loads(active_state.closure.model_dump_json())
                if active_state.closure is not None
                else None
            ),
            "engine_cycle": (
                json.loads(active_state.engine_cycle.model_dump_json())
                if active_state.engine_cycle is not None
                else None
            ),
            "requirements": json.loads(req.model_dump_json()),
            "artifacts": {
                "telemetry_glb": f"/api/artifacts/{run_id}/{mesh_bundle.glb_path.name}",
                "stress_glb": f"/api/artifacts/{run_id}/{mesh_bundle.stress_glb_path.name}",
                "thermal_glb": f"/api/artifacts/{run_id}/{mesh_bundle.thermal_glb_path.name}",
                "assembly_glb": f"/api/artifacts/{run_id}/{mesh_bundle.assembly_glb_path.name}",
                "assembly_step": f"/api/artifacts/{run_id}/motor_assembly.step",
                "telemetry_vtk": f"/api/artifacts/{run_id}/{mesh_bundle.vtk_path.name}",
            },
        }

    (run_dir / "summary.json").write_text(json.dumps(final_metrics, indent=2), encoding="utf-8")
    elapsed = time.perf_counter() - t0
    emit(
        "Complete",
        100.0,
        f"{regime.value} run {run_id} finished ({final_metrics['status']}) in {elapsed:.2f}s.",
        final_metrics,
        status=str(final_metrics["status"]),
    )
    return final_metrics


def _serialize_feed_and_turbopump(
    run_id: str,
    feed_analysis: FeedNetworkAnalysis,
    tp_design: TurbopumpDesign | None,
    tp_cad: TurbopumpCADResult | None,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, str]]:
    ox = feed_analysis.oxidizer
    fu = feed_analysis.fuel
    feed_payload: dict[str, Any] = {
        **json.loads(feed_analysis.result.model_dump_json()),
        "oxidizer_cascade": [
            {"label": lbl, "pressure_bar": round(float(p) * 1.0e-5, 3)}
            for lbl, p in zip(ox.cascade_labels, ox.cascade_pressures_Pa, strict=True)
        ],
        "fuel_cascade": [
            {"label": lbl, "pressure_bar": round(float(p) * 1.0e-5, 3)}
            for lbl, p in zip(fu.cascade_labels, fu.cascade_pressures_Pa, strict=True)
        ],
        "moc_transient": {
            "t_ms": [round(float(v) * 1.0e3, 2) for v in ox.moc.t_s],
            "valve_opening": [round(float(v), 3) for v in ox.moc.valve_opening],
            "P_ox_valve_bar": [round(float(v) * 1.0e-5, 3) for v in ox.moc.P_valve_upstream_Pa],
            "P_fuel_valve_bar": [
                round(float(v) * 1.0e-5, 3)
                for v in np.interp(ox.moc.t_s, fu.moc.t_s, fu.moc.P_valve_upstream_Pa)
            ],
            "wave_speed_ox_m_s": round(float(ox.moc.wave_speed_m_s), 1),
            "wave_speed_fuel_m_s": round(float(fu.moc.wave_speed_m_s), 1),
        },
    }
    tp_payload = json.loads(tp_design.summary.model_dump_json()) if tp_design is not None else None
    extra_artifacts: dict[str, str] = {}
    if tp_cad is not None:
        extra_artifacts["turbopump_glb"] = (
            f"/api/artifacts/{run_id}/{tp_cad.turbopump_glb_path.name}"
        )
        extra_artifacts["turbopump_step"] = (
            f"/api/artifacts/{run_id}/{tp_cad.assembly_step_path.name}"
        )
    return feed_payload, tp_payload, extra_artifacts


def _append_progress_event(events_file: Path, event: dict[str, Any]) -> None:
    events_file.parent.mkdir(parents=True, exist_ok=True)
    with events_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event) + "\n")
        fh.flush()


def _execute_design_pipeline_worker(
    run_id: str,
    request_json: str,
    run_dir_str: str,
    memory_db_str: str,
    propellant_db_str: str,
) -> dict[str, Any]:
    """Top-level picklable worker executing Stages 1-11 in a separate process."""
    t0 = time.perf_counter()
    run_dir = Path(run_dir_str)
    run_dir.mkdir(parents=True, exist_ok=True)
    events_file = run_dir / "events.jsonl"
    mem_path = Path(memory_db_str)
    prop_db_path = Path(propellant_db_str)

    def emit(
        stage: str,
        pct: float,
        msg: str,
        metrics: dict[str, Any] | None = None,
        status: str = "RUNNING",
    ) -> None:
        _append_progress_event(
            events_file,
            {
                "run_id": run_id,
                "stage": stage,
                "progress_pct": round(float(pct), 1),
                "log_line": msg,
                "intermediate_metrics": metrics or {},
                "status": status,
            },
        )

    try:
        req_model = DesignRunRequest.model_validate_json(request_json)
        req = req_model.to_design_requirements()

        if req_model.nozzle_architecture is NozzleArchitecture.TOROIDAL_AEROSPIKE:
            return _execute_aerospike_pipeline(
                run_id=run_id,
                req_model=req_model,
                req=req,
                run_dir=run_dir,
                prop_db_path=prop_db_path,
                emit=emit,
                t0=t0,
            )

        if req_model.propulsion_regime is not PropulsionRegime.SOLID:
            return _execute_non_solid_pipeline(
                run_id=run_id,
                req_model=req_model,
                req=req,
                run_dir=run_dir,
                mem_path=mem_path,
                prop_db_path=prop_db_path,
                emit=emit,
                t0=t0,
            )

        emit(
            "Stage 1: Warm-Start & Priors",
            8.0,
            f"Querying polecat_memory.db for neighbors (F={req.target_avg_thrust_N:.0f} N)...",
        )
        warm_matches = query_nearest_designs(
            req,
            k=3,
            db_path=mem_path,
            propellant_db_path=prop_db_path,
        )
        soak_prior = thermal_soak_knockdown(
            req.burn_time_s,
            DEFAULT_THERMAL_LINER_THICKNESS_M,
            casing_material_id=req.casing_material_id.value,
            db_path=mem_path,
            propellant_db_path=prop_db_path,
        )
        learned_kt = groove_stress_multiplier(2.0e-3, 0.5e-3, db_path=mem_path)

        emit(
            "Stage 2: 1D Internal Ballistics",
            20.0,
            "Solving nozzle area ratio (brentq) and BATES grain RK45 ODE...",
            {"warm_neighbors": len(warm_matches), "learned_groove_kt": round(learned_kt, 3)},
        )
        sol_1d = solve_ballistics_1d(req, db_path=prop_db_path)
        active_state = sol_1d.state

        ballistics_trace = {
            "t_s": [round(float(v), 4) for v in sol_1d.t[::4]],
            "Pc_bar": [round(float(v) * 1.0e-5, 3) for v in sol_1d.P_c[::4]],
            "F_thrust_N": [round(float(v), 2) for v in sol_1d.F_thrust[::4]],
            "Kn": [round(float(v), 2) for v in sol_1d.K_n[::4]],
            "max_Pc_Pa": float(sol_1d.max_Pc_Pa),
            "total_impulse_Ns": float(sol_1d.total_impulse_Ns),
            "specific_impulse_s": float(sol_1d.ode.specific_impulse_s),
        }

        if req_model.self_learn:
            emit(
                "Stage 3: Surrogate NSGA-II Optimizer",
                36.0,
                "Screening 2,200+ candidate architectures with PolecatPhysicsSurrogate...",
                ballistics_trace,
            )
            opt_res = optimize_engine_architecture(
                req,
                output_dir=run_dir / "optimization",
                wall_temperature_K=soak_prior.predicted_wall_temp_K,
                db_path=mem_path,
                propellant_db_path=prop_db_path,
            )
            active_state = opt_res.state

        emit(
            "Stage 4: Headless 3D B-Rep CAD",
            50.0,
            "Generating watertight STEP solids (casing, nozzle, forward_bulkhead, aft_ring)...",
            ballistics_trace,
        )
        cad_res = generate_motor_cad(
            active_state,
            output_dir=run_dir,
            db_path=prop_db_path,
        )
        active_state = cad_res.state

        fea_frd_path: Path | None = None
        fea_res = None
        if req_model.run_fea:
            emit(
                "Stage 5: Gmsh C3D10 & CalculiX 3D FEA",
                64.0,
                "Meshing casing + forward bulkhead with C3D10 and running CalculiX static solve...",
            )
            cad_res, _mesh_res, fea_res = verify_structure_fea(
                cad_res,
                output_dir=run_dir / "fea",
                wall_temperature_K=DEFAULT_CASING_WALL_TEMP_K,
                mesh_size_from_curvature=12,
                mesh_size_min_mm=3.0,
                mesh_size_max_mm=15.0,
                db_path=prop_db_path,
            )
            fea_frd_path = fea_res.frd_path

        thermal_res = None
        thermal_frd_path: Path | None = None
        peak_temps: dict[int, float] | None = None
        if req_model.run_thermal:
            emit(
                "Stage 6: Bartz + CalculiX Transient Thermal Soak",
                78.0,
                f"Running *HEAT TRANSFER over {req.burn_time_s:.1f}s burn + "
                f"{req_model.post_burn_soak_s:.1f}s soak and coupled *STATIC...",
            )
            thermal_res = run_coupled_thermo_structural_fea(
                cad_res,
                output_dir=run_dir / "thermal",
                post_burn_soak_s=req_model.post_burn_soak_s,
                mesh_size_from_curvature=11,
                mesh_size_min_mm=3.0,
                mesh_size_max_mm=15.0,
                db_path=prop_db_path,
            )
            active_state = thermal_res.state
            thermal_frd_path = thermal_res.thermal.heat_frd_path
            peak_temps = thermal_res.thermal.peak_nodal_temps_K
            if fea_frd_path is None:
                fea_frd_path = thermal_res.static_frd_path

        emit(
            "Stage 7: Pre-Release DFM & Surrogate Tolerance MC",
            88.0,
            f"Inspecting B-Rep solids for {req_model.manufacturing_profile.value} and "
            "running 200-sample +/-0.05 mm Monte Carlo...",
        )
        dfm_rep = validate_dfm(
            cad_res,
            profile=req_model.manufacturing_profile,
            memory_db_path=mem_path,
            db_path=prop_db_path,
        )
        active_state = dfm_rep.state.evolve(
            thermal=thermal_res.state.thermal if thermal_res is not None else active_state.thermal
        )

        emit(
            "Stage 8: GLB & VTK 3D Asset Export",
            94.0,
            "Packing binary .glb with COLOR_0, von_mises_pa, and temp_k vertex attributes...",
        )
        mesh_bundle = export_cad_and_fea_glb(
            cad_res,
            output_dir=run_dir,
            frd_path=fea_frd_path,
            thermal_frd_path=thermal_frd_path,
            peak_nodal_temps_k=peak_temps,
        )

        cfd_res: NozzleCFDResult | None = None
        if req_model.run_cfd:
            emit(
                "Stage 8b: SU2 2D Axisymmetric Nozzle CFD",
                95.0,
                "Running SU2_CFD SST RANS nozzle & plume simulation...",
            )
            cfd_res = run_nozzle_cfd(
                cad_res,
                output_dir=run_dir / "cfd",
                db_path=prop_db_path,
            )
            shutil.copy2(cfd_res.mach_contour_path, run_dir / "mach_contour.png")

        flight_res: FlightMissionResult | None = None
        if req_model.run_flight:
            emit(
                "Stage 8c: RocketPy 6-DoF Flight Simulation",
                96.0,
                "Integrating 6-DoF launch-rail & apogee trajectory with RocketPy...",
            )
            af_cfg = (
                req_model.airframe.to_airframe_config() if req_model.airframe is not None else None
            )
            flight_res = simulate_flight_mission(
                sol_1d,
                cad_result=cad_res,
                airframe=af_cfg,
                output_dir=run_dir / "mission",
                db_path=prop_db_path,
            )

        rec = record_design_run(
            active_state,
            run_id=run_id,
            fea_result=fea_res,
            thermal_result=thermal_res,
            dfm_report=dfm_rep,
            cfd_result=cfd_res,
            wall_clock_s=time.perf_counter() - t0,
            db_path=mem_path,
            propellant_db_path=prop_db_path,
        )
        retrain_if_ready(
            models_dir=run_dir.parent.parent / "models",
            db_path=mem_path,
            propellant_db_path=prop_db_path,
        )
        retroactive_audit(
            "sidecar-auto-audit",
            propellant_id=req.propellant_id,
            db_path=mem_path,
            propellant_db_path=prop_db_path,
        )
        mine_engineering_rules(db_path=mem_path)
        promote_pareto_archive(
            champions_dir=run_dir.parent / "champions",
            db_path=mem_path,
            propellant_db_path=prop_db_path,
        )

        s_vm_max_pa = float(rec.solved_metrics.get("peak_von_mises_stress_Pa", 0.0))
        if fea_res is not None:
            allowable_stress_pa = float(fea_res.allowable_stress_Pa)
        elif active_state.structural is not None:
            allowable_stress_pa = float(active_state.structural.allowable_stress_Pa) / float(
                req.safety_factor
            )
        else:
            allowable_stress_pa = max(1.0, s_vm_max_pa)
        fos_actual = (allowable_stress_pa * float(req.safety_factor)) / max(1.0, s_vm_max_pa)

        peak_casing_temp_k = float(
            thermal_res.thermal.peak_casing_temp_K if thermal_res else DEFAULT_CASING_WALL_TEMP_K
        )
        peak_nozzle_temp_k = float(
            thermal_res.thermal.peak_nozzle_temp_K if thermal_res else 1150.0
        )

        drawing_pack: DrawingPackResult | None = None
        if rec.status in (DesignRunStatus.CONVERGED, DesignRunStatus.STATIC_FIRE_VERIFIED):
            emit(
                "Stage 9: 2D DXF Drawings & Fabrication PDF",
                97.0,
                f"Generating layered DXF sheets and fabrication_pack_{run_id}.pdf...",
            )
            drawing_pack = generate_drawing_pack(
                cad_res,
                run_id=run_id,
                output_dir=run_dir,
                dfm_report=dfm_rep,
                fos_structural=float(fos_actual),
                required_safety_factor=float(req.safety_factor),
                thermal_soak_margin=float(rec.thermal_soak_margin),
                peak_casing_temp_K=peak_casing_temp_k,
                peak_nozzle_temp_K=peak_nozzle_temp_k,
                calibration_version=rec.calibration_version,
                db_path=prop_db_path,
            )

        dfm_checks_payload = [
            {
                "check_name": c.check_name,
                "passed": c.passed,
                "observed_value": float(c.observed_value),
                "limit_value": float(c.limit_value),
                "units": c.units,
                "message": c.message,
            }
            for c in dfm_rep.checks
        ]
        mc_sampled_fos = [round(float(v), 4) for v in dfm_rep.monte_carlo.sampled_safety_factors]
        mc_sampled_vm_mpa = [
            round(float(v) * 1.0e-6, 3) for v in dfm_rep.monte_carlo.sampled_von_mises_Pa
        ]

        artifacts_payload: dict[str, Any] = {
            "telemetry_glb": f"/api/artifacts/{run_id}/{mesh_bundle.glb_path.name}",
            "stress_glb": f"/api/artifacts/{run_id}/{mesh_bundle.stress_glb_path.name}",
            "thermal_glb": f"/api/artifacts/{run_id}/{mesh_bundle.thermal_glb_path.name}",
            "assembly_glb": f"/api/artifacts/{run_id}/{mesh_bundle.assembly_glb_path.name}",
            "assembly_step": f"/api/artifacts/{run_id}/motor_assembly.step",
            "telemetry_vtk": f"/api/artifacts/{run_id}/{mesh_bundle.vtk_path.name}",
            "manufacturing_pack": f"/api/artifacts/{run_id}/manufacturing-pack",
            "export_pack": f"/api/artifacts/{run_id}/export-pack",
        }
        if drawing_pack is not None:
            artifacts_payload["fabrication_pdf"] = (
                f"/api/artifacts/{run_id}/{drawing_pack.pdf_path.name}"
            )
            artifacts_payload["dxf_drawings"] = {
                key: f"/api/artifacts/{run_id}/{path.name}"
                for key, path in drawing_pack.dxf_paths.items()
            }
        if cfd_res is not None:
            artifacts_payload["mach_contour"] = f"/api/artifacts/{run_id}/mach_contour.png"

        final_metrics: dict[str, Any] = {
            **ballistics_trace,
            "run_id": run_id,
            "propulsion_regime": PropulsionRegime.SOLID.value,
            "status": rec.status.value,
            "impulse_class": classify_impulse_class(float(sol_1d.total_impulse_Ns)),
            "dry_mass_kg": float(cad_res.total_dry_mass_kg),
            "propellant_mass_fraction": float(
                active_state.mass.propellant_mass_fraction if active_state.mass else 0.0
            ),
            "S_vm_max_Pa": s_vm_max_pa,
            "barlow_hoop_stress_Pa": float(rec.solved_metrics.get("barlow_hoop_stress_Pa", 0.0)),
            "allowable_stress_Pa": allowable_stress_pa,
            "fos_actual": float(fos_actual),
            "required_safety_factor": float(req.safety_factor),
            "safety_margin": float(rec.solved_metrics.get("safety_margin", 0.0)),
            "peak_stress_coords_m": list(mesh_bundle.peak_stress_coords_m),
            "von_mises_min_pa": float(mesh_bundle.von_mises_min_pa),
            "von_mises_max_pa": float(mesh_bundle.von_mises_max_pa),
            "temp_min_k": float(mesh_bundle.temp_min_k),
            "temp_max_k": float(mesh_bundle.temp_max_k),
            "thermal_soak_margin": float(rec.thermal_soak_margin),
            "peak_casing_temp_K": peak_casing_temp_k,
            "peak_nozzle_temp_K": peak_nozzle_temp_k,
            "dfm_passed": bool(dfm_rep.passed),
            "dfm_profile": dfm_rep.profile.value,
            "dfm_violations": list(dfm_rep.violations),
            "dfm_checks": dfm_checks_payload,
            "mc_worst_case_fos": float(dfm_rep.monte_carlo.worst_case_safety_factor),
            "mc_nominal_fos": float(dfm_rep.monte_carlo.nominal_safety_factor),
            "mc_sampled_fos": mc_sampled_fos,
            "mc_sampled_von_mises_mpa": mc_sampled_vm_mpa,
            "closure": (
                json.loads(active_state.closure.model_dump_json())
                if active_state.closure is not None
                else None
            ),
            "engine_cycle": None,
            "requirements": json.loads(req.model_dump_json()),
            "artifacts": artifacts_payload,
            "cfd": _serialize_cfd_result(run_id, cfd_res) if cfd_res is not None else None,
            "flight": _serialize_flight_result(flight_res) if flight_res is not None else None,
        }
        (run_dir / "summary.json").write_text(
            json.dumps(final_metrics, indent=2),
            encoding="utf-8",
        )
        (run_dir / "dfm_audit.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "profile": dfm_rep.profile.value,
                    "passed": dfm_rep.passed,
                    "checks": dfm_checks_payload,
                    "violations": list(dfm_rep.violations),
                    "mc_worst_case_fos": float(dfm_rep.monte_carlo.worst_case_safety_factor),
                    "mc_nominal_fos": float(dfm_rep.monte_carlo.nominal_safety_factor),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        elapsed = time.perf_counter() - t0
        emit(
            "Complete",
            100.0,
            f"Run {run_id} finished with status={rec.status.value} in {elapsed:.2f}s.",
            final_metrics,
            status=rec.status.value,
        )
        return final_metrics
    except Exception as exc:
        emit(
            "Error",
            100.0,
            f"Pipeline failed: {exc}",
            {"error": str(exc)},
            status="ERROR",
        )
        raise


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _get_active_calibration_version(prop_db_path: Path, mem_db_path: Path) -> str:
    if prop_db_path.is_file():
        conn = sqlite3.connect(prop_db_path)
        try:
            tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='calibration_runs'"
            ).fetchone()
            if tbl is not None:
                row = conn.execute(
                    "SELECT calibration_id FROM calibration_runs "
                    "ORDER BY timestamp_utc DESC LIMIT 1"
                ).fetchone()
                if row is not None:
                    return str(row[0])
        finally:
            conn.close()
    runs = list_design_runs(db_path=mem_db_path)
    if runs:
        return runs[0].calibration_version
    return "nominal-v1"


def _hydrate_historical_run(
    run_id: str,
    out_root: Path,
    mem_path: Path,
    prop_db_path: Path,
) -> Path:
    """Materialize CAD/GLB/DFM summary artifacts on demand for a historical DB run."""
    run_dir = out_root / "runs" / run_id
    asm_glb = run_dir / "assembly.glb"
    summary_file = run_dir / "summary.json"
    if asm_glb.is_file() and summary_file.is_file():
        return run_dir

    rec = get_design_run(run_id, db_path=mem_path)
    run_dir.mkdir(parents=True, exist_ok=True)
    req = rec.requirements
    sol_1d = solve_ballistics_1d(req, db_path=prop_db_path)
    cad_res = generate_motor_cad(sol_1d.state, output_dir=run_dir, db_path=prop_db_path)
    dfm_rep = validate_dfm(
        cad_res,
        profile=rec.dfm_profile,
        memory_db_path=mem_path,
        db_path=prop_db_path,
    )
    mesh_bundle = export_cad_and_fea_glb(cad_res, output_dir=run_dir)

    s_vm_max_pa = float(
        rec.solved_metrics.get(
            "peak_von_mises_stress_Pa",
            cad_res.state.structural.von_mises_stress_Pa if cad_res.state.structural else 0.0,
        )
    )
    allowable_stress_pa = (
        float(cad_res.state.structural.allowable_stress_Pa) / float(req.safety_factor)
        if cad_res.state.structural is not None
        else max(1.0, s_vm_max_pa)
    )
    fos_actual = (allowable_stress_pa * float(req.safety_factor)) / max(1.0, s_vm_max_pa)
    dfm_checks_payload = [
        {
            "check_name": c.check_name,
            "passed": c.passed,
            "observed_value": float(c.observed_value),
            "limit_value": float(c.limit_value),
            "units": c.units,
            "message": c.message,
        }
        for c in dfm_rep.checks
    ]
    summary_payload: dict[str, Any] = {
        "t_s": [round(float(v), 4) for v in sol_1d.t[::4]],
        "Pc_bar": [round(float(v) * 1.0e-5, 3) for v in sol_1d.P_c[::4]],
        "F_thrust_N": [round(float(v), 2) for v in sol_1d.F_thrust[::4]],
        "Kn": [round(float(v), 2) for v in sol_1d.K_n[::4]],
        "max_Pc_Pa": float(sol_1d.max_Pc_Pa),
        "total_impulse_Ns": float(sol_1d.total_impulse_Ns),
        "specific_impulse_s": float(sol_1d.ode.specific_impulse_s),
        "run_id": run_id,
        "status": rec.status.value,
        "impulse_class": classify_impulse_class(float(sol_1d.total_impulse_Ns)),
        "dry_mass_kg": float(cad_res.total_dry_mass_kg),
        "propellant_mass_fraction": float(
            rec.solved_metrics.get(
                "propellant_mass_fraction",
                cad_res.state.mass.propellant_mass_fraction if cad_res.state.mass else 0.0,
            )
        ),
        "S_vm_max_Pa": s_vm_max_pa,
        "barlow_hoop_stress_Pa": float(rec.solved_metrics.get("barlow_hoop_stress_Pa", 0.0)),
        "allowable_stress_Pa": allowable_stress_pa,
        "fos_actual": float(fos_actual),
        "required_safety_factor": float(req.safety_factor),
        "safety_margin": float(rec.solved_metrics.get("safety_margin", 0.0)),
        "peak_stress_coords_m": list(mesh_bundle.peak_stress_coords_m),
        "von_mises_min_pa": float(mesh_bundle.von_mises_min_pa),
        "von_mises_max_pa": float(mesh_bundle.von_mises_max_pa),
        "temp_min_k": float(mesh_bundle.temp_min_k),
        "temp_max_k": float(mesh_bundle.temp_max_k),
        "thermal_soak_margin": float(rec.thermal_soak_margin),
        "peak_casing_temp_K": float(rec.solved_metrics.get("peak_casing_temp_K", 350.0)),
        "peak_nozzle_temp_K": float(rec.solved_metrics.get("peak_nozzle_temp_K", 1150.0)),
        "dfm_passed": bool(rec.dfm_passed and dfm_rep.passed),
        "dfm_profile": dfm_rep.profile.value,
        "dfm_violations": list(dfm_rep.violations),
        "dfm_checks": dfm_checks_payload,
        "mc_worst_case_fos": float(dfm_rep.monte_carlo.worst_case_safety_factor),
        "mc_nominal_fos": float(dfm_rep.monte_carlo.nominal_safety_factor),
        "mc_sampled_fos": [round(float(v), 4) for v in dfm_rep.monte_carlo.sampled_safety_factors],
        "mc_sampled_von_mises_mpa": [
            round(float(v) * 1.0e-6, 3) for v in dfm_rep.monte_carlo.sampled_von_mises_Pa
        ],
        "requirements": json.loads(req.model_dump_json()),
        "artifacts": {
            "telemetry_glb": f"/api/artifacts/{run_id}/{mesh_bundle.glb_path.name}",
            "stress_glb": f"/api/artifacts/{run_id}/{mesh_bundle.stress_glb_path.name}",
            "thermal_glb": f"/api/artifacts/{run_id}/{mesh_bundle.thermal_glb_path.name}",
            "assembly_glb": f"/api/artifacts/{run_id}/{mesh_bundle.assembly_glb_path.name}",
            "assembly_step": f"/api/artifacts/{run_id}/motor_assembly.step",
            "telemetry_vtk": f"/api/artifacts/{run_id}/{mesh_bundle.vtk_path.name}",
            "manufacturing_pack": f"/api/artifacts/{run_id}/manufacturing-pack",
        },
    }
    summary_file.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    (run_dir / "dfm_audit.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "profile": dfm_rep.profile.value,
                "passed": bool(rec.dfm_passed and dfm_rep.passed),
                "checks": dfm_checks_payload,
                "violations": list(dfm_rep.violations),
                "mc_worst_case_fos": float(dfm_rep.monte_carlo.worst_case_safety_factor),
                "mc_nominal_fos": float(dfm_rep.monte_carlo.nominal_safety_factor),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return run_dir


_DRAWING_DXF_FILENAMES: Final[tuple[str, ...]] = (
    "casing.dxf",
    "nozzle.dxf",
    "forward_bulkhead.dxf",
    "aft_ring.dxf",
    "motor_assembly.dxf",
)


def _load_run_context(
    run_id: str,
    out_root: Path,
    mem_path: Path,
    prop_db_path: Path,
) -> tuple[Path, DesignRequirements, dict[str, Any], ManufacturingProfile, str, float]:
    """Resolve ``(run_dir, requirements, summary_data, dfm_profile, cal_ver, soak_margin)`` cleanly across all regimes."""
    run_dir = out_root / "runs" / run_id
    summary_file = run_dir / "summary.json"
    if summary_file.is_file():
        sdata: dict[str, Any] = json.loads(summary_file.read_text(encoding="utf-8"))
        if isinstance(sdata.get("requirements"), dict):
            req = DesignRequirements.model_validate(sdata["requirements"])
            dfm_raw = str(sdata.get("dfm_profile") or ManufacturingProfile.CNC_LATHE_MILL.value)
            try:
                dfm_prof = ManufacturingProfile(dfm_raw)
            except ValueError:
                dfm_prof = ManufacturingProfile.CNC_LATHE_MILL
            cal_ver = str(sdata.get("calibration_version", "v1.2.0"))
            soak_m = float(sdata.get("thermal_soak_margin", 0.35))
            return run_dir, req, sdata, dfm_prof, cal_ver, soak_m

    run_dir = _hydrate_historical_run(run_id, out_root, mem_path, prop_db_path)
    rec = get_design_run(run_id, db_path=mem_path)
    summary_file = run_dir / "summary.json"
    sdata = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.is_file() else {}
    return (
        run_dir,
        rec.requirements,
        sdata,
        rec.dfm_profile,
        rec.calibration_version,
        float(rec.thermal_soak_margin),
    )


def _ensure_cam_and_specs_files(
    *,
    run_id: str,
    run_dir: Path,
    req: DesignRequirements,
    summary_data: dict[str, Any],
    prop_db_path: Path,
    sol_state: Any,
) -> dict[str, Any]:
    """Ensure ``.cli``, ``.ngc``, analytical ``.step``, ``.stl``, and ``manufacturing_specs.json`` exist."""
    import polecat_sk

    from polecat_rt.cad_bridge.step_reconstructor import reconstruct_step_from_sdf

    run_dir.mkdir(parents=True, exist_ok=True)
    desc = sol_state.cad_descriptor
    r_od_m = max(
        0.025,
        (
            float(sol_state.casing.outer_diameter_m) * 0.5
            if sol_state.casing is not None
            else (float(desc.chamber_outer_radius_m) if desc is not None else 0.5 * req.max_outer_diameter_m)
        ),
    )
    r_in_m = max(
        0.010,
        (
            float(sol_state.casing.inner_diameter_m) * 0.5
            if sol_state.casing is not None
            else (float(desc.chamber_inner_radius_m) if desc is not None else max(0.010, r_od_m - 0.008))
        ),
    )
    if r_in_m >= r_od_m - 0.002:
        r_in_m = max(0.008, r_od_m - 0.005)
    len_m = max(
        0.08,
        (
            float(sol_state.casing.length_m)
            if sol_state.casing is not None
            else (float(desc.chamber_length_m) if desc is not None else 0.14)
        ),
    )

    sdf_node = None
    sparse_field = None
    cli_path = run_dir / "lpbf_slices.cli"
    ngc_path = run_dir / "post_machining_ports_flanges.ngc"
    step_candidates = [
        run_dir / "motor_assembly.step",
        run_dir / "regen_chamber_assembly.step",
        run_dir / "aerospike_assembly.step",
        run_dir / "engine_analytical.step",
    ]
    has_step = any(p.is_file() and p.stat().st_size > 128 for p in step_candidates)
    stl_path = run_dir / "engine_monolithic.stl"

    if not has_step or not cli_path.is_file() or cli_path.stat().st_size < 32:
        sdf_node = polecat_sk.SdfNode.cylinder(r_od_m, len_m).subtract(
            polecat_sk.SdfNode.cylinder(r_in_m, len_m + 0.02)
        )
        sparse_field = polecat_sk.SparseField.from_sdf(sdf_node, voxel_size_mm=1.6)

    if not has_step and sdf_node is not None:
        reconstruct_step_from_sdf(
            sdf_node,
            run_dir / "motor_assembly.step",
            adaptive_octree=True,
            min_cell_size_mm=1.2,
            max_cell_size_mm=2.5,
        )

    if not stl_path.is_file() or stl_path.stat().st_size < 84:
        asm_glb = run_dir / "assembly.glb"
        if asm_glb.is_file() and asm_glb.stat().st_size > 128:
            loaded = trimesh.load(asm_glb, force="mesh")
            if isinstance(loaded, trimesh.Scene):
                loaded = trimesh.util.concatenate(list(loaded.geometry.values()))
            if isinstance(loaded, trimesh.Trimesh) and len(loaded.faces) > 0:
                loaded.export(stl_path)
        elif sparse_field is not None:
            sparse_field.extract_mesh().export_stl(stl_path)

    if not cli_path.is_file() or cli_path.stat().st_size < 32:
        assert sparse_field is not None
        bmin, bmax = sparse_field.bounds()
        z_mid_mm = 0.5 * (float(bmin[2]) + float(bmax[2])) * 1.0e3
        stack = polecat_sk.slice_sparse_field_for_lpbf(
            sparse_field,
            layer_height_mm=0.25,
            hatch_spacing_mm=0.20,
            z_min_mm=z_mid_mm - 6.0,
            z_max_mm=z_mid_mm + 6.0,
            max_layers=40,
        )
        stack.export_cli(cli_path)

    if not ngc_path.is_file() or ngc_path.stat().st_size < 32:
        r_od_mm = r_od_m * 1.0e3
        r_in_mm = r_in_m * 1.0e3
        prog = polecat_sk.compile_lathe_gcode(
            part_name=f"PCW_{run_id}",
            stock_outer_radius_mm=r_od_mm + 3.0,
            stock_inner_radius_mm=max(4.0, r_in_mm - 2.0),
            stock_z_min_mm=-2.0,
            stock_z_max_mm=max(42.0, min(len_m * 1.0e3, 180.0)),
            od_profile_zr_mm=[(0.0, r_od_mm), (38.0, r_od_mm)],
            id_profile_zr_mm=[(0.0, r_in_mm), (38.0, r_in_mm)],
            grooves=[("AS568_GLAND", 6.0, 9.5, r_od_mm, max(3.0, r_od_mm - 2.2), False, 0.4, 3.0)],
            threads=[("CLOSING_THREAD", 22.0, 34.0, r_od_mm, 1.5, False, 4)],
            dialect="linuxcnc",
        )
        prog.export_ngc(ngc_path)

    bal = sol_state.ballistics
    specs = {
        "polecat_version": __version__,
        "run_id": run_id,
        "propulsion_regime": req.propulsion_regime.value,
        "nozzle_architecture": req.nozzle_architecture.value,
        "propellant_id": req.propellant_id.value,
        "propellant_pair_id": (
            req.liquid_config.propellant_pair_id.value
            if req.liquid_config is not None
            else (req.hybrid_config.propellant_pair_id.value if req.hybrid_config is not None else None)
        ),
        "casing_material_id": req.casing_material_id.value,
        "nozzle_material_id": req.nozzle_material_id.value,
        "closure_type": req.closure_type.value,
        "engine_cycle": req.engine_cycle.value,
        "outer_diameter_mm": round(2.0 * r_od_m * 1.0e3, 3),
        "inner_diameter_mm": round(2.0 * r_in_m * 1.0e3, 3),
        "max_Pc_Pa": float(bal.max_chamber_pressure_Pa if bal is not None else req.design_chamber_pressure_Pa),
        "F_avg_N": float(bal.avg_thrust_N if bal is not None else req.target_avg_thrust_N),
        "specific_impulse_s": float(bal.specific_impulse_s if bal is not None else summary_data.get("specific_impulse_s", 140.0)),
        "total_impulse_Ns": float(bal.total_impulse_Ns if bal is not None else req.target_avg_thrust_N * req.burn_time_s),
        "burn_time_s": float(bal.burn_time_s if bal is not None else req.burn_time_s),
        "dfm_passed": bool(summary_data.get("dfm_passed", True)),
        "fos_actual": float(summary_data.get("fos_actual", req.safety_factor)),
    }
    (run_dir / "manufacturing_specs.json").write_text(json.dumps(specs, indent=2), encoding="utf-8")
    _ = prop_db_path
    return specs


def _ensure_manufacturing_pack_zip(
    run_id: str,
    out_root: Path,
    mem_path: Path,
    prop_db_path: Path,
) -> tuple[Path, str]:
    """Ensure STEP, STL, GLB, NGC, CLI, DXF, PDF & manufacturing_specs.json exist and bundle into ZIP."""
    run_dir, req, summary_data, dfm_profile, cal_ver, soak_margin = _load_run_context(
        run_id, out_root, mem_path, prop_db_path
    )
    sol_prop = solve_propulsion(req, db_path=prop_db_path)
    pdf_name = f"fabrication_pack_{run_id}.pdf"
    is_solid_tube = (
        req.propulsion_regime is PropulsionRegime.SOLID
        and req.nozzle_architecture is not NozzleArchitecture.TOROIDAL_AEROSPIKE
    )

    if is_solid_tube:
        expected_drawings = [run_dir / name for name in _DRAWING_DXF_FILENAMES] + [run_dir / pdf_name]
        if any(not p.is_file() for p in expected_drawings):
            cad_res = generate_motor_cad(sol_prop.state, output_dir=run_dir, db_path=prop_db_path)
            dfm_rep = validate_dfm(
                cad_res,
                profile=dfm_profile,
                memory_db_path=mem_path,
                db_path=prop_db_path,
            )
            fos_struct = float(
                summary_data.get("fos_actual", dfm_rep.monte_carlo.nominal_safety_factor)
            )
            peak_casing_k = float(summary_data.get("peak_casing_temp_K", DEFAULT_CASING_WALL_TEMP_K))
            peak_nozzle_k = float(summary_data.get("peak_nozzle_temp_K", 1150.0))
            generate_drawing_pack(
                cad_res,
                run_id=run_id,
                output_dir=run_dir,
                dfm_report=dfm_rep,
                fos_structural=fos_struct,
                required_safety_factor=float(req.safety_factor),
                thermal_soak_margin=soak_margin,
                peak_casing_temp_K=peak_casing_k,
                peak_nozzle_temp_K=peak_nozzle_k,
                calibration_version=cal_ver,
                db_path=prop_db_path,
            )
    else:
        bp_pdf = run_dir / f"blueprints_{run_id}_light.pdf"
        if not bp_pdf.is_file():
            meta = BlueprintMetadata(
                part_number=f"PCW-{run_id[:8].upper()}",
                revision="REV-A",
                title=f"{req.propulsion_regime.value} {req.nozzle_architecture.value}",
                material=(
                    (req.liquid_config.liner_material if req.liquid_config is not None else None)
                    or req.casing_material_id.value
                ),
                mass_kg=float(summary_data.get("dry_mass_kg", 2.5)),
                nozzle_architecture=req.nozzle_architecture.value,
                propulsion_regime=req.propulsion_regime.value,
                engine_cycle=req.engine_cycle.value,
                fos_structural=float(summary_data.get("fos_actual", req.safety_factor)),
            )
            z_mm = np.asarray(sol_prop.x_axial_m, dtype=float) * 1.0e3
            r_in_mm = np.asarray(sol_prop.r_contour_m, dtype=float) * 1.0e3
            r_out_mm = np.maximum(r_in_mm + 4.5, 0.5 * req.max_outer_diameter_m * 1.0e3)
            generate_engineering_blueprints(
                output_dir=run_dir,
                theme="light",
                z_mm=z_mm,
                r_inner_mm=r_in_mm,
                r_outer_mm=r_out_mm,
                metadata=meta,
            )

    _ensure_cam_and_specs_files(
        run_id=run_id,
        run_dir=run_dir,
        req=req,
        summary_data=summary_data,
        prop_db_path=prop_db_path,
        sol_state=sol_prop.state,
    )

    zip_name = f"polecat_{run_id}_manufacturing_pack.zip"
    zip_path = run_dir / zip_name
    candidate_names = [
        "casing.step",
        "nozzle.step",
        "forward_bulkhead.step",
        "aft_ring.step",
        "motor_assembly.step",
        "regen_chamber_assembly.step",
        "aerospike_assembly.step",
        "engine_analytical.step",
        "engine_monolithic.stl",
        "assembly.glb",
        "lpbf_slices.cli",
        "post_machining_ports_flanges.ngc",
        "manufacturing_specs.json",
        "summary.json",
        "dfm_audit.json",
        pdf_name,
        *_DRAWING_DXF_FILENAMES,
    ]
    for p in sorted(run_dir.glob("*.dxf")) + sorted(run_dir.glob("*.pdf")) + sorted(run_dir.glob("*.svg")):
        if p.name not in candidate_names:
            candidate_names.append(p.name)

    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in candidate_names:
            candidate = run_dir / fname
            if candidate.is_file() and candidate.stat().st_size > 0:
                zf.write(candidate, arcname=fname)
    return zip_path, zip_name


def _ensure_cam_slice_pack_zip(
    run_id: str,
    out_root: Path,
    mem_path: Path,
    prop_db_path: Path,
) -> tuple[Path, str]:
    """Ensure ``.ngc``, ``.cli``, DFM & specs exist, and bundle into ``polecat_{run_id}_cam_slice_pack.zip``."""
    run_dir, req, summary_data, _, _, _ = _load_run_context(
        run_id, out_root, mem_path, prop_db_path
    )
    sol_prop = solve_propulsion(req, db_path=prop_db_path)
    _ensure_cam_and_specs_files(
        run_id=run_id,
        run_dir=run_dir,
        req=req,
        summary_data=summary_data,
        prop_db_path=prop_db_path,
        sol_state=sol_prop.state,
    )
    zip_name = f"polecat_{run_id}_cam_slice_pack.zip"
    zip_path = run_dir / zip_name
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in (
            "lpbf_slices.cli",
            "post_machining_ports_flanges.ngc",
            "manufacturing_specs.json",
            "dfm_audit.json",
            "dfm_overhang_powder_report.json",
        ):
            cand = run_dir / fname
            if cand.is_file() and cand.stat().st_size > 0:
                zf.write(cand, arcname=fname)
    return zip_path, zip_name


def _record_to_response(rec: DesignRunRecord) -> DesignRunItemResponse:
    diag_dict: dict[str, Any] | None = None
    if rec.failure_diagnostic is not None:
        d = rec.failure_diagnostic
        diag_dict = {
            "failure_mode": d.failure_mode.value,
            "failure_node_coords": list(d.failure_node_coords),
            "stress_concentration_ratio": d.stress_concentration_ratio,
            "peak_Kn_ratio": d.peak_Kn_ratio,
            "allowable_limit_SI": d.allowable_limit_SI,
            "observed_value_SI": d.observed_value_SI,
            "notes": d.notes,
        }
    return DesignRunItemResponse(
        run_id=rec.run_id,
        timestamp=rec.timestamp,
        parent_run_id=rec.parent_run_id,
        calibration_version=rec.calibration_version,
        status=rec.status.value,
        fea_iterations=rec.fea_iterations,
        wall_clock_s=rec.wall_clock_s,
        thermal_soak_margin=rec.thermal_soak_margin,
        dfm_passed=rec.dfm_passed,
        dfm_profile=rec.dfm_profile,
        requirements=json.loads(rec.requirements.model_dump_json()),
        geometry_params=rec.geometry_params,
        solved_metrics=rec.solved_metrics,
        failure_diagnostic=diag_dict,
    )


# --------------------------------------------------------------------------- #
# FastAPI Application Factory
# --------------------------------------------------------------------------- #
def create_app(
    *,
    outputs_root: str | os.PathLike[str] = DEFAULT_OUTPUTS_ROOT,
    memory_db_path: str | os.PathLike[str] | None = None,
    propellant_db_path: str | os.PathLike[str] | None = None,
    max_workers: int = 2,
) -> FastAPI:
    """Create the Polecat Works FastAPI sidecar application."""
    out_root = Path(outputs_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    active_futures: dict[str, Future[dict[str, Any]]] = {}
    pool_holder: dict[str, ProcessPoolExecutor] = {}
    daq_sessions: dict[str, dict[str, Any]] = {}

    mp_ctx = multiprocessing.get_context("spawn")

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        pool_holder["pool"] = ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_ctx)
        try:
            yield
        finally:
            for sess in list(daq_sessions.values()):
                bridge_obj = sess.get("bridge")
                if isinstance(bridge_obj, DAQStreamBridge):
                    with suppress(Exception):
                        await bridge_obj.stop()
            daq_sessions.clear()
            pool = pool_holder.pop("pool", None)
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)

    api = FastAPI(
        title="Polecat Works Sidecar API",
        version=__version__,
        description="Deterministic SRM CEM, CAD, CalculiX FEA, and self-learning API.",
        lifespan=lifespan,
    )
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _mem_path() -> Path:
        return resolve_memory_db_path(memory_db_path)

    def _prop_path() -> Path:
        return ensure_database(resolve_db_path(propellant_db_path))

    @api.get("/api/health", response_model=HealthResponse)
    async def get_health() -> HealthResponse:
        return HealthResponse()

    @api.get("/api/catalog", response_model=CatalogResponse)
    async def get_catalog() -> CatalogResponse:
        p_db = _prop_path()
        m_db = _mem_path()

        props: list[CatalogPropellantItem] = []
        for pid in list_propellants(p_db):
            pr = get_propellant_props(pid, db_path=p_db)
            props.append(
                CatalogPropellantItem(
                    propellant_id=pr.propellant_id.value,
                    name=pr.name,
                    density_kg_m3=pr.density_kg_m3,
                    c_star_ideal_m_s=pr.c_star_ideal_m_s,
                    gamma=pr.gamma,
                    flame_temp_K=pr.flame_temp_K,
                    burn_rate_coeff_a=pr.burn_rate_coeff_a,
                    pressure_exponent_n=pr.pressure_exponent_n,
                )
            )

        mats: list[CatalogMaterialItem] = []
        casing_mats: list[CatalogMaterialItem] = []
        for mid in list_materials(p_db):
            mi = get_material_info(mid, db_path=p_db)
            item = CatalogMaterialItem(
                material_id=mi.material_id.value,
                name=mi.name,
                category=mi.category,
                is_brittle=mi.is_brittle,
                reference_density_kg_m3=mi.reference_density_kg_m3,
                max_service_temp_K=mi.max_service_temp_K,
                cte_mean_per_K=mi.cte_mean_per_K,
            )
            mats.append(item)
            if not mi.is_brittle:
                casing_mats.append(item)

        pair_items = [
            CatalogPropellantPairItem(
                pair_id=bp.pair_id.value,
                name=bp.name,
                regime=bp.regime.value,
                oxidizer_name=bp.oxidizer_name,
                fuel_name=bp.fuel_name,
                of_min=bp.of_min,
                of_max=bp.of_max,
                of_nominal=bp.of_nominal,
            )
            for bp in list_bipropellant_pairs(db_path=p_db)
        ]

        return CatalogResponse(
            propellants=props,
            propellant_pairs=pair_items,
            propulsion_regimes=[r.value for r in PropulsionRegime],
            feed_architectures=[f.value for f in FeedArchitecture],
            engine_cycles=[c.value for c in EngineCycle],
            closure_types=[c.value for c in ClosureType],
            nozzle_architectures=[n.value for n in NozzleArchitecture],
            materials=mats,
            casing_materials=casing_mats,
            manufacturing_profiles=[p.value for p in ManufacturingProfile],
            geometry_kernels=[
                GeometryKernelMode.POLECAT_NATIVE.value,
                GeometryKernelMode.PICOGK_OPENVDB.value,
                GeometryKernelMode.HYBRID_FUSION.value,
            ],
            picogk_available=is_picogk_available(),
            active_calibration_version=_get_active_calibration_version(p_db, m_db),
        )

    @api.post("/api/designs/run", response_model=DesignRunSubmittedResponse)
    async def start_design_run(payload: DesignRunRequest) -> DesignRunSubmittedResponse:
        # Validate DesignRequirements upfront (catches brittle casing or unit slips)
        try:
            _ = payload.to_design_requirements()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        run_id = f"run-{uuid.uuid4().hex[:10]}"
        run_dir = out_root / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        events_file = run_dir / "events.jsonl"
        _append_progress_event(
            events_file,
            {
                "run_id": run_id,
                "stage": "Queued",
                "progress_pct": 1.0,
                "log_line": f"Dispatched {run_id} to background ProcessPoolExecutor...",
                "intermediate_metrics": {},
                "status": "RUNNING",
            },
        )

        pool = pool_holder.get("pool")
        if pool is None:
            pool = ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_ctx)
            pool_holder["pool"] = pool

        fut = pool.submit(
            _execute_design_pipeline_worker,
            run_id,
            payload.model_dump_json(),
            str(run_dir),
            str(_mem_path()),
            str(_prop_path()),
        )
        active_futures[run_id] = fut
        return DesignRunSubmittedResponse(
            run_id=run_id,
            status="QUEUED",
            ws_url=f"/ws/runs/{run_id}",
        )

    @api.websocket("/ws/runs/{run_id}")
    async def stream_run_events(websocket: WebSocket, run_id: str) -> None:
        await websocket.accept()
        events_file = out_root / "runs" / run_id / "events.jsonl"
        sent_lines = 0
        idle_ticks = 0
        try:
            while idle_ticks < 1200:
                if events_file.is_file():
                    lines = events_file.read_text(encoding="utf-8").splitlines()
                    while sent_lines < len(lines):
                        raw = lines[sent_lines].strip()
                        sent_lines += 1
                        if not raw:
                            continue
                        event_obj = json.loads(raw)
                        await websocket.send_json(event_obj)
                        if str(event_obj.get("status", "")) in _TERMINAL_EVENT_STATUSES:
                            return
                fut = active_futures.get(run_id)
                if (
                    fut is not None
                    and fut.done()
                    and (
                        not events_file.is_file()
                        or sent_lines >= len(events_file.read_text(encoding="utf-8").splitlines())
                    )
                ):
                    exc = fut.exception()
                    if exc is not None:
                        await websocket.send_json(
                            {
                                "run_id": run_id,
                                "stage": "Error",
                                "progress_pct": 100.0,
                                "log_line": str(exc),
                                "intermediate_metrics": {},
                                "status": "ERROR",
                            }
                        )
                    return
                idle_ticks += 1
                await asyncio.sleep(0.05)
        except WebSocketDisconnect:
            return

    @api.get("/api/memory/runs", response_model=list[DesignRunItemResponse])
    async def get_memory_runs() -> list[DesignRunItemResponse]:
        records = list_design_runs(db_path=_mem_path())
        return [_record_to_response(r) for r in reversed(records)]

    @api.get("/api/memory/champions", response_model=list[ChampionItemResponse])
    async def get_memory_champions() -> list[ChampionItemResponse]:
        champs = get_pareto_champions(db_path=_mem_path())
        return [
            ChampionItemResponse(
                impulse_class=c.impulse_class,
                run_id=c.run_id,
                propellant_mass_fraction=c.propellant_mass_fraction,
                specific_impulse_s=c.total_impulse_Ns
                / (max(1.0e-6, c.propellant_mass_kg) * 9.80665),
                total_impulse_Ns=c.total_impulse_Ns,
                dry_mass_kg=c.dry_mass_kg,
                propellant_mass_kg=c.propellant_mass_kg,
                step_path=str(c.step_path),
                report_path=str(c.report_path),
                promoted_at_utc=c.promoted_utc,
            )
            for c in champs.values()
        ]

    @api.get("/api/runs/{run_id}/summary")
    async def get_run_summary(run_id: str) -> dict[str, Any]:
        if ".." in run_id or "/" in run_id:
            raise HTTPException(status_code=400, detail="Invalid run_id")
        run_dir = out_root / "runs" / run_id
        summary_path = run_dir / "summary.json"
        if not summary_path.is_file():
            try:
                run_dir = _hydrate_historical_run(run_id, out_root, _mem_path(), _prop_path())
                summary_path = run_dir / "summary.json"
            except Exception as exc:
                raise HTTPException(
                    status_code=404,
                    detail=f"Run {run_id!r} not found or could not be hydrated: {exc}",
                ) from exc
        data: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8"))
        return data

    @api.post("/api/runs/{run_id}/cfd")
    async def run_nozzle_cfd_for_run(run_id: str) -> dict[str, Any]:
        if ".." in run_id or "/" in run_id:
            raise HTTPException(status_code=400, detail="Invalid run_id")
        try:
            run_dir, req, _, _, _, _ = _load_run_context(run_id, out_root, _mem_path(), _prop_path())
            prop_sol = solve_propulsion(req, db_path=_prop_path())
            if (
                req.propulsion_regime is PropulsionRegime.SOLID
                and req.nozzle_architecture is not NozzleArchitecture.TOROIDAL_AEROSPIKE
            ):
                cad_res = generate_motor_cad(prop_sol.state, output_dir=run_dir, db_path=_prop_path())
                cfd_source: Any = cad_res
            else:
                cfd_source = prop_sol
            cfd_res = run_nozzle_cfd(
                cfd_source,
                output_dir=run_dir / "cfd",
                db_path=_prop_path(),
            )
            shutil.copy2(cfd_res.mach_contour_path, run_dir / "mach_contour.png")
            with suppress(Exception):
                update_run_cfd_metrics(run_id, cfd_res, db_path=_mem_path())
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"SU2 nozzle CFD failed for {run_id!r}: {exc}",
            ) from exc

        payload = _serialize_cfd_result(run_id, cfd_res)
        summary_file = run_dir / "summary.json"
        if summary_file.is_file():
            sdata: dict[str, Any] = json.loads(summary_file.read_text(encoding="utf-8"))
            sdata["cfd"] = payload
            arts = sdata.setdefault("artifacts", {})
            if isinstance(arts, dict):
                arts["mach_contour"] = f"/api/artifacts/{run_id}/mach_contour.png"
            summary_file.write_text(json.dumps(sdata, indent=2), encoding="utf-8")
        return payload

    @api.post("/api/runs/{run_id}/flight")
    async def run_flight_for_run(
        run_id: str,
        airframe: VehicleAirframePayload | None = None,
    ) -> dict[str, Any]:
        if ".." in run_id or "/" in run_id:
            raise HTTPException(status_code=400, detail="Invalid run_id")
        try:
            run_dir, req, _, _, _, _ = _load_run_context(run_id, out_root, _mem_path(), _prop_path())
            prop_sol = solve_propulsion(req, db_path=_prop_path())
            cad_res = (
                generate_motor_cad(prop_sol.state, output_dir=run_dir, db_path=_prop_path())
                if (
                    req.propulsion_regime is PropulsionRegime.SOLID
                    and req.nozzle_architecture is not NozzleArchitecture.TOROIDAL_AEROSPIKE
                )
                else None
            )
            af_cfg = airframe.to_airframe_config() if airframe is not None else None
            flight_res = simulate_flight_mission(
                prop_sol,
                cad_result=cad_res,
                airframe=af_cfg,
                output_dir=run_dir / "mission",
                db_path=_prop_path(),
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"6-DoF flight simulation failed for {run_id!r}: {exc}",
            ) from exc

        payload = _serialize_flight_result(flight_res)
        summary_file = run_dir / "summary.json"
        if summary_file.is_file():
            sdata = json.loads(summary_file.read_text(encoding="utf-8"))
            sdata["flight"] = payload
            summary_file.write_text(json.dumps(sdata, indent=2), encoding="utf-8")
        return payload

    @api.post("/api/runs/{run_id}/fluids")
    async def run_fluids_for_run(
        run_id: str,
        payload: FluidsEvalRequest | None = None,
    ) -> dict[str, Any]:
        if ".." in run_id or "/" in run_id:
            raise HTTPException(status_code=400, detail="Invalid run_id")
        arch = (
            payload.feed_architecture
            if payload is not None
            else FeedArchitecture.GAS_GENERATOR_PUMP_FED
        )
        run_dir = out_root / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        summary_file = run_dir / "summary.json"
        p_db = _prop_path()
        m_db = _mem_path()

        base_req: DesignRequirements
        if summary_file.is_file():
            sdata: dict[str, Any] = json.loads(summary_file.read_text(encoding="utf-8"))
            req_raw = sdata.get("requirements")
            if isinstance(req_raw, dict):
                base_req = DesignRequirements.model_validate(req_raw)
            else:
                base_req = get_design_run(run_id, db_path=m_db).requirements
        else:
            run_dir = _hydrate_historical_run(run_id, out_root, m_db, p_db)
            base_req = get_design_run(run_id, db_path=m_db).requirements
            sdata = (
                json.loads(summary_file.read_text(encoding="utf-8"))
                if summary_file.is_file()
                else {}
            )

        # Ensure liquid-regime requirements for feed/turbopump sizing
        liq_cfg = (base_req.liquid_config or LiquidEngineConfig()).model_copy(
            update={"feed_architecture": arch}
        )
        liq_req = DesignRequirements(
            target_avg_thrust_N=max(2500.0, base_req.target_avg_thrust_N),
            burn_time_s=max(3.0, base_req.burn_time_s),
            max_outer_diameter_m=max(0.12, base_req.max_outer_diameter_m),
            design_chamber_pressure_Pa=base_req.design_chamber_pressure_Pa,
            safety_factor=base_req.safety_factor,
            propellant_id=base_req.propellant_id,
            casing_material_id=base_req.casing_material_id,
            nozzle_material_id=base_req.nozzle_material_id,
            theta_conv=base_req.theta_conv,
            r_fillet=base_req.r_fillet,
            propulsion_regime=PropulsionRegime.LIQUID_REGEN,
            liquid_config=liq_cfg,
        )

        sol = await asyncio.to_thread(solve_propulsion, liq_req, db_path=p_db)
        feed_analysis = await asyncio.to_thread(
            analyze_feed_network, sol, feed_architecture=arch, db_path=p_db
        )
        tp_design: TurbopumpDesign | None = None
        tp_cad: TurbopumpCADResult | None = None
        if arch is FeedArchitecture.GAS_GENERATOR_PUMP_FED:
            tp_design = await asyncio.to_thread(
                size_turbopump_gg_cycle, sol, feed_analysis=feed_analysis, db_path=p_db
            )
            tp_cad = await asyncio.to_thread(
                generate_turbopump_cad,
                tp_design.summary,
                output_dir=run_dir,
                stage="oxidizer",
            )

        feed_payload, tp_payload, tp_artifacts = _serialize_feed_and_turbopump(
            run_id, feed_analysis, tp_design, tp_cad
        )
        sdata["feed_architecture"] = arch.value
        sdata["feed_network"] = feed_payload
        sdata["turbopump"] = tp_payload
        arts = sdata.setdefault("artifacts", {})
        if isinstance(arts, dict):
            arts.update(tp_artifacts)
        summary_file.write_text(json.dumps(sdata, indent=2), encoding="utf-8")
        return {
            "feed_architecture": arch.value,
            "feed_network": feed_payload,
            "turbopump": tp_payload,
            "artifacts": arts,
        }

    @api.post("/api/daq/start", response_model=DAQStartResponse)
    async def start_daq_stream(payload: DAQStartRequest) -> DAQStartResponse:
        m_db = _mem_path()
        p_db = _prop_path()
        design_run_id = payload.design_run_id
        req: DesignRequirements
        if design_run_id:
            try:
                rec = get_design_run(design_run_id, db_path=m_db)
                req = rec.requirements
            except Exception:
                design_run_id = None
                req = DesignRequirements(
                    target_avg_thrust_N=800.0,
                    burn_time_s=2.0,
                    max_outer_diameter_m=0.075,
                    design_chamber_pressure_Pa=5.0e6,
                    safety_factor=1.5,
                    propellant_id=PropellantId.KNSO,
                    casing_material_id=MaterialId.AL_6061_T6,
                    nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
                )
        else:
            runs = list_design_runs(db_path=m_db)
            if runs:
                design_run_id = runs[-1].run_id
                req = runs[-1].requirements
            else:
                req = DesignRequirements(
                    target_avg_thrust_N=800.0,
                    burn_time_s=2.0,
                    max_outer_diameter_m=0.075,
                    design_chamber_pressure_Pa=5.0e6,
                    safety_factor=1.5,
                    propellant_id=PropellantId.KNSO,
                    casing_material_id=MaterialId.AL_6061_T6,
                    nozzle_material_id=MaterialId.ISOMOLDED_GRAPHITE,
                )

        sol_1d, envelope = await asyncio.to_thread(
            build_predicted_twin_envelope,
            req,
            design_run_id=design_run_id,
            memory_db_path=m_db,
            propellant_db_path=p_db,
            models_dir=out_root.parent / "models",
        )
        test_run_id = f"daq-{uuid.uuid4().hex[:10]}"
        twin = DigitalTwinComparator(
            test_run_id=test_run_id,
            solution=sol_1d,
            envelope=envelope,
            design_run_id=design_run_id,
            armed=payload.armed,
            memory_db_path=m_db,
            propellant_db_path=p_db,
            champions_dir=out_root / "champions",
        )

        transport: BaseDAQTransport
        if payload.transport == "serial":
            transport = SerialTransport(port=payload.serial_port, baudrate=payload.baudrate)
        elif payload.transport == "udp":
            transport = UDPTransport(host=payload.udp_host, port=payload.udp_port)
        else:
            transport = ReplaySimulatorTransport(
                csv_path=payload.replay_csv_path,
                state_or_solution=sol_1d,
                sample_rate_hz=payload.sample_rate_hz,
                time_scale=payload.time_scale,
                burn_rate_bias=payload.burn_rate_bias,
                eta_bias=payload.eta_bias,
                inject_anomaly=payload.inject_anomaly,
                db_path=p_db,
            )

        bridge = DAQStreamBridge(
            transport,
            test_run_id=test_run_id,
            design_run_id=design_run_id,
            sample_rate_hz=payload.sample_rate_hz,
            db_path=m_db,
        )
        bridge.add_listener(twin.ingest_packet)

        session: dict[str, Any] = {
            "test_run_id": test_run_id,
            "design_run_id": design_run_id,
            "bridge": bridge,
            "twin": twin,
            "started_wall_s": time.perf_counter(),
            "finished": False,
        }
        daq_sessions[test_run_id] = session
        await bridge.start()

        udp_port: int | None = None
        if isinstance(transport, UDPTransport):
            udp_port = await transport.wait_ready(timeout_s=3.0)

        async def _monitor_stream() -> None:
            try:
                await bridge.wait_finished()
                if twin.ignition_timestamp_us is not None and twin.calibration_summary is None:
                    await twin.finalize_and_calibrate()
            finally:
                session["finished"] = True

        session["monitor_task"] = asyncio.create_task(_monitor_stream())
        return DAQStartResponse(
            test_run_id=test_run_id,
            design_run_id=design_run_id,
            transport=transport.transport_kind,
            state=twin.state.value,
            ws_url=f"/ws/daq/{test_run_id}",
            sample_rate_hz=payload.sample_rate_hz,
            udp_bound_port=udp_port,
            predicted_envelope=envelope.to_dict(),
        )

    @api.post("/api/daq/arm")
    async def arm_daq_stand(payload: DAQArmRequest) -> dict[str, Any]:
        sess = daq_sessions.get(payload.test_run_id)
        if sess is None:
            raise HTTPException(
                status_code=404, detail=f"Unknown test_run_id {payload.test_run_id!r}"
            )
        twin: DigitalTwinComparator = sess["twin"]
        new_state = twin.arm() if payload.armed else twin.disarm()
        return {"test_run_id": payload.test_run_id, "state": new_state.value}

    @api.post("/api/daq/stop")
    async def stop_daq_stream(payload: DAQStopRequest) -> dict[str, Any]:
        sess = daq_sessions.get(payload.test_run_id)
        if sess is None:
            raise HTTPException(
                status_code=404, detail=f"Unknown test_run_id {payload.test_run_id!r}"
            )
        bridge: DAQStreamBridge = sess["bridge"]
        twin: DigitalTwinComparator = sess["twin"]
        mon_task = sess.get("monitor_task")
        written = await bridge.stop(state=twin.state.value)
        if isinstance(mon_task, asyncio.Task) and not mon_task.done():
            mon_task.cancel()
            with suppress(asyncio.CancelledError):
                await mon_task
        sess["finished"] = True
        cal_summary = None
        if twin.ignition_timestamp_us is not None and len(twin.frames) >= 25:
            cal_summary = await twin.finalize_and_calibrate()
        return {
            "test_run_id": payload.test_run_id,
            "state": twin.state.value,
            "packets_logged": written,
            "anomaly_count": len(twin.anomalies),
            "calibration_summary": cal_summary.to_dict() if cal_summary is not None else None,
        }

    @api.post("/api/daq/commit")
    async def commit_daq_calibration(payload: DAQCommitRequest) -> dict[str, Any]:
        sess = daq_sessions.get(payload.test_run_id)
        if sess is None:
            raise HTTPException(
                status_code=404, detail=f"Unknown test_run_id {payload.test_run_id!r}"
            )
        twin: DigitalTwinComparator = sess["twin"]
        summary = await twin.commit_to_retroactive_memory()
        return summary.to_dict()

    @api.websocket("/ws/daq/{test_run_id}")
    async def stream_daq_ws(websocket: WebSocket, test_run_id: str) -> None:
        await websocket.accept()
        sess = daq_sessions.get(test_run_id)
        if sess is None:
            await websocket.send_json({"error": f"Unknown test_run_id {test_run_id!r}"})
            await websocket.close()
            return

        twin: DigitalTwinComparator = sess["twin"]
        sent_frames = 0
        sent_anomalies = 0
        try:
            while True:
                frames = twin.frames
                new_frames = frames[sent_frames:]
                sent_frames = len(frames)

                anoms = twin.anomalies
                new_anoms = [a.to_dict() for a in anoms[sent_anomalies:]]
                sent_anomalies = len(anoms)

                # Downsample chunk for 30 FPS UI rendering (full rate already saved to SQLite WAL)
                if len(new_frames) > 24:
                    step = max(1, len(new_frames) // 24)
                    sampled = new_frames[::step]
                    if sampled[-1] is not new_frames[-1]:
                        sampled = [*sampled, new_frames[-1]]
                else:
                    sampled = new_frames

                samples_payload = [
                    {
                        "seq_no": fr.packet.seq_no,
                        "t_s": round(
                            fr.t_rel_s
                            if fr.t_rel_s is not None
                            else (
                                (fr.packet.timestamp_us - frames[0].packet.timestamp_us) * 1.0e-6
                            ),
                            4,
                        ),
                        "t_rel_s": round(fr.t_rel_s, 4) if fr.t_rel_s is not None else None,
                        "pc_bar": round(fr.packet.pc_bar, 3),
                        "load_cell_N": round(fr.packet.load_cell_N, 2),
                        "tc_throat_K": round(fr.packet.tc_throat_K, 2),
                        "tc_bulkhead_K": round(fr.packet.tc_bulkhead_K, 2),
                        "pc_pred_bar": round(fr.pc_pred_bar, 3),
                        "thrust_pred_N": round(fr.thrust_pred_N, 2),
                        "t_throat_pred_K": round(fr.t_throat_pred_K, 2),
                        "delta_Pc_bar": round(fr.delta_Pc_bar, 3),
                        "delta_F_N": round(fr.delta_F_N, 2),
                        "delta_T_K": round(fr.delta_T_K, 2),
                    }
                    for fr in sampled
                ]

                elapsed_wall = max(0.05, time.perf_counter() - float(sess["started_wall_s"]))
                cal_sum = twin.calibration_summary
                stream_done = bool(sess.get("finished")) and (
                    cal_sum is not None or twin.ignition_timestamp_us is None
                )

                await websocket.send_json(
                    {
                        "test_run_id": test_run_id,
                        "state": twin.state.value,
                        "packet_count": sent_frames,
                        "effective_hz": round(sent_frames / elapsed_wall, 1),
                        "stream_finished": stream_done,
                        "samples": samples_payload,
                        "latest": samples_payload[-1] if samples_payload else None,
                        "anomalies": new_anoms,
                        "total_anomalies": sent_anomalies,
                        "calibration_summary": (cal_sum.to_dict() if cal_sum is not None else None),
                    }
                )
                if stream_done:
                    return
                await asyncio.sleep(1.0 / 30.0)
        except WebSocketDisconnect:
            return

    @api.post("/api/picogk/voxel-kernel")
    async def run_picogk_voxel_kernel(
        payload: PicoGKVoxelKernelRequest | None = None,
    ) -> dict[str, Any]:
        req_model = payload or PicoGKVoxelKernelRequest()
        try:
            res = route_geometry_kernel(
                req_model.to_kernel_request(),
                output_root=out_root,
                db_path=_prop_path(),
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Unified kernel router failed ({req_model.kernel_mode.value}): {exc}",
            ) from exc
        return res.to_api_dict()

    @api.get("/api/monolithic/presets")
    async def get_monolithic_presets() -> dict[str, Any]:
        return {
            "presets": [AKL5_PRESET_SPEC],
            "injector_architectures": ["COAXIAL_SWIRL", "LIKE_DOUBLET", "PINTLE"],
            "port_standards": ["AN-6", "AN-8", "AN-12", "BOLTED_FLANGE"],
        }

    @api.post("/api/monolithic/synthesize")
    async def synthesize_monolithic_engine_endpoint(
        payload: MonolithicSynthesizePayload | None = None,
    ) -> dict[str, Any]:
        req_model = payload or MonolithicSynthesizePayload()
        try:
            res = synthesize_monolithic_engine(
                req_model.to_synthesis_request(),
                output_root=out_root,
                db_path=_prop_path(),
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Monolithic engine synthesis failed: {exc}",
            ) from exc
        return res.to_api_dict()

    @api.post("/api/cht/optimize")
    async def optimize_cht_channels_endpoint(
        payload: CHTOptimizePayload | None = None,
    ) -> dict[str, Any]:
        req = payload or CHTOptimizePayload()
        n = 15
        if req.x_m is not None and req.r_inner_m is not None:
            x_arr = req.x_m
            r_arr = req.r_inner_m
        else:
            s_vals = np.linspace(0.0, 1.0, n)
            x_arr = [float(-0.06 + 0.14 * s) for s in s_vals]
            r_arr = [
                float(
                    0.014 + 0.016 * ((0.55 - s) / 0.55) ** 2
                    if s < 0.55
                    else 0.014 + 0.018 * ((s - 0.55) / 0.45) ** 1.4
                )
                for s in s_vals
            ]
        try:
            res = optimize_regen_channels_cht(
                x_m=x_arr,
                r_inner_m=r_arr,
                channel_count=req.channel_count,
                initial_w_ch_m=req.initial_w_ch_m,
                initial_h_ch_m=req.initial_h_ch_m,
                initial_t_liner_m=req.initial_t_liner_m,
                initial_helix_angle_deg=req.initial_helix_angle_deg,
                liner_material=req.liner_material,
                chamber_pressure_Pa=req.chamber_pressure_Pa,
                chamber_temp_K=req.chamber_temp_K,
                c_star_m_s=req.c_star_m_s,
                gamma=req.gamma,
                film_cooling_fraction=req.film_cooling_fraction,
                mdot_coolant_kg_s=req.mdot_coolant_kg_s,
                coolant_inlet_temp_K=req.coolant_inlet_temp_K,
                coolant_inlet_pressure_Pa=req.coolant_inlet_pressure_Pa,
                coolant_id=req.coolant_id,
                nozzle_architecture=req.nozzle_architecture,
                aerospike_truncation_fraction=req.aerospike_truncation_fraction,
                base_bleed_mass_fraction=req.base_bleed_mass_fraction,
                constraints=CHTOptimizationConstraints(
                    max_wall_temp_K=req.max_wall_temp_K,
                    max_chf_ratio=req.max_chf_ratio,
                    max_pressure_drop_Pa=req.max_pressure_drop_Pa,
                ),
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Stage 42 CHT channel optimization failed: {exc}",
            ) from exc
        return res.to_api_dict()

    @api.post("/api/cycle-hardware/synthesize")
    async def synthesize_cycle_hardware_endpoint(
        payload: CycleHardwareSynthesizePayload | None = None,
    ) -> dict[str, Any]:
        req = payload or CycleHardwareSynthesizePayload()
        try:
            res = synthesize_cycle_hardware(
                CycleHardwareRequest(
                    engine_cycle=req.engine_cycle,
                    propellant_pair_id=req.propellant_pair_id,
                    of_ratio=req.of_ratio,
                    target_avg_thrust_N=req.target_avg_thrust_N,
                    design_chamber_pressure_Pa=req.design_chamber_pressure_Pa,
                    chamber_outer_radius_m=req.chamber_outer_radius_m,
                    chamber_length_m=req.chamber_length_m,
                    backend_mode=req.backend_mode,
                    voxel_size_mm=req.voxel_size_mm,
                    min_octree_cell_mm=req.min_octree_cell_mm,
                    include_hx_lattice=req.include_hx_lattice,
                    reconstruct_brep=req.reconstruct_brep,
                    export_vdb=req.export_vdb,
                    export_step=req.export_step,
                ),
                output_root=out_root,
                db_path=_prop_path(),
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Stage 43 cycle hardware synthesis failed: {exc}",
            ) from exc
        return res.to_api_dict()

    @api.post("/api/qualification-pack/export")
    async def export_complete_qualification_pack_endpoint(
        payload: QualificationPackPayload | None = None,
    ) -> dict[str, Any]:
        req_model = payload or QualificationPackPayload()
        try:
            res = build_complete_manufacturing_qualification_pack(
                req_model.to_pack_request(),
                output_root=out_root,
                db_path=_prop_path(),
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Stage 44 complete qualification pack export failed: {exc}",
            ) from exc
        return res.to_api_dict()

    @api.post("/api/vdb/inspect")
    async def inspect_uploaded_vdb(request: Request) -> dict[str, Any]:
        ctype = (request.headers.get("content-type") or "").lower()
        safe_name = Path(
            request.query_params.get("filename")
            or request.headers.get("x-filename")
            or "uploaded.vdb"
        ).name
        try:
            if "application/json" in ctype:
                body_json = await request.json()
                if isinstance(body_json, dict) and "content_b64" in body_json:
                    if body_json.get("filename"):
                        safe_name = Path(str(body_json["filename"])).name
                    data = base64.b64decode(str(body_json["content_b64"]))
                else:
                    raise ValueError("Expected JSON with 'content_b64'")
            else:
                data = await request.body()
            if not data:
                raise ValueError("Uploaded .vdb payload is empty")
            upload_dir = out_root / "vdb_uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = upload_dir / f"{uuid.uuid4().hex[:8]}_{safe_name}"
            tmp_path.write_bytes(data)
            return inspect_and_load_vdb(tmp_path, output_root=out_root)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Failed loading uploaded OpenVDB file {safe_name!r}: {exc}",
            ) from exc

    @api.post("/api/vdb/inspect-path")
    async def inspect_vdb_from_path(payload: VdbPathInspectPayload) -> dict[str, Any]:
        try:
            return inspect_and_load_vdb(payload.path, output_root=out_root)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Failed inspecting OpenVDB file {payload.path!r}: {exc}",
            ) from exc

    @api.post("/api/export/save-local")
    async def save_artifact_local_export(payload: SaveLocalExportPayload) -> dict[str, Any]:
        raw_url = payload.artifact_url.strip()
        if "http://" in raw_url or "https://" in raw_url:
            raw_url = "/" + raw_url.split("://", 1)[1].split("/", 1)[-1]
        parts = [p for p in raw_url.split("?")[0].split("/") if p]
        if len(parts) < 4 or parts[0] != "api" or parts[1] != "artifacts" or ".." in raw_url:
            raise HTTPException(status_code=400, detail=f"Invalid artifact URL: {payload.artifact_url!r}")
        run_id_seg = parts[2]
        tail = parts[3]

        if tail in ("export-pack", "manufacturing-pack"):
            src_path, default_name = _ensure_manufacturing_pack_zip(
                run_id_seg, out_root, _mem_path(), _prop_path()
            )
        elif tail == "export-cam-pack":
            src_path, default_name = _ensure_cam_slice_pack_zip(
                run_id_seg, out_root, _mem_path(), _prop_path()
            )
        else:
            default_name = Path(tail).name
            candidates = [
                out_root / "runs" / run_id_seg / default_name,
                out_root / "runs" / run_id_seg / "cfd" / default_name,
                out_root / "runs" / run_id_seg / "meshes" / default_name,
                out_root / "cad" / default_name,
                out_root / default_name,
            ]
            src_path_opt = next((p for p in candidates if p.is_file()), None)
            if src_path_opt is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Artifact {default_name!r} not found for {run_id_seg!r}",
                )
            src_path = src_path_opt

        out_name = Path(payload.filename or default_name).name
        exports_dir = out_root / "exports"
        exports_dir.mkdir(parents=True, exist_ok=True)
        dest_path = exports_dir / out_name
        shutil.copy2(src_path, dest_path)
        return {
            "saved_path": str(dest_path),
            "filename": out_name,
            "size_bytes": int(dest_path.stat().st_size),
        }

    @api.post("/api/shapekernel/monolithic-crown")
    async def generate_shapekernel_monolithic_crown(
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        opts = payload or {}
        crown_id = f"shapekernel_{uuid.uuid4().hex[:8]}"
        glb_path = out_root / "runs" / crown_id / "monolithic_crown.glb"
        try:
            res = build_monolithic_injector_crown(
                chamber_inner_radius_m=float(opts.get("chamber_inner_radius_m", 0.024)),
                wall_thickness_m=float(opts.get("wall_thickness_m", 0.0085)),
                crown_height_m=float(opts.get("crown_height_m", 0.056)),
                n_coolant_channels=int(opts.get("n_coolant_channels", 24)),
                helix_angle_deg=float(opts.get("helix_angle_deg", 22.0)),
                tpms_type=str(opts.get("tpms_type", "gyroid")),
                rib_count=int(opts.get("rib_count", 12)),
                rib_height_m=float(opts.get("rib_height_m", 0.0024)),
                voxel_size_mm=float(opts.get("voxel_size_mm", 0.85)),
                glb_path=glb_path,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"ShapeKernel MonolithicInjectorCrown build failed: {exc}",
            ) from exc
        return {
            "crown_id": crown_id,
            "glb_url": f"/api/artifacts/{crown_id}/monolithic_crown.glb",
            "enclosed_volume_cm3": round(res.enclosed_volume_cm3, 3),
            "vertex_count": res.vertex_count,
            "triangle_count": res.triangle_count,
            "overhang_area_pct": round(res.overhang_area_pct, 2),
            "min_wall_thickness_mm": round(res.min_wall_thickness_mm, 3),
            "trapped_pocket_count": res.trapped_pocket_count,
            "dfm_passed": res.dfm_passed,
            "ox_manifold_inlet_area_mm2": round(res.ox_manifold_inlet_area_mm2, 2),
            "ox_manifold_tail_area_mm2": round(res.ox_manifold_tail_area_mm2, 2),
            "fuel_manifold_inlet_area_mm2": round(res.fuel_manifold_inlet_area_mm2, 2),
            "rib_helix_angle_deg": round(res.rib_helix_angle_deg, 2),
        }

    @api.post("/api/stage38/cycle-closure-preview")
    async def preview_stage38_cycle_and_closure(payload: DesignRunRequest) -> dict[str, Any]:
        p_db = _prop_path()
        try:
            req = payload.to_design_requirements()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        closure = solve_closure_mechanics(req, db_path=p_db)
        cycle = (
            solve_engine_cycle(req, db_path=p_db)
            if req.propulsion_regime in (PropulsionRegime.LIQUID_REGEN, PropulsionRegime.HYBRID)
            else None
        )
        return {
            "closure": json.loads(closure.model_dump_json()),
            "engine_cycle": json.loads(cycle.model_dump_json()) if cycle is not None else None,
        }

    @api.post("/api/artifacts/{run_id}/export-cam-pack")
    async def export_cam_slice_pack(run_id: str) -> FileResponse:
        if ".." in run_id or "/" in run_id:
            raise HTTPException(status_code=400, detail="Invalid run_id")
        try:
            zip_path, zip_name = _ensure_cam_slice_pack_zip(
                run_id, out_root, _mem_path(), _prop_path()
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"CAM/CLI slice pack unavailable for {run_id!r}: {exc}",
            ) from exc
        return FileResponse(zip_path, media_type="application/zip", filename=zip_name)

    @api.post("/api/artifacts/{run_id}/export-pack")
    async def export_manufacturing_pack(run_id: str) -> FileResponse:
        if ".." in run_id or "/" in run_id:
            raise HTTPException(status_code=400, detail="Invalid run_id")
        try:
            zip_path, zip_name = _ensure_manufacturing_pack_zip(
                run_id, out_root, _mem_path(), _prop_path()
            )
        except Exception as exc:
            raise HTTPException(
                status_code=404,
                detail=f"Manufacturing pack unavailable for {run_id!r}: {exc}",
            ) from exc
        return FileResponse(zip_path, media_type="application/zip", filename=zip_name)

    @api.get("/api/artifacts/{run_id}/manufacturing-pack")
    async def get_manufacturing_pack(run_id: str) -> FileResponse:
        if ".." in run_id or "/" in run_id:
            raise HTTPException(status_code=400, detail="Invalid run_id")
        try:
            zip_path, zip_name = _ensure_manufacturing_pack_zip(
                run_id, out_root, _mem_path(), _prop_path()
            )
        except Exception as exc:
            raise HTTPException(
                status_code=404,
                detail=f"Manufacturing pack unavailable for {run_id!r}: {exc}",
            ) from exc
        return FileResponse(zip_path, media_type="application/zip", filename=zip_name)

    @api.get("/api/artifacts/{run_id}/{filename}")
    async def get_artifact(run_id: str, filename: str) -> FileResponse:
        safe_name = Path(filename).name
        if safe_name != filename or ".." in run_id or "/" in run_id:
            raise HTTPException(status_code=400, detail="Invalid artifact path")

        candidates = [
            out_root / "runs" / run_id / safe_name,
            out_root / "runs" / run_id / "cfd" / safe_name,
            out_root / "runs" / run_id / "meshes" / safe_name,
            out_root / "cad" / safe_name,
            out_root / safe_name,
        ]
        target = next((p for p in candidates if p.is_file()), None)
        if target is None and safe_name in (
            "assembly.glb",
            "motor_assembly.step",
            "motor_telemetry.glb",
        ):
            with suppress(Exception):
                _hydrate_historical_run(run_id, out_root, _mem_path(), _prop_path())
            target = next((p for p in candidates if p.is_file()), None)

        if target is None:
            raise HTTPException(
                status_code=404,
                detail=f"Artifact {safe_name!r} not found for run {run_id!r}",
            )

        suffix = target.suffix.lower()
        media_map = {
            ".glb": "model/gltf-binary",
            ".stl": "model/stl",
            ".vdb": "application/octet-stream",
            ".step": "application/step",
            ".dxf": "application/dxf",
            ".pdf": "application/pdf",
            ".svg": "image/svg+xml",
            ".png": "image/png",
            ".zip": "application/zip",
            ".cli": "text/plain",
            ".ngc": "text/plain",
            ".h": "text/plain",
            ".md": "text/markdown",
            ".html": "text/html",
            ".su2": "text/plain",
            ".csv": "text/csv",
            ".vtk": "application/octet-stream",
            ".json": "application/json",
        }
        return FileResponse(
            target,
            media_type=media_map.get(suffix, "application/octet-stream"),
            filename=safe_name,
        )

    return api


app = create_app()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``polecat-server``."""
    parser = argparse.ArgumentParser(description="Run the Polecat Works FastAPI sidecar.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
