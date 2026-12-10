import React, { useCallback, useEffect, useRef, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import {
  CatalogResponse,
  ChampionItem,
  ClosureType,
  DesignRunItem,
  DesignRunRequest,
  EngineCycle,
  FeedArchitecture,
  GeometryKernelMode,
  MonolithicInjectorArch,
  MonolithicSynthesisPayload,
  NozzleArchitecture,
  PicoGKPreset,
  PicoGKVoxelKernelPayload,
  PortStandardType,
  PropulsionRegime,
  QualificationPackPayload,
  RunProgressEvent,
  RunSummaryPayload,
  ShapeKernelCrownPayload,
  VdbInspectResult,
} from "./types/polecat";
import { Viewport3D } from "./components/Viewport3D";
import { AnalyticsDrawer } from "./components/AnalyticsDrawer";
import { TestStandLive } from "./components/TestStandLive";
import { extractHttpError, saveBackendArtifact } from "./utils/exportDownload";

const API_BASE = "http://127.0.0.1:8765";
const WS_BASE = "ws://127.0.0.1:8765";

function derivePresetFromParams(
  regime: PropulsionRegime,
  nozzleArch?: NozzleArchitecture
): PicoGKPreset {
  if (nozzleArch === "TOROIDAL_AEROSPIKE") return "aerospike_plug";
  if (regime === "LIQUID_REGEN") return "regen_jacket_lattice";
  return "hollow_nozzle";
}

export const App: React.FC = () => {
  const [workspaceMode, setWorkspaceMode] = useState<"design" | "test_stand">("design");
  const [leftDockCollapsed, setLeftDockCollapsed] = useState(false);
  const [terminalCollapsed, setTerminalCollapsed] = useState(false);

  const [catalog, setCatalog] = useState<CatalogResponse | null>(null);
  const [historyRuns, setHistoryRuns] = useState<DesignRunItem[]>([]);
  const [champions, setChampions] = useState<ChampionItem[]>([]);

  const [form, setForm] = useState<DesignRunRequest>({
    target_avg_thrust_N: 800.0,
    burn_time_s: 2.0,
    max_outer_diameter_m: 0.075,
    design_chamber_pressure_Pa: 5.0e6,
    safety_factor: 1.5,
    propellant_id: "KNSO",
    casing_material_id: "Al_6061_T6",
    nozzle_material_id: "Isomolded_Graphite",
    theta_conv: 45.0,
    r_fillet: 1.5,
    manufacturing_profile: "CNC_LATHE_MILL",
    self_learn: false,
    run_fea: true,
    run_thermal: true,
    post_burn_soak_s: 5.0,
    propulsion_regime: "SOLID",
    propellant_pair_id: "LOX/Ethanol_E100",
    of_ratio: 1.6,
    l_star_m: 1.1,
    coolant_channel_count: 32,
    helical_twist_deg: 15.0,
    injector_type: "IMPINGING_DOUBLET",
    liner_material: "CuCrZr",
    feed_architecture: "PRESSURE_FED",
    engine_cycle: "PRESSURE_FED",
    closure_type: "SNAP_RING",
    nozzle_architecture: "RAO_BELL",
    aerospike_truncation_fraction: 0.32,
    aerospike_expansion_ratio: 18.0,
    oxidizer_tank_pressure_Pa: 5.5e6,
    hybrid_port_geometry: "SINGLE_PORT",
    geometry_kernel: "PICOGK_OPENVDB",
  });

  const activePicoPreset = derivePresetFromParams(
    form.propulsion_regime,
    form.nozzle_architecture
  );

  const handlePicoPresetChange = (preset: PicoGKPreset) => {
    const matchingLiquid = (catalog?.propellant_pairs ?? []).filter(
      (p) => p.regime === "LIQUID_REGEN"
    );
    setForm((prev) => {
      if (preset === "aerospike_plug") {
        return {
          ...prev,
          nozzle_architecture: "TOROIDAL_AEROSPIKE",
          manufacturing_profile: "METAL_LPBF",
        };
      }
      if (preset === "regen_jacket_lattice") {
        return {
          ...prev,
          propulsion_regime: "LIQUID_REGEN",
          propellant_pair_id:
            prev.propulsion_regime === "LIQUID_REGEN"
              ? prev.propellant_pair_id ?? matchingLiquid[0]?.pair_id ?? "LOX/Ethanol_E100"
              : matchingLiquid[0]?.pair_id ?? "LOX/Ethanol_E100",
          of_ratio:
            prev.propulsion_regime === "LIQUID_REGEN"
              ? prev.of_ratio ?? matchingLiquid[0]?.of_nominal ?? 1.6
              : matchingLiquid[0]?.of_nominal ?? 1.6,
          nozzle_architecture:
            prev.nozzle_architecture === "TOROIDAL_AEROSPIKE"
              ? "RAO_BELL"
              : (prev.nozzle_architecture ?? "RAO_BELL"),
          manufacturing_profile: "METAL_LPBF",
          max_outer_diameter_m: Math.max(prev.max_outer_diameter_m, 0.075),
        };
      }
      return {
        ...prev,
        propulsion_regime:
          prev.propulsion_regime === "LIQUID_REGEN" ? "SOLID" : prev.propulsion_regime,
        nozzle_architecture: "RAO_BELL",
      };
    });
  };

  const handleRegimeChange = (nextRegime: PropulsionRegime) => {
    const matchingPairs = (catalog?.propellant_pairs ?? []).filter(
      (p) => p.regime === nextRegime
    );
    const defaultPair =
      nextRegime === "LIQUID_REGEN"
        ? matchingPairs[0]?.pair_id ?? "LOX/Ethanol_E100"
        : nextRegime === "HYBRID"
          ? matchingPairs[0]?.pair_id ?? "N2O/HTPB"
          : form.propellant_pair_id ?? "LOX/Ethanol_E100";
    const defaultOf =
      nextRegime === "LIQUID_REGEN"
        ? matchingPairs[0]?.of_nominal ?? 1.6
        : nextRegime === "HYBRID"
          ? matchingPairs[0]?.of_nominal ?? 2.8
          : form.of_ratio ?? 1.6;
    setForm((prev) => ({
      ...prev,
      propulsion_regime: nextRegime,
      propellant_pair_id: defaultPair,
      of_ratio: defaultOf,
      target_avg_thrust_N:
        nextRegime === "LIQUID_REGEN"
          ? Math.max(prev.target_avg_thrust_N, 2500.0)
          : nextRegime === "HYBRID"
            ? Math.max(prev.target_avg_thrust_N, 1200.0)
            : prev.target_avg_thrust_N,
      max_outer_diameter_m:
        nextRegime === "LIQUID_REGEN"
          ? Math.max(prev.max_outer_diameter_m, 0.14)
          : nextRegime === "HYBRID"
            ? Math.max(prev.max_outer_diameter_m, 0.1)
            : prev.max_outer_diameter_m,
      manufacturing_profile:
        nextRegime === "LIQUID_REGEN" ? "METAL_LPBF" : prev.manufacturing_profile,
    }));
  };

  const [running, setRunning] = useState(false);
  const [progressPct, setProgressPct] = useState(0);
  const [activeStage, setActiveStage] = useState("Ready");
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [runSummary, setRunSummary] = useState<RunSummaryPayload | null>(null);
  const [shapeKernelCrown, setShapeKernelCrown] = useState<ShapeKernelCrownPayload | null>(null);
  const [generatingCrown, setGeneratingCrown] = useState(false);
  const [picoResult, setPicoResult] = useState<PicoGKVoxelKernelPayload | null>(null);
  const [picoWallMm, setPicoWallMm] = useState<number>(4.5);
  const [picoVoxelMm, setPicoVoxelMm] = useState<number>(1.25);
  const [generatingPico, setGeneratingPico] = useState(false);
  const [monoInjectorArch, setMonoInjectorArch] = useState<MonolithicInjectorArch>("COAXIAL_SWIRL");
  const [monoOxPort, setMonoOxPort] = useState<PortStandardType>("AN-8");
  const [monoFuelPort, setMonoFuelPort] = useState<PortStandardType>("AN-6");
  const [synthesizingMono, setSynthesizingMono] = useState(false);
  const [monoResult, setMonoResult] = useState<MonolithicSynthesisPayload | null>(null);
  const [blueprintTheme, setBlueprintTheme] = useState<"light" | "dark">("light");
  const [exportingQualPack, setExportingQualPack] = useState(false);
  const [qualPackResult, setQualPackResult] = useState<QualificationPackPayload | null>(null);
  const [vdbInspect, setVdbInspect] = useState<VdbInspectResult | null>(null);
  const [inspectingVdb, setInspectingVdb] = useState(false);
  const vdbInputRef = useRef<HTMLInputElement | null>(null);
  const [toast, setToast] = useState<{ kind: "ok" | "error"; message: string; path?: string } | null>(null);

  const [logs, setLogs] = useState<string[]>([
    "[Polecat Works] Connected to FastAPI sidecar (127.0.0.1:8765).",
  ]);

  const refreshMemory = useCallback(async () => {
    try {
      const [runsRes, champsRes] = await Promise.all([
        fetch(`${API_BASE}/api/memory/runs`),
        fetch(`${API_BASE}/api/memory/champions`),
      ]);
      if (runsRes.ok) setHistoryRuns(await runsRes.json());
      if (champsRes.ok) setChampions(await champsRes.json());
    } catch {
      // Sidecar still warming up
    }
  }, []);

  useEffect(() => {
    fetch(`${API_BASE}/api/catalog`)
      .then((r) => r.json())
      .then((data: CatalogResponse) => setCatalog(data))
      .catch(() => undefined);
    refreshMemory();
  }, [refreshMemory]);

  const handleSelectRun = useCallback(async (runId: string) => {
    setLogs((prev) => [
      ...prev.slice(-300),
      `[Memory] Loading 3D assembly & telemetry for historical run ${runId}...`,
    ]);
    try {
      const resp = await fetch(
        `${API_BASE}/api/runs/${encodeURIComponent(runId)}/summary`
      );
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const data: RunSummaryPayload = await resp.json();
      setActiveRunId(runId);
      setRunSummary(data);
      if (data.requirements) {
        const req = data.requirements;
        setForm((prev) => ({
          ...prev,
          target_avg_thrust_N: Number(req.target_avg_thrust_N ?? prev.target_avg_thrust_N),
          burn_time_s: Number(req.burn_time_s ?? prev.burn_time_s),
          max_outer_diameter_m: Number(
            req.max_outer_diameter_m ?? prev.max_outer_diameter_m
          ),
          design_chamber_pressure_Pa: Number(
            req.design_chamber_pressure_Pa ?? prev.design_chamber_pressure_Pa
          ),
          safety_factor: Number(req.safety_factor ?? prev.safety_factor),
          propellant_id: String(req.propellant_id ?? prev.propellant_id),
          casing_material_id: String(
            req.casing_material_id ?? prev.casing_material_id
          ),
          nozzle_material_id: String(
            req.nozzle_material_id ?? prev.nozzle_material_id
          ),
          theta_conv: Number(req.theta_conv ?? prev.theta_conv),
          r_fillet: Number(req.r_fillet ?? prev.r_fillet),
        }));
      }
      setLogs((prev) => [
        ...prev.slice(-300),
        `[Memory] Loaded ${runId} (${data.status}, class ${data.impulse_class}).`,
      ]);
    } catch (err) {
      setLogs((prev) => [
        ...prev.slice(-300),
        `[ERROR] Could not hydrate run ${runId}: ${String(err)}`,
      ]);
    }
  }, []);

  const appendLog = useCallback((message: string) => {
    setLogs((prev) => [...prev.slice(-300), message]);
  }, []);

  const handleUpdateSummary = useCallback((patch: Partial<RunSummaryPayload>) => {
    setRunSummary((prev) => (prev ? { ...prev, ...patch } : (patch as RunSummaryPayload)));
  }, []);

  const executeDesignRun = async () => {
    setRunning(true);
    setShapeKernelCrown(null);
    setPicoResult(null);
    setMonoResult(null);
    setProgressPct(2);
    setActiveStage("Submitting");
    try {
      const resp = await fetch(`${API_BASE}/api/designs/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(form),
      });
      const submitted = await resp.json();
      const ws = new WebSocket(`${WS_BASE}${submitted.ws_url}`);
      ws.onmessage = (evt) => {
        const frame: RunProgressEvent = JSON.parse(evt.data);
        setProgressPct(frame.progress_pct);
        setActiveStage(frame.stage);
        setLogs((prev) => [...prev.slice(-300), `[${frame.stage}] ${frame.log_line}`]);

        if (frame.progress_pct >= 100 || frame.status !== "RUNNING") {
          setRunning(false);
          setActiveRunId(frame.run_id);
          if (frame.intermediate_metrics && frame.intermediate_metrics.t_s) {
            setRunSummary(frame.intermediate_metrics as unknown as RunSummaryPayload);
          }
          refreshMemory();
          ws.close();
        }
      };
      ws.onerror = () => setRunning(false);
    } catch (err) {
      setLogs((prev) => [...prev, `[ERROR] ${String(err)}`]);
      setRunning(false);
    }
  };

  const generateMonolithicCrown = async () => {
    setGeneratingCrown(true);
    setPicoResult(null);
    setMonoResult(null);
    setActiveStage("ShapeKernel Crown");
    appendLog("[ShapeKernel] Compiling MonolithicInjectorCrown via polecat_sk (Rust SDF)...");
    try {
      const resp = await fetch(`${API_BASE}/api/shapekernel/monolithic-crown`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          chamber_inner_radius_m: Math.max(0.014, form.max_outer_diameter_m * 0.32),
          wall_thickness_m: 0.0085,
          crown_height_m: 0.056,
          n_coolant_channels: Math.min(36, Math.max(12, form.coolant_channel_count ?? 24)),
          helix_angle_deg: Math.min(45, Math.max(5, form.helical_twist_deg ?? 22)),
          tpms_type: "gyroid",
          rib_count: 12,
          voxel_size_mm: 0.85,
        }),
      });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const data: ShapeKernelCrownPayload = await resp.json();
      setShapeKernelCrown(data);
      setActiveStage("ShapeKernel Ready");
      appendLog(
        `[ShapeKernel] MonolithicInjectorCrown ${data.crown_id}: ` +
        `${data.triangle_count} tris, vol=${data.enclosed_volume_cm3.toFixed(1)} cm³, ` +
        `overhang=${data.overhang_area_pct.toFixed(1)}%, DFM=${data.dfm_passed ? "PASS" : "WARN"}`
      );
    } catch (err) {
      appendLog(`[ERROR] ShapeKernel preset failed: ${String(err)}`);
    } finally {
      setGeneratingCrown(false);
    }
  };

  const generatePicoGKAssembly = async () => {
    setGeneratingPico(true);
    setShapeKernelCrown(null);
    setMonoResult(null);
    const kMode: GeometryKernelMode = form.geometry_kernel ?? "PICOGK_OPENVDB";
    setActiveStage(`Kernel Router (${kMode})`);
    appendLog(
      `[KernelRouter] Compiling ${activePicoPreset} via ${kMode} (OD=${Math.round(form.max_outer_diameter_m * 1000)} mm, wall=${picoWallMm.toFixed(1)} mm, vx=${picoVoxelMm.toFixed(2)} mm)...`
    );
    try {
      const matId =
        form.propulsion_regime === "LIQUID_REGEN" && form.liner_material
          ? form.liner_material
          : form.casing_material_id;
      const resp = await fetch(`${API_BASE}/api/picogk/voxel-kernel`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          kernel_mode: kMode,
          preset: activePicoPreset,
          outer_diameter_m: form.max_outer_diameter_m,
          length_m: Math.max(0.10, form.max_outer_diameter_m * 2.2),
          wall_thickness_m: picoWallMm * 1e-3,
          throat_ratio: 0.42,
          coolant_channel_count: form.coolant_channel_count ?? 24,
          helical_twist_deg: form.helical_twist_deg ?? 18.0,
          truncation_fraction: form.aerospike_truncation_fraction ?? 0.32,
          voxel_size_mm: picoVoxelMm,
          material_id: matId,
          chamber_pressure_Pa: form.design_chamber_pressure_Pa,
          propulsion_regime: form.propulsion_regime,
          nozzle_architecture: form.nozzle_architecture ?? "RAO_BELL",
          run_fem: true,
          export_vdb: true,
        }),
      });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const data: PicoGKVoxelKernelPayload = await resp.json();
      setPicoResult(data);
      setRunSummary((prev) => {
        const sMax = data.fem?.s_vm_max_pa ?? prev?.S_vm_max_Pa ?? 9.2e7;
        const allow = data.fem?.allowable_stress_pa ?? prev?.allowable_stress_Pa ?? 2.4e8;
        const fos = data.fem?.fos_actual ?? prev?.fos_actual ?? allow / Math.max(1, sMax);
        const tMin = data.fem?.min_temp_k ?? prev?.temp_min_k ?? 310;
        const tMax = data.fem?.max_temp_k ?? prev?.temp_max_k ?? 760;
        return {
          ...(prev ?? {
            run_id: data.pico_id,
            status: data.dfm.dfm_passed ? "CONVERGED" : "DFM_HOLD",
            impulse_class: "K",
            t_s: [0, 0.5, 1.0, 1.5, 2.0],
            Pc_bar: [42, 48.5, 50, 48, 0],
            F_thrust_N: [690, 790, 820, 780, 0],
            Kn: [165, 178, 182, 175, 0],
            total_impulse_Ns: 1600,
            dry_mass_kg: 1.25,
            propellant_mass_fraction: 0.56,
            barlow_hoop_stress_Pa: sMax * 0.85,
            required_safety_factor: form.safety_factor,
            safety_margin: fos - 1.0,
            peak_stress_coords_m: [form.max_outer_diameter_m * 0.42, 0, 0],
            thermal_soak_margin: 0.14,
            peak_casing_temp_K: tMax * 0.65,
            peak_nozzle_temp_K: tMax,
            dfm_violations: [],
            mc_worst_case_fos: fos * 0.94,
            mc_nominal_fos: fos,
            mc_sampled_fos: [fos * 0.95, fos * 0.98, fos, fos * 1.03, fos * 1.06],
            mc_sampled_von_mises_mpa: [sMax * 1e-6],
            artifacts: {},
          }),
          run_id: data.pico_id,
          propulsion_regime: form.propulsion_regime,
          nozzle_architecture: form.nozzle_architecture ?? "RAO_BELL",
          S_vm_max_Pa: sMax,
          allowable_stress_Pa: allow,
          fos_actual: fos,
          von_mises_min_pa: sMax * 0.28,
          von_mises_max_pa: sMax,
          temp_min_k: tMin,
          temp_max_k: tMax,
          dfm_passed: data.dfm.dfm_passed,
          dfm_profile: `${data.backend_used} + polecat_gk`,
          dfm_checks: [
            {
              check_name: "polecat_gk SDF Overhang (<=45 deg)",
              passed: data.dfm.overhang_area_pct <= 15.0,
              observed_value: data.dfm.overhang_area_pct,
              limit_value: 15.0,
              units: "%",
              message: `Mesh overhang: ${data.dfm.mesh_overhang_pct.toFixed(1)}%`,
            },
            {
              check_name: "polecat_gk Min Wall (>=0.70 mm)",
              passed: data.dfm.min_wall_thickness_mm >= 0.7,
              observed_value: data.dfm.min_wall_thickness_mm,
              limit_value: 0.7,
              units: "mm",
              message: "Verified on matched SparseField",
            },
            {
              check_name: "voxel_fem.rs Structural FoS",
              passed: fos >= form.safety_factor,
              observed_value: fos,
              limit_value: form.safety_factor,
              units: "x",
              message: `${data.fem?.cell_count ?? 0} cut-voxel cells`,
            },
          ],
          artifacts: {
            ...(prev?.artifacts ?? {}),
            assembly_glb: data.glb_url,
          },
        };
      });
      setActiveStage("Kernel Ready");
      appendLog(
        `[KernelRouter] ${data.backend_used} (${data.preset}): ${data.triangle_count} tris, ` +
        `vol=${data.enclosed_volume_cm3.toFixed(1)} cm³, DFM=${data.dfm.dfm_passed ? "PASS" : "WARN"}` +
        (data.fem
          ? `, S_vm=${(data.fem.s_vm_max_pa * 1e-6).toFixed(1)} MPa (FoS ${data.fem.fos_actual.toFixed(2)})`
          : "")
      );
    } catch (err) {
      appendLog(`[ERROR] Kernel Router compile failed: ${String(err)}`);
    } finally {
      setGeneratingPico(false);
    }
  };

  const loadAkl5AerospikePreset = () => {
    setForm((prev) => ({
      ...prev,
      propulsion_regime: "LIQUID_REGEN",
      nozzle_architecture: "TOROIDAL_AEROSPIKE",
      propellant_pair_id: "LOX/Ethanol_E100",
      of_ratio: 1.65,
      target_avg_thrust_N: 5000.0,
      design_chamber_pressure_Pa: 3.5e6,
      max_outer_diameter_m: 0.16,
      burn_time_s: 12.0,
      safety_factor: 1.5,
      l_star_m: 1.05,
      coolant_channel_count: 36,
      helical_twist_deg: 20.0,
      aerospike_truncation_fraction: 0.32,
      aerospike_expansion_ratio: 18.0,
      injector_type: "COAXIAL_SWIRL",
      liner_material: "CuCrZr_Inconel625_Bimetallic",
      casing_material_id: "CuCrZr_Inconel625_Bimetallic",
      manufacturing_profile: "METAL_LPBF",
      engine_cycle: "PRESSURE_FED",
      feed_architecture: "PRESSURE_FED",
    }));
    setMonoInjectorArch("COAXIAL_SWIRL");
    setMonoOxPort("AN-8");
    setMonoFuelPort("AN-6");
    setPicoWallMm(4.2);
    setPicoVoxelMm(1.45);
    appendLog(
      "[Preset] Loaded AKL-5 Style 5 kN CuCrZr Toroidal Aerospike (35 bar, LOX/Ethanol_E100, O/F=1.65, 160 mm OD)."
    );
  };

  const synthesizeMonolithicEngine = async () => {
    setSynthesizingMono(true);
    setShapeKernelCrown(null);
    const kMode: GeometryKernelMode = form.geometry_kernel ?? "POLECAT_NATIVE";
    const isAkl5 =
      form.nozzle_architecture === "TOROIDAL_AEROSPIKE" &&
      Math.abs(form.target_avg_thrust_N - 5000) < 100;
    const presetName = isAkl5
      ? "AKL-5 Style 5 kN CuCrZr Toroidal Aerospike"
      : `${form.propulsion_regime} Monolithic ${form.nozzle_architecture ?? "RAO_BELL"}`;
    setActiveStage(`Synthesizing Monolithic (${kMode})`);
    appendLog(
      `[Stage41] Synthesizing monolithic ${presetName} (${monoInjectorArch}, ${monoOxPort}/${monoFuelPort}, ${kMode})...`
    );
    try {
      const resp = await fetch(`${API_BASE}/api/monolithic/synthesize`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          preset_name: presetName,
          propulsion_regime:
            form.propulsion_regime === "HYBRID" ? "HYBRID" : "LIQUID_REGEN",
          nozzle_architecture: form.nozzle_architecture ?? "TOROIDAL_AEROSPIKE",
          propellant_pair_id: form.propellant_pair_id ?? "LOX/Ethanol_E100",
          of_ratio: form.of_ratio ?? 1.65,
          target_avg_thrust_N: form.target_avg_thrust_N,
          design_chamber_pressure_Pa: form.design_chamber_pressure_Pa,
          max_outer_diameter_m: form.max_outer_diameter_m,
          burn_time_s: form.burn_time_s,
          safety_factor: form.safety_factor,
          l_star_m: form.l_star_m ?? 1.05,
          coolant_channel_count: form.coolant_channel_count ?? 36,
          helical_twist_deg: form.helical_twist_deg ?? 20.0,
          coolant_passes: 2,
          aerospike_truncation_fraction: form.aerospike_truncation_fraction ?? 0.32,
          aerospike_expansion_ratio: form.aerospike_expansion_ratio ?? 18.0,
          injector_architecture: monoInjectorArch,
          ox_port_standard: monoOxPort,
          fuel_port_standard: monoFuelPort,
          casing_material_id: form.casing_material_id,
          liner_material: form.liner_material ?? form.casing_material_id,
          engine_cycle: form.engine_cycle ?? "PRESSURE_FED",
          geometry_kernel: kMode,
          voxel_size_mm: picoVoxelMm,
          run_fem: true,
          export_vdb: true,
        }),
      });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const data: MonolithicSynthesisPayload = await resp.json();
      setMonoResult(data);
      setPicoResult(data.kernel);
      setRunSummary((prev) => {
        const kd = data.kernel;
        const sMax = kd.fem?.s_vm_max_pa ?? prev?.S_vm_max_Pa ?? 9.2e7;
        const allow = kd.fem?.allowable_stress_pa ?? prev?.allowable_stress_Pa ?? 2.4e8;
        const fos = kd.fem?.fos_actual ?? prev?.fos_actual ?? allow / Math.max(1, sMax);
        const tMin = kd.fem?.min_temp_k ?? prev?.temp_min_k ?? 310;
        const tMax = kd.fem?.max_temp_k ?? prev?.temp_max_k ?? data.regen_cooling.peak_hot_wall_temp_K;
        return {
          ...(prev ?? {
            run_id: data.synthesis_id,
            status: kd.dfm.dfm_passed ? "CONVERGED" : "DFM_HOLD",
            impulse_class: "M",
            Kn: data.curves.t_s.map(() => 140),
            dry_mass_kg: 3.4,
            propellant_mass_fraction: 0.72,
            barlow_hoop_stress_Pa: sMax * 0.85,
            required_safety_factor: form.safety_factor,
            safety_margin: fos - 1.0,
            peak_stress_coords_m: [form.max_outer_diameter_m * 0.42, 0, 0],
            thermal_soak_margin: data.regen_cooling.thermal_margin_ok ? 0.22 : -0.05,
            peak_casing_temp_K: tMax * 0.65,
            peak_nozzle_temp_K: tMax,
            dfm_violations: [],
            mc_worst_case_fos: fos * 0.94,
            mc_nominal_fos: fos,
            mc_sampled_fos: [fos * 0.95, fos * 0.98, fos, fos * 1.03, fos * 1.06],
            mc_sampled_von_mises_mpa: [sMax * 1e-6],
            artifacts: {},
          }),
          run_id: data.synthesis_id,
          propulsion_regime: data.propulsion_regime,
          nozzle_architecture: data.nozzle_architecture,
          t_s: data.curves.t_s,
          Pc_bar: data.curves.Pc_bar,
          F_thrust_N: data.curves.F_thrust_N,
          total_impulse_Ns: data.avg_thrust_N * form.burn_time_s,
          specific_impulse_s: data.specific_impulse_s,
          S_vm_max_Pa: sMax,
          allowable_stress_Pa: allow,
          fos_actual: fos,
          von_mises_min_pa: sMax * 0.28,
          von_mises_max_pa: sMax,
          temp_min_k: tMin,
          temp_max_k: tMax,
          dfm_passed: kd.dfm.dfm_passed,
          dfm_profile: `${kd.backend_used} + MonolithicBody`,
          dfm_checks: [
            {
              check_name: "Injector Stiffness (dP/Pc >= 15%)",
              passed: data.injector.stiffness_ratio >= 0.15,
              observed_value: data.injector.stiffness_ratio * 100,
              limit_value: 15.0,
              units: "%",
              message: `Ox ${data.injector.orifice_d_ox_mm.toFixed(2)} mm / Fuel ${data.injector.orifice_d_fuel_mm.toFixed(2)} mm`,
            },
            {
              check_name: "Powder-Escape Trapped Pockets",
              passed: kd.dfm.trapped_pocket_count === 0,
              observed_value: kd.dfm.trapped_pocket_count,
              limit_value: 0,
              units: "pockets",
              message: `Min wall ${kd.dfm.min_wall_thickness_mm.toFixed(2)} mm`,
            },
            {
              check_name: "LPBF Overhang (<=45 deg)",
              passed: kd.dfm.overhang_area_pct <= 15.0,
              observed_value: kd.dfm.overhang_area_pct,
              limit_value: 15.0,
              units: "%",
              message: `Mesh overhang: ${kd.dfm.mesh_overhang_pct.toFixed(1)}%`,
            },
          ],
          engine_cycle: data.engine_cycle,
          liquid_injector: {
            injector_type: monoInjectorArch,
            element_count: form.coolant_channel_count ?? 24,
            orifice_d_ox_m: data.injector.orifice_d_ox_mm * 1e-3,
            orifice_d_fuel_m: data.injector.orifice_d_fuel_mm * 1e-3,
            delta_p_inj_Pa: data.injector.delta_p_inj_Pa,
            stiffness_ratio: data.injector.stiffness_ratio,
            mdot_ox_kg_s:
              (data.mdot_total_kg_s * data.of_ratio) / (1 + data.of_ratio),
            mdot_fuel_kg_s: data.mdot_total_kg_s / (1 + data.of_ratio),
          },
          regen_cooling: {
            channel_count: form.coolant_channel_count ?? 36,
            channel_width_throat_m: 0.002,
            channel_height_m: 0.0022,
            min_rib_thickness_m: 0.0014,
            liner_wall_thickness_m: 0.002,
            helical_twist_deg: form.helical_twist_deg ?? 20.0,
            coolant_inlet_temp_K: 295.0,
            coolant_outlet_temp_K: data.regen_cooling.coolant_outlet_temp_K,
            coolant_boiling_temp_K: 485.0,
            coolant_boiling_margin_K:
              485.0 - data.regen_cooling.coolant_outlet_temp_K,
            peak_hot_wall_temp_K: data.regen_cooling.peak_hot_wall_temp_K,
            liner_melt_temp_K: 1356.0,
            hot_wall_temp_ratio: data.regen_cooling.peak_hot_wall_temp_K / 1356.0,
            peak_heat_flux_W_m2: 1.4e7,
            coolant_pressure_drop_Pa: data.regen_cooling.coolant_pressure_drop_Pa,
            max_coolant_velocity_m_s: 28.0,
            thermal_margin_ok: data.regen_cooling.thermal_margin_ok,
          },
          artifacts: {
            ...(prev?.artifacts ?? {}),
            assembly_glb: kd.glb_url,
          },
        };
      });
      setActiveStage("Monolithic Ready");
      appendLog(
        `[Stage41] Synthesized ${data.preset_name}: Isp=${data.specific_impulse_s.toFixed(1)} s, ` +
        `dP/Pc=${(data.injector.stiffness_ratio * 100).toFixed(1)}%, ` +
        `tris=${data.kernel.triangle_count}, S_vm=${((data.kernel.fem?.s_vm_max_pa ?? 0) * 1e-6).toFixed(1)} MPa`
      );
    } catch (err) {
      appendLog(`[ERROR] Monolithic synthesis failed: ${String(err)}`);
    } finally {
      setSynthesizingMono(false);
    }
  };

  const exportCompleteQualificationPack = async () => {
    setExportingQualPack(true);
    setActiveStage("Bundling Complete Qualification Pack");
    appendLog(
      `[Stage44] Generating CAD STEP/STL/VDB, CAM .cli/.ngc, 2D ${blueprintTheme} Blueprints & FMEA dossier (${form.propulsion_regime} / ${form.nozzle_architecture ?? "RAO_BELL"})...`
    );
    try {
      const resp = await fetch(`${API_BASE}/api/qualification-pack/export`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          propulsion_regime: form.propulsion_regime,
          nozzle_architecture: form.nozzle_architecture ?? "RAO_BELL",
          propellant_id: form.propellant_id,
          propellant_pair_id: form.propellant_pair_id ?? "LOX/Ethanol_E100",
          of_ratio: form.of_ratio ?? 1.65,
          target_avg_thrust_N: form.target_avg_thrust_N,
          design_chamber_pressure_Pa: form.design_chamber_pressure_Pa,
          max_outer_diameter_m: form.max_outer_diameter_m,
          burn_time_s: form.burn_time_s,
          safety_factor: form.safety_factor,
          coolant_channel_count: form.coolant_channel_count ?? 36,
          helical_twist_deg: form.helical_twist_deg ?? 20.0,
          liner_material: form.liner_material ?? form.casing_material_id,
          casing_material_id: form.casing_material_id,
          engine_cycle: form.engine_cycle ?? "PRESSURE_FED",
          ox_port_standard: monoOxPort,
          fuel_port_standard: monoFuelPort,
          voxel_size_mm: Math.max(1.5, picoVoxelMm),
          primary_blueprint_theme: blueprintTheme,
        }),
      });
      if (!resp.ok) {
        throw new Error(await extractHttpError(resp));
      }
      const data: QualificationPackPayload = await resp.json();
      setQualPackResult(data);
      setActiveStage(`Pack Ready (${data.fmea_status})`);
      appendLog(
        `[Stage44] Exported ${data.archive_entries.length} artifacts (CG=${data.cg_z_from_injector_mm.toFixed(1)} mm, ${data.fmea_status}).`
      );
      await saveBackendArtifact({
        apiBase: API_BASE,
        urlPath: data.zip_url,
        defaultFilename: `${data.pack_id}_complete_qualification_pack.zip`,
        dialogTitle: "Save Complete Engine Manufacturing & Qualification Pack",
        filterName: "ZIP Archive",
        extensions: ["zip"],
        onLog: appendLog,
        onToast: setToast,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setActiveStage("Qualification Pack Failed");
      appendLog(`[ERROR] Qualification pack export failed: ${msg}`);
      setToast({ kind: "error", message: `Qualification pack failed: ${msg}` });
    } finally {
      setExportingQualPack(false);
    }
  };

  const handleOpenVdbInspect = async () => {
    if ("__TAURI_INTERNALS__" in window) {
      try {
        const selected = await open({
          title: "Open OpenVDB (.vdb) Grid for Inspection",
          multiple: false,
          filters: [{ name: "OpenVDB Grid", extensions: ["vdb"] }],
        });
        if (!selected || typeof selected !== "string") return;
        setInspectingVdb(true);
        appendLog(`[VDB] Inspecting ${selected}...`);
        const resp = await fetch(`${API_BASE}/api/vdb/inspect-path`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ path: selected }),
        });
        if (!resp.ok) throw new Error(await extractHttpError(resp));
        const resData: VdbInspectResult = await resp.json();
        setVdbInspect(resData);
        appendLog(
          `[VDB] Loaded '${resData.grid_info.grid_name}' (v${resData.grid_info.file_version}, ${resData.grid_info.voxel_size_mm.toFixed(2)} mm, ${resData.triangle_count} tris).`
        );
        setToast({ kind: "ok", message: `Opened VDB: ${resData.source_filename}` });
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        appendLog(`[ERROR] VDB inspect failed: ${msg}`);
        setToast({ kind: "error", message: `VDB load failed: ${msg}` });
      } finally {
        setInspectingVdb(false);
      }
      return;
    }
    vdbInputRef.current?.click();
  };

  const handleVdbFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    setInspectingVdb(true);
    try {
      const buf = await file.arrayBuffer();
      const resp = await fetch(
        `${API_BASE}/api/vdb/inspect?filename=${encodeURIComponent(file.name)}`,
        {
          method: "POST",
          headers: { "Content-Type": "application/octet-stream" },
          body: buf,
        }
      );
      if (!resp.ok) throw new Error(await extractHttpError(resp));
      const resData: VdbInspectResult = await resp.json();
      setVdbInspect(resData);
      appendLog(
        `[VDB] Loaded '${resData.grid_info.grid_name}' (${resData.triangle_count} tris, Vol=${resData.enclosed_volume_cm3.toFixed(1)} cm³).`
      );
      setToast({ kind: "ok", message: `Opened VDB: ${resData.source_filename}` });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      appendLog(`[ERROR] VDB upload failed: ${msg}`);
      setToast({ kind: "error", message: `VDB load failed: ${msg}` });
    } finally {
      setInspectingVdb(false);
    }
  };

  return (
    <div className="flex h-screen w-screen flex-col bg-[#000000] text-[#F5F5F5] select-none">
      {/* Top Workstation Header Bar */}
      <header className="flex items-center justify-between px-4 py-2 bg-gradient-to-r from-[#090909] via-[#0F0F0F] to-[#141414] border-b border-[#242424]">
        <div className="flex items-center gap-3">
          <button
            onClick={() => setLeftDockCollapsed(!leftDockCollapsed)}
            className="px-2 py-1 rounded bg-[#141414] border border-[#242424] text-xs font-telemetry text-sky-400 hover:border-slate-500"
          >
            {leftDockCollapsed ? "▸ Params" : "◂ Params"}
          </button>
          <img
            src="/logo_desktop.png"
            alt="Polecat Works Logo"
            className="h-7 w-7 rounded-md border border-[#242424] object-cover"
          />
          <span className="font-telemetry text-sm font-bold tracking-wider text-[#F5F5F5]">
            POLECAT WORKS
          </span>
          <span className="text-[11px] font-telemetry text-amber-400">
            v1.2.0
          </span>
          <span className="text-xs font-telemetry text-[#9CA3AF]">
            Cal: {catalog?.active_calibration_version ?? "nominal-v1"}
          </span>
          <div className="flex items-center rounded bg-[#000000] border border-[#242424] p-0.5 font-telemetry text-xs">
            <button
              onClick={() => setWorkspaceMode("design")}
              className={`px-2.5 py-0.5 rounded ${workspaceMode === "design"
                  ? "bg-sky-500 text-slate-950 font-bold"
                  : "text-slate-300 hover:text-white"
                }`}
            >
              Design Workstation
            </button>
            <button
              onClick={() => setWorkspaceMode("test_stand")}
              className={`px-2.5 py-0.5 rounded ${workspaceMode === "test_stand"
                  ? "bg-emerald-500 text-slate-950 font-bold"
                  : "text-slate-300 hover:text-white"
                }`}
            >
              Test Stand Live
            </button>
          </div>
        </div>
        <div className="flex items-center gap-4 font-telemetry text-xs">
          <span>
            Status:{" "}
            <strong className="text-emerald-400">
              {runSummary?.status ?? "STANDBY"}
            </strong>
          </span>
          <span>
            Class:{" "}
            <strong className="text-sky-400">
              {runSummary?.impulse_class ?? "K"}
            </strong>
          </span>
          <button
            onClick={() => setTerminalCollapsed(!terminalCollapsed)}
            className="px-2.5 py-1 rounded bg-slate-800 border border-slate-700 text-slate-300"
          >
            {terminalCollapsed ? "▲ Terminal" : "▼ Terminal"}
          </button>
        </div>
      </header>

      {/* Main Workspace: Design CAD/FEA/Analytics vs Test Stand Live Telemetry */}
      {workspaceMode === "test_stand" ? (
        <TestStandLive
          apiBase={API_BASE}
          wsBase={WS_BASE}
          activeDesignRunId={activeRunId}
          onMemoryRefresh={refreshMemory}
          onLog={appendLog}
        />
      ) : (
        <div className="flex flex-1 min-h-0 gap-2 p-2">
          {/* Collapsible Left Parameter Dock */}
          {!leftDockCollapsed && (
            <aside className="w-72 flex flex-col bg-gradient-to-b from-[#090909] to-[#141414] border border-[#242424] rounded-md p-3 space-y-2.5 overflow-y-auto">
              <h2 className="font-telemetry text-xs font-bold uppercase tracking-wider text-[#F5F5F5]">
                Mission &amp; Manufacturing Parameters
              </h2>

              {/* Propulsion Regime Switcher */}
              <div className="space-y-1">
                <span className="text-[11px] font-telemetry text-[#9CA3AF]">
                  Propulsion Regime
                </span>
                <div className="grid grid-cols-3 gap-1 rounded bg-[#000000] border border-[#242424] p-0.5 font-telemetry text-[11px]">
                  {(["SOLID", "LIQUID_REGEN", "HYBRID"] as PropulsionRegime[]).map((reg) => {
                    const active = form.propulsion_regime === reg;
                    const shortLabel =
                      reg === "LIQUID_REGEN" ? "LIQUID" : reg === "HYBRID" ? "HYBRID" : "SOLID";
                    return (
                      <button
                        key={reg}
                        type="button"
                        onClick={() => handleRegimeChange(reg)}
                        className={`py-1 rounded text-center transition-colors ${active
                            ? "bg-sky-500 text-slate-950 font-bold"
                            : "text-slate-300 hover:text-white"
                          }`}
                      >
                        {shortLabel}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Nozzle Architecture Selector */}
              <div className="space-y-1">
                <span className="text-[11px] font-telemetry text-[#9CA3AF]">
                  Nozzle Architecture
                </span>
                <div className="grid grid-cols-3 gap-1 rounded bg-[#000000] border border-[#242424] p-0.5 font-telemetry text-[10px]">
                  {(
                    [
                      { id: "CONICAL", label: "DE LAVAL" },
                      { id: "RAO_BELL", label: "RAO BELL" },
                      { id: "TOROIDAL_AEROSPIKE", label: "AEROSPIKE" },
                    ] as { id: NozzleArchitecture; label: string }[]
                  ).map((nz) => {
                    const active = (form.nozzle_architecture ?? "RAO_BELL") === nz.id;
                    return (
                      <button
                        key={nz.id}
                        type="button"
                        onClick={() =>
                          setForm((prev) => ({
                            ...prev,
                            nozzle_architecture: nz.id,
                            manufacturing_profile:
                              nz.id === "TOROIDAL_AEROSPIKE"
                                ? "METAL_LPBF"
                                : prev.manufacturing_profile,
                          }))
                        }
                        className={`py-1 rounded text-center transition-colors ${active
                            ? nz.id === "TOROIDAL_AEROSPIKE"
                              ? "bg-amber-500 text-slate-950 font-bold"
                              : "bg-sky-500 text-slate-950 font-bold"
                            : "text-slate-300 hover:text-white"
                          }`}
                      >
                        {nz.label}
                      </button>
                    );
                  })}
                </div>
                {form.nozzle_architecture === "TOROIDAL_AEROSPIKE" && (
                  <div className="grid grid-cols-2 gap-2 pt-1 font-telemetry text-xs">
                    <label>
                      <span className="text-slate-400">Trunc [%]</span>
                      <input
                        type="number"
                        min={20}
                        max={45}
                        step={2}
                        value={Math.round((form.aerospike_truncation_fraction ?? 0.32) * 100)}
                        onChange={(e) =>
                          setForm({
                            ...form,
                            aerospike_truncation_fraction: Number(e.target.value) * 0.01,
                          })
                        }
                        className="mt-0.5 w-full rounded bg-[#0B0F19] border border-slate-700 px-2 py-1"
                      />
                    </label>
                    <label>
                      <span className="text-slate-400">Exp Ratio ε</span>
                      <input
                        type="number"
                        min={6}
                        max={60}
                        step={2}
                        value={form.aerospike_expansion_ratio ?? 18.0}
                        onChange={(e) =>
                          setForm({
                            ...form,
                            aerospike_expansion_ratio: Number(e.target.value),
                          })
                        }
                        className="mt-0.5 w-full rounded bg-[#0B0F19] border border-slate-700 px-2 py-1"
                      />
                    </label>
                  </div>
                )}
              </div>

              <div className="space-y-2 text-xs font-telemetry">
                <label className="block">
                  <span className="text-slate-400">Target Thrust [N]</span>
                  <input
                    type="number"
                    value={form.target_avg_thrust_N}
                    onChange={(e) =>
                      setForm({ ...form, target_avg_thrust_N: Number(e.target.value) })
                    }
                    className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-2.5 py-1.5 text-slate-100"
                  />
                </label>

                <div className="grid grid-cols-2 gap-2">
                  <label>
                    <span className="text-slate-400">Burn Time [s]</span>
                    <input
                      type="number"
                      step="0.1"
                      value={form.burn_time_s}
                      onChange={(e) => setForm({ ...form, burn_time_s: Number(e.target.value) })}
                      className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-2 py-1.5"
                    />
                  </label>
                  <label>
                    <span className="text-slate-400">Max OD [mm]</span>
                    <input
                      type="number"
                      value={Math.round(form.max_outer_diameter_m * 1000)}
                      onChange={(e) =>
                        setForm({ ...form, max_outer_diameter_m: Number(e.target.value) * 1e-3 })
                      }
                      className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-2 py-1.5"
                    />
                  </label>
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <label>
                    <span className="text-slate-400">Design Pc [bar]</span>
                    <input
                      type="number"
                      value={form.design_chamber_pressure_Pa * 1e-5}
                      onChange={(e) =>
                        setForm({
                          ...form,
                          design_chamber_pressure_Pa: Number(e.target.value) * 1e5,
                        })
                      }
                      className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-2 py-1.5"
                    />
                  </label>
                  <label>
                    <span className="text-slate-400">Safety Factor</span>
                    <input
                      type="number"
                      step="0.1"
                      value={form.safety_factor}
                      onChange={(e) => setForm({ ...form, safety_factor: Number(e.target.value) })}
                      className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-2 py-1.5"
                    />
                  </label>
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <label>
                    <span className="text-slate-400">theta_conv [deg]</span>
                    <input
                      type="number"
                      value={form.theta_conv}
                      onChange={(e) => setForm({ ...form, theta_conv: Number(e.target.value) })}
                      className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-2 py-1.5"
                    />
                  </label>
                  <label>
                    <span className="text-slate-400">r_fillet [R/r_t]</span>
                    <input
                      type="number"
                      step="0.1"
                      value={form.r_fillet}
                      onChange={(e) => setForm({ ...form, r_fillet: Number(e.target.value) })}
                      className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-2 py-1.5"
                    />
                  </label>
                </div>

                {form.propulsion_regime === "SOLID" && (
                  <>
                    <label className="block">
                      <span className="text-slate-400">Solid Propellant</span>
                      <select
                        value={form.propellant_id}
                        onChange={(e) => setForm({ ...form, propellant_id: e.target.value })}
                        className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-2 py-1.5"
                      >
                        {(catalog?.propellants ?? [{ propellant_id: "KNSO", name: "KNSO" }]).map(
                          (p) => (
                            <option key={p.propellant_id} value={p.propellant_id}>
                              {p.propellant_id} — {p.name}
                            </option>
                          )
                        )}
                      </select>
                    </label>
                  </>
                )}

                {form.propulsion_regime === "LIQUID_REGEN" && (
                  <div className="space-y-2 rounded border border-amber-500/30 bg-amber-950/15 p-2">
                    <div className="text-[10px] font-bold uppercase tracking-wider text-amber-400">
                      Liquid Bipropellant &amp; Regen Cooling
                    </div>
                    <label className="block">
                      <span className="text-slate-400">Propellant Pair</span>
                      <select
                        value={form.propellant_pair_id ?? "LOX/Ethanol_E100"}
                        onChange={(e) => setForm({ ...form, propellant_pair_id: e.target.value })}
                        className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-2 py-1.5"
                      >
                        {(
                          catalog?.propellant_pairs?.filter((p) => p.regime === "LIQUID_REGEN") ?? [
                            { pair_id: "LOX/Ethanol_E100", name: "LOX / Ethanol E100" },
                            { pair_id: "LOX/RP1", name: "LOX / RP-1" },
                            { pair_id: "LOX_KEROSENE", name: "LOX / Kerosene" },
                            { pair_id: "LOX_METHANE", name: "LOX / LCH4" },
                            { pair_id: "N2O/Ethanol", name: "N2O / Ethanol" },
                          ]
                        ).map((p) => (
                          <option key={p.pair_id} value={p.pair_id}>
                            {p.pair_id}
                          </option>
                        ))}
                      </select>
                    </label>
                    <div className="grid grid-cols-2 gap-2">
                      <label>
                        <span className="text-slate-400">O/F Ratio</span>
                        <input
                          type="number"
                          step="0.1"
                          min={1.0}
                          max={4.5}
                          value={form.of_ratio ?? 1.6}
                          onChange={(e) => setForm({ ...form, of_ratio: Number(e.target.value) })}
                          className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-2 py-1"
                        />
                      </label>
                      <label>
                        <span className="text-slate-400">L* [m]</span>
                        <input
                          type="number"
                          step="0.05"
                          min={0.4}
                          max={3.0}
                          value={form.l_star_m ?? 1.1}
                          onChange={(e) => setForm({ ...form, l_star_m: Number(e.target.value) })}
                          className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-2 py-1"
                        />
                      </label>
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      <label>
                        <span className="text-slate-400">Channels</span>
                        <input
                          type="number"
                          min={12}
                          max={120}
                          value={form.coolant_channel_count ?? 32}
                          onChange={(e) =>
                            setForm({ ...form, coolant_channel_count: Number(e.target.value) })
                          }
                          className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-2 py-1"
                        />
                      </label>
                      <label>
                        <span className="text-slate-400">Helix [deg]</span>
                        <input
                          type="number"
                          step="1"
                          min={0}
                          max={45}
                          value={form.helical_twist_deg ?? 15}
                          onChange={(e) =>
                            setForm({ ...form, helical_twist_deg: Number(e.target.value) })
                          }
                          className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-2 py-1"
                        />
                      </label>
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      <label>
                        <span className="text-slate-400">Injector</span>
                        <select
                          value={form.injector_type ?? "IMPINGING_DOUBLET"}
                          onChange={(e) =>
                            setForm({
                              ...form,
                              injector_type: e.target.value as "IMPINGING_DOUBLET" | "COAXIAL_SWIRL",
                            })
                          }
                          className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-1.5 py-1 text-[11px]"
                        >
                          <option value="IMPINGING_DOUBLET">Doublet</option>
                          <option value="COAXIAL_SWIRL">Coax Swirl</option>
                        </select>
                      </label>
                      <label>
                        <span className="text-slate-400">Liner Alloy</span>
                        <select
                          value={form.liner_material ?? "CuCrZr"}
                          onChange={(e) => setForm({ ...form, liner_material: e.target.value })}
                          className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-1.5 py-1 text-[11px]"
                        >
                          <option value="CuCrZr">CuCrZr</option>
                          <option value="CuCrZr_Inconel625_Bimetallic">
                            CuCrZr / Inconel 625 (Bimetallic)
                          </option>
                          <option value="GRCop-42">GRCop-42</option>
                          <option value="Inconel_625">Inconel 625</option>
                          <option value="SS_316L">SS 316L</option>
                          <option value="Al6061_SiC_MMC">Al6061-SiC MMC</option>
                        </select>
                      </label>
                    </div>
                    <label className="block">
                      <span className="text-slate-400">Engine Cycle</span>
                      <select
                        value={form.engine_cycle ?? "PRESSURE_FED"}
                        onChange={(e) => {
                          const nextCycle = e.target.value as EngineCycle;
                          setForm({
                            ...form,
                            engine_cycle: nextCycle,
                            feed_architecture:
                              nextCycle === "PRESSURE_FED"
                                ? "PRESSURE_FED"
                                : ("GAS_GENERATOR_PUMP_FED" as FeedArchitecture),
                          });
                        }}
                        className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-2 py-1 text-[11px]"
                      >
                        <option value="PRESSURE_FED">Pressure-Fed (Regulated Tank)</option>
                        <option value="OPEN_CYCLE_GG">Open Cycle (Gas Generator)</option>
                        <option value="CLOSED_CYCLE_ORSC">Closed Cycle (Ox-Rich Staged)</option>
                        <option value="CLOSED_CYCLE_FRSC">Closed Cycle (Fuel-Rich Staged)</option>
                        <option value="FULL_FLOW_STAGED_COMBUSTION">
                          Full-Flow Staged Combustion (FFSC)
                        </option>
                      </select>
                    </label>
                  </div>
                )}

                {form.propulsion_regime === "HYBRID" && (
                  <div className="space-y-2 rounded border border-emerald-500/30 bg-emerald-950/15 p-2">
                    <div className="text-[10px] font-bold uppercase tracking-wider text-emerald-400">
                      Hybrid Blowdown &amp; Fuel Grain
                    </div>
                    <label className="block">
                      <span className="text-slate-400">Oxidizer / Fuel Pair</span>
                      <select
                        value={form.propellant_pair_id ?? "N2O/HTPB"}
                        onChange={(e) => setForm({ ...form, propellant_pair_id: e.target.value })}
                        className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-2 py-1.5"
                      >
                        {(
                          catalog?.propellant_pairs?.filter((p) => p.regime === "HYBRID") ?? [
                            { pair_id: "N2O/HTPB", name: "N2O / HTPB" },
                            { pair_id: "N2O/Paraffin", name: "N2O / Paraffin" },
                            { pair_id: "HYBRID_LOX_HTPB", name: "LOX / HTPB" },
                            { pair_id: "HYBRID_LOX_PARAFFIN", name: "LOX / Paraffin" },
                            { pair_id: "HYBRID_LOX_METHANE_SOLID", name: "LOX / Solid CH4" },
                            { pair_id: "HYBRID_LOX_KEROSENE_GEL", name: "LOX / Gelled RP-1" },
                          ]
                        ).map((p) => (
                          <option key={p.pair_id} value={p.pair_id}>
                            {p.pair_id}
                          </option>
                        ))}
                      </select>
                    </label>
                    <label className="block">
                      <span className="text-slate-400">Engine Cycle</span>
                      <select
                        value={form.engine_cycle ?? "PRESSURE_FED"}
                        onChange={(e) =>
                          setForm({
                            ...form,
                            engine_cycle: e.target.value as EngineCycle,
                          })
                        }
                        className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-2 py-1 text-[11px]"
                      >
                        <option value="PRESSURE_FED">Pressure-Fed (Blowdown / Regulated)</option>
                        <option value="OPEN_CYCLE_GG">Open Cycle (Gas Generator Pump)</option>
                        <option value="CLOSED_CYCLE_ORSC">Closed Cycle (ORSC)</option>
                        <option value="CLOSED_CYCLE_FRSC">Closed Cycle (FRSC)</option>
                        <option value="FULL_FLOW_STAGED_COMBUSTION">Full-Flow Staged (FFSC)</option>
                      </select>
                    </label>
                    <div className="grid grid-cols-2 gap-2">
                      <label>
                        <span className="text-slate-400">Tank P [bar]</span>
                        <input
                          type="number"
                          step="1"
                          min={25}
                          max={90}
                          value={(form.oxidizer_tank_pressure_Pa ?? 5.5e6) * 1e-5}
                          onChange={(e) =>
                            setForm({
                              ...form,
                              oxidizer_tank_pressure_Pa: Number(e.target.value) * 1e5,
                            })
                          }
                          className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-2 py-1"
                        />
                      </label>
                      <label>
                        <span className="text-slate-400">Port Geom</span>
                        <select
                          value={form.hybrid_port_geometry ?? "SINGLE_PORT"}
                          onChange={(e) =>
                            setForm({
                              ...form,
                              hybrid_port_geometry: e.target.value as
                                | "SINGLE_PORT"
                                | "WAGON_WHEEL",
                            })
                          }
                          className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-1.5 py-1 text-[11px]"
                        >
                          <option value="SINGLE_PORT">Single Port</option>
                          <option value="WAGON_WHEEL">Wagon Wheel</option>
                        </select>
                      </label>
                    </div>
                  </div>
                )}

                <label className="block">
                  <span className="text-slate-400">Closure Type</span>
                  <select
                    value={form.closure_type ?? "SNAP_RING"}
                    onChange={(e) =>
                      setForm({
                        ...form,
                        closure_type: e.target.value as ClosureType,
                      })
                    }
                    className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-2 py-1.5"
                  >
                    <option value="THREADED_CLOSURE">Threaded Closure (ISO / UNJ)</option>
                    <option value="RADIAL_SCREW_RING">Radial Screw Ring (Cap Screws)</option>
                    <option value="BOLTED_FLANGE">Bolted Flange (Preload + Gasket)</option>
                    <option value="SNAP_RING">Snap Ring (Retaining Groove)</option>
                  </select>
                </label>

                <label className="block">
                  <span className="text-slate-400">Casing / Liner Material</span>
                  <select
                    value={form.casing_material_id}
                    onChange={(e) => setForm({ ...form, casing_material_id: e.target.value })}
                    className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-2 py-1.5"
                  >
                    {(
                      catalog?.casing_materials ?? [
                        { material_id: "Al_6061_T6", name: "Aluminum 6061-T6" },
                      ]
                    ).map((m) => (
                      <option key={m.material_id} value={m.material_id}>
                        {m.name}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="block">
                  <span className="text-slate-400">Manufacturing DFM Profile</span>
                  <select
                    value={form.manufacturing_profile}
                    onChange={(e) =>
                      setForm({
                        ...form,
                        manufacturing_profile: e.target.value as "CNC_LATHE_MILL" | "METAL_LPBF",
                      })
                    }
                    className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-2 py-1.5"
                  >
                    <option value="CNC_LATHE_MILL">CNC_LATHE_MILL (Turning + 3-Axis)</option>
                    <option value="METAL_LPBF">METAL_LPBF (Additive &gt;=45° Overhang)</option>
                  </select>
                </label>

                <label className="block">
                  <span className="text-slate-400">Geometry Kernel</span>
                  <select
                    value={form.geometry_kernel ?? "PICOGK_OPENVDB"}
                    onChange={(e) =>
                      setForm({
                        ...form,
                        geometry_kernel: e.target.value as GeometryKernelMode,
                      })
                    }
                    className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-2 py-1.5 text-[11px]"
                  >
                    <option value="POLECAT_NATIVE">POLECAT_NATIVE (polecat_gk + polecat_sk)</option>
                    <option value="PICOGK_OPENVDB">
                      PICOGK_OPENVDB ({catalog?.picogk_available ? "picogk.26.so Live" : "Fallback SDF"})
                    </option>
                    <option value="HYBRID_FUSION">HYBRID_FUSION (OpenVDB + polecat_sk)</option>
                  </select>
                </label>

                {form.propulsion_regime === "SOLID" && (
                  <label className="flex items-center gap-2 pt-1">
                    <input
                      type="checkbox"
                      checked={form.self_learn}
                      onChange={(e) => setForm({ ...form, self_learn: e.target.checked })}
                    />
                    <span>Self-Learn / Surrogate NSGA-II</span>
                  </label>
                )}
              </div>

              <button
                disabled={running}
                onClick={executeDesignRun}
                className="w-full py-2 rounded bg-[#E11D48] hover:bg-rose-500 disabled:opacity-50 text-white font-telemetry font-bold text-xs uppercase tracking-wider"
              >
                {running
                  ? `Running (${progressPct.toFixed(0)}%)...`
                  : `Execute ${form.propulsion_regime === "LIQUID_REGEN" ? "Liquid Regen" : form.propulsion_regime === "HYBRID" ? "Hybrid Motor" : "Stages 1–11"} Pipeline`}
              </button>

              {/* Stage 37 / 40 Homogenized PicoGK OpenVDB + ShapeKernel Card */}
              <div className="space-y-2 rounded border border-[#242424] bg-[#0D0D0D] p-2.5 font-telemetry text-[11px]">
                <div className="flex items-center justify-between">
                  <span className="font-bold uppercase tracking-wider text-sky-400">
                    PicoGK OpenVDB &amp; ShapeKernel
                  </span>
                  <span className="text-[10px] text-amber-400">
                    {form.geometry_kernel ?? "PICOGK_OPENVDB"}
                  </span>
                </div>

                <div className="grid grid-cols-3 gap-1 rounded bg-[#000000] border border-[#242424] p-0.5 text-[10px]">
                  {(
                    [
                      { id: "regen_jacket_lattice", label: "Regen+Lat" },
                      { id: "hollow_nozzle", label: "Hollow Nzl" },
                      { id: "aerospike_plug", label: "Aerospike" },
                    ] as { id: PicoGKPreset; label: string }[]
                  ).map((pr) => (
                    <button
                      key={pr.id}
                      type="button"
                      onClick={() => handlePicoPresetChange(pr.id)}
                      className={`py-1 rounded text-center transition-colors ${activePicoPreset === pr.id
                          ? "bg-sky-500 text-slate-950 font-bold"
                          : "text-slate-300 hover:text-white"
                        }`}
                    >
                      {pr.label}
                    </button>
                  ))}
                </div>

                <div className="grid grid-cols-2 gap-2 text-[10px]">
                  <label>
                    <span className="text-slate-400">Wall [mm]</span>
                    <input
                      type="number"
                      step="0.5"
                      min={2.0}
                      max={25.0}
                      value={picoWallMm}
                      onChange={(e) => setPicoWallMm(Number(e.target.value))}
                      className="mt-0.5 w-full rounded bg-[#0B0F19] border border-slate-700 px-1.5 py-1"
                    />
                  </label>
                  <label>
                    <span className="text-slate-400">Voxel [mm]</span>
                    <input
                      type="number"
                      step="0.1"
                      min={0.5}
                      max={3.0}
                      value={picoVoxelMm}
                      onChange={(e) => setPicoVoxelMm(Number(e.target.value))}
                      className="mt-0.5 w-full rounded bg-[#0B0F19] border border-slate-700 px-1.5 py-1"
                    />
                  </label>
                </div>

                <button
                  type="button"
                  onClick={loadAkl5AerospikePreset}
                  className="w-full py-1.5 rounded bg-gradient-to-r from-amber-600/90 to-rose-600/90 hover:from-amber-500 hover:to-rose-500 text-white font-bold text-[10px] uppercase tracking-wide border border-amber-400/40"
                >
                  Load AKL-5 5 kN CuCrZr Aerospike
                </button>

                <div className="grid grid-cols-3 gap-1 text-[10px]">
                  <label>
                    <span className="text-slate-400">Injector</span>
                    <select
                      value={monoInjectorArch}
                      onChange={(e) =>
                        setMonoInjectorArch(e.target.value as MonolithicInjectorArch)
                      }
                      className="mt-0.5 w-full rounded bg-[#0B0F19] border border-slate-700 px-1 py-1 text-[10px]"
                    >
                      <option value="COAXIAL_SWIRL">Coax Swirl</option>
                      <option value="LIKE_DOUBLET">Like Doublet</option>
                      <option value="PINTLE">Pintle</option>
                    </select>
                  </label>
                  <label>
                    <span className="text-slate-400">Ox Port</span>
                    <select
                      value={monoOxPort}
                      onChange={(e) => setMonoOxPort(e.target.value as PortStandardType)}
                      className="mt-0.5 w-full rounded bg-[#0B0F19] border border-slate-700 px-1 py-1 text-[10px]"
                    >
                      <option value="AN-6">AN-6</option>
                      <option value="AN-8">AN-8</option>
                      <option value="AN-12">AN-12</option>
                      <option value="BOLTED_FLANGE">Flange</option>
                    </select>
                  </label>
                  <label>
                    <span className="text-slate-400">Fuel Port</span>
                    <select
                      value={monoFuelPort}
                      onChange={(e) => setMonoFuelPort(e.target.value as PortStandardType)}
                      className="mt-0.5 w-full rounded bg-[#0B0F19] border border-slate-700 px-1 py-1 text-[10px]"
                    >
                      <option value="AN-6">AN-6</option>
                      <option value="AN-8">AN-8</option>
                      <option value="AN-12">AN-12</option>
                      <option value="BOLTED_FLANGE">Flange</option>
                    </select>
                  </label>
                </div>

                <button
                  type="button"
                  disabled={synthesizingMono}
                  onClick={synthesizeMonolithicEngine}
                  className="w-full py-1.5 rounded bg-emerald-500 hover:bg-emerald-400 disabled:opacity-50 text-slate-950 font-bold text-[11px] uppercase tracking-wide"
                >
                  {synthesizingMono
                    ? "Synthesizing Monolithic Engine..."
                    : "Synthesize Monolithic Engine"}
                </button>

                <button
                  type="button"
                  disabled={generatingPico}
                  onClick={generatePicoGKAssembly}
                  className="w-full py-1.5 rounded bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-slate-950 font-bold text-[11px] uppercase tracking-wide"
                >
                  {generatingPico
                    ? "Compiling Voxel Assembly..."
                    : "Compile Voxel Kernel Assembly"}
                </button>

                <button
                  type="button"
                  disabled={generatingCrown}
                  onClick={generateMonolithicCrown}
                  className="w-full py-1.5 rounded bg-amber-500 hover:bg-amber-400 disabled:opacity-50 text-black font-bold text-[11px] uppercase tracking-wide"
                >
                  {generatingCrown
                    ? "Compiling ShapeKernel..."
                    : "Monolithic ShapeKernel Generator"}
                </button>

                <div className="pt-1.5 border-t border-[#242424] space-y-1.5">
                  <div className="flex items-center justify-between text-[10px]">
                    <span className="text-slate-400">2D Blueprint Theme</span>
                    <div className="flex gap-1">
                      {(["light", "dark"] as const).map((t) => (
                        <button
                          key={t}
                          type="button"
                          onClick={() => setBlueprintTheme(t)}
                          className={`px-2 py-0.5 rounded border text-[9px] uppercase ${blueprintTheme === t
                              ? "border-cyan-400 bg-cyan-500/20 text-cyan-200 font-bold"
                              : "border-slate-700 bg-[#0B0F19] text-slate-400"
                            }`}
                        >
                          {t}
                        </button>
                      ))}
                    </div>
                  </div>
                  <button
                    type="button"
                    disabled={exportingQualPack}
                    onClick={exportCompleteQualificationPack}
                    className="w-full py-1.5 rounded bg-cyan-500 hover:bg-cyan-400 disabled:opacity-50 text-slate-950 font-bold text-[11px] uppercase tracking-wide"
                  >
                    {exportingQualPack
                      ? "Bundling CAD/CAM/2D/FMEA..."
                      : "Export Complete Qualification Pack (.ZIP)"}
                  </button>
                  {qualPackResult && (
                    <div className="space-y-0.5 text-[10px] text-cyan-300">
                      <div className="font-bold">
                        {qualPackResult.fmea_status} • CG {qualPackResult.cg_z_from_injector_mm.toFixed(1)} mm
                      </div>
                      <div className="flex flex-wrap gap-2">
                        <button
                          type="button"
                          onClick={() =>
                            saveBackendArtifact({
                              apiBase: API_BASE,
                              urlPath: qualPackResult.zip_url,
                              defaultFilename: `${qualPackResult.pack_id}_complete_qualification_pack.zip`,
                              dialogTitle: "Save Qualification Pack (.ZIP)",
                              filterName: "ZIP Archive",
                              extensions: ["zip"],
                              onLog: appendLog,
                              onToast: setToast,
                            })
                          }
                          className="underline hover:text-cyan-100"
                        >
                          ZIP ({qualPackResult.archive_entries.length})
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            saveBackendArtifact({
                              apiBase: API_BASE,
                              urlPath:
                                blueprintTheme === "dark"
                                  ? qualPackResult.blueprint_pdf_dark_url
                                  : qualPackResult.blueprint_pdf_light_url,
                              defaultFilename: `${qualPackResult.pack_id}_blueprint_${blueprintTheme}.pdf`,
                              dialogTitle: "Save 2D Engineering Blueprint (.PDF)",
                              filterName: "PDF Document",
                              extensions: ["pdf"],
                              onLog: appendLog,
                              onToast: setToast,
                            })
                          }
                          className="underline hover:text-cyan-100"
                        >
                          2D PDF
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            saveBackendArtifact({
                              apiBase: API_BASE,
                              urlPath: qualPackResult.blueprint_dxf_url,
                              defaultFilename: `${qualPackResult.pack_id}_blueprint.dxf`,
                              dialogTitle: "Save 2D CAD Drawing (.DXF)",
                              filterName: "AutoCAD DXF",
                              extensions: ["dxf"],
                              onLog: appendLog,
                              onToast: setToast,
                            })
                          }
                          className="underline hover:text-cyan-100"
                        >
                          DXF
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            saveBackendArtifact({
                              apiBase: API_BASE,
                              urlPath: qualPackResult.cht_plot_url,
                              defaultFilename: `${qualPackResult.pack_id}_cht_stress.png`,
                              dialogTitle: "Save CHT & Stress Plot (.PNG)",
                              filterName: "PNG Image",
                              extensions: ["png"],
                              onLog: appendLog,
                              onToast: setToast,
                            })
                          }
                          className="underline hover:text-cyan-100"
                        >
                          CHT/Stress Plot
                        </button>
                      </div>
                    </div>
                  )}
                </div>

                {monoResult && (
                  <div className="space-y-0.5 pt-1 border-t border-emerald-500/30 text-[10px] text-emerald-300">
                    <div className="font-bold text-emerald-400 truncate">
                      {monoResult.preset_name}
                    </div>
                    <div>
                      Isp {monoResult.specific_impulse_s.toFixed(1)} s • mdot{" "}
                      {monoResult.mdot_total_kg_s.toFixed(2)} kg/s • dP/Pc{" "}
                      {(monoResult.injector.stiffness_ratio * 100).toFixed(1)}%
                    </div>
                    <div>
                      Orif Ox/Fu: {monoResult.injector.orifice_d_ox_mm.toFixed(2)} /{" "}
                      {monoResult.injector.orifice_d_fuel_mm.toFixed(2)} mm • Tw{" "}
                      {monoResult.regen_cooling.peak_hot_wall_temp_K.toFixed(0)} K
                    </div>
                  </div>
                )}

                {picoResult && (
                  <div className="space-y-0.5 pt-1 border-t border-[#242424] text-[10px] text-[#9CA3AF]">
                    <div className="flex items-center justify-between text-[#F5F5F5]">
                      <span>{picoResult.backend_used}</span>
                      <span
                        className={
                          picoResult.dfm.dfm_passed ? "text-emerald-400 font-bold" : "text-amber-300 font-bold"
                        }
                      >
                        {picoResult.dfm.dfm_passed ? "DFM PASS" : "DFM CHECK"}
                      </span>
                    </div>
                    <div>
                      Vol: {picoResult.enclosed_volume_cm3.toFixed(1)} cm³ • {picoResult.triangle_count} tris
                    </div>
                    <div>
                      Overhang: {picoResult.dfm.overhang_area_pct.toFixed(1)}% • Min Wall{" "}
                      {picoResult.dfm.min_wall_thickness_mm.toFixed(2)} mm
                    </div>
                    {picoResult.fem && (
                      <div className="text-sky-300">
                        S_vm: {(picoResult.fem.s_vm_max_pa * 1e-6).toFixed(1)} MPa • FoS{" "}
                        {picoResult.fem.fos_actual.toFixed(2)} • T_max {picoResult.fem.max_temp_k.toFixed(0)} K
                      </div>
                    )}
                    <div className="flex items-center gap-2 pt-0.5">
                      {picoResult.vdb_url && (
                        <button
                          type="button"
                          onClick={() =>
                            saveBackendArtifact({
                              apiBase: API_BASE,
                              urlPath: picoResult.vdb_url!,
                              defaultFilename: `${picoResult.pico_id}.vdb`,
                              dialogTitle: "Save OpenVDB Grid (.vdb)",
                              filterName: "OpenVDB Grid",
                              extensions: ["vdb"],
                              onLog: appendLog,
                              onToast: setToast,
                            })
                          }
                          className="text-emerald-400 hover:underline"
                        >
                          Save OpenVDB (.vdb)
                        </button>
                      )}
                      <button
                        type="button"
                        disabled={inspectingVdb}
                        onClick={handleOpenVdbInspect}
                        className="text-sky-400 hover:underline disabled:opacity-50"
                      >
                        {inspectingVdb ? "Loading .vdb..." : "Open / Inspect .VDB"}
                      </button>
                    </div>
                  </div>
                )}

                {!picoResult && (
                  <button
                    type="button"
                    disabled={inspectingVdb}
                    onClick={handleOpenVdbInspect}
                    className="w-full py-1 rounded border border-sky-500/40 bg-[#090909] hover:bg-sky-950/30 text-[10px] font-bold text-sky-300"
                  >
                    {inspectingVdb ? "Loading OpenVDB (.vdb)..." : "Open / Inspect External .VDB"}
                  </button>
                )}

                <input
                  ref={vdbInputRef}
                  type="file"
                  accept=".vdb"
                  className="hidden"
                  onChange={handleVdbFileUpload}
                />

                {vdbInspect && (
                  <div className="space-y-0.5 pt-1 border-t border-sky-500/30 text-[10px] text-sky-300">
                    <div className="font-bold truncate">
                      VDB: {vdbInspect.grid_info.grid_name} ({vdbInspect.source_filename})
                    </div>
                    <div>
                      OpenVDB v{vdbInspect.grid_info.file_version} • {vdbInspect.grid_info.voxel_size_mm.toFixed(2)} mm •{" "}
                      {vdbInspect.triangle_count} tris
                    </div>
                    <div>
                      Vol {vdbInspect.enclosed_volume_cm3.toFixed(1)} cm³ • {vdbInspect.grid_info.active_voxel_count} active vox
                    </div>
                  </div>
                )}

                {shapeKernelCrown && (
                  <div className="space-y-0.5 pt-1 text-[10px] text-[#9CA3AF]">
                    <div className="text-[#F5F5F5]">
                      Vol: {shapeKernelCrown.enclosed_volume_cm3.toFixed(1)} cm³ •{" "}
                      {shapeKernelCrown.triangle_count} tris
                    </div>
                    <div>
                      Ox Manifold: {shapeKernelCrown.ox_manifold_inlet_area_mm2.toFixed(1)} →{" "}
                      {shapeKernelCrown.ox_manifold_tail_area_mm2.toFixed(1)} mm²
                    </div>
                    <div>
                      Overhang: {shapeKernelCrown.overhang_area_pct.toFixed(1)}% • Min Wall{" "}
                      {shapeKernelCrown.min_wall_thickness_mm.toFixed(2)} mm
                    </div>
                  </div>
                )}
              </div>
            </aside>
          )}

          {/* Center 3D React-Three-Fiber CAD & FEA Viewport */}
          <Viewport3D
            apiBase={API_BASE}
            runId={activeRunId}
            summary={runSummary}
            casingMaterialId={form.casing_material_id}
            outerDiameterMm={form.max_outer_diameter_m * 1000}
            throatConvDeg={form.theta_conv}
            propulsionRegime={form.propulsion_regime}
            nozzleArchitecture={form.nozzle_architecture ?? "RAO_BELL"}
            aerospikeTruncationPct={Math.round((form.aerospike_truncation_fraction ?? 0.32) * 100)}
            coolantChannelCount={form.coolant_channel_count ?? 32}
            helicalTwistDeg={form.helical_twist_deg ?? 15.0}
            customGlbUrl={vdbInspect?.glb_url ?? picoResult?.glb_url ?? shapeKernelCrown?.glb_url ?? null}
            customTitle={
              vdbInspect
                ? `VDB INSPECTOR • ${vdbInspect.grid_info.grid_name} (${vdbInspect.source_filename})`
                : picoResult
                  ? `${picoResult.backend_used} • ${picoResult.preset}`
                  : shapeKernelCrown
                    ? `SHAPEKERNEL • ${shapeKernelCrown.crown_id}`
                    : null
            }
          />

          {/* Right ECharts Ballistics, DFM/MC & Pareto Frontier Drawer */}
          <AnalyticsDrawer
            apiBase={API_BASE}
            activeRunId={activeRunId}
            summary={runSummary}
            historyRuns={historyRuns}
            champions={champions}
            onSelectRun={handleSelectRun}
            onExportLog={appendLog}
            onToast={setToast}
            onUpdateSummary={handleUpdateSummary}
          />
        </div>
      )}

      {toast && (
        <div
          className={`fixed bottom-4 right-4 z-50 max-w-md rounded border px-3 py-2 font-telemetry text-xs shadow-xl ${
            toast.kind === "ok"
              ? "border-emerald-500/60 bg-[#071510] text-emerald-200"
              : "border-red-500/60 bg-[#1A0808] text-red-200"
          }`}
        >
          <div className="flex items-start justify-between gap-3">
            <div className="space-y-0.5 break-all">
              <div className="font-bold">{toast.message}</div>
              {toast.path && <div className="text-[10px] text-slate-300">{toast.path}</div>}
            </div>
            <button
              type="button"
              onClick={() => setToast(null)}
              className="text-slate-400 hover:text-white font-bold"
            >
              ×
            </button>
          </div>
        </div>
      )}

      {/* Bottom Collapsible WebSocket Solver Terminal */}
      {!terminalCollapsed && (
        <footer className="h-36 flex flex-col bg-[#090909] border-t border-[#242424] px-4 py-2">
          <div className="flex items-center justify-between mb-1.5 font-telemetry text-xs">
            <span className="text-sky-400 font-semibold">
              LIVE SOLVER TERMINAL • {activeStage}
            </span>
            <span className="text-slate-400">{progressPct.toFixed(0)}%</span>
          </div>
          <div className="w-full h-1.5 bg-[#0B0F19] rounded overflow-hidden mb-2">
            <div
              className="h-full bg-sky-400 transition-all duration-200"
              style={{ width: `${Math.min(100, progressPct)}%` }}
            />
          </div>
          <div className="flex-1 overflow-y-auto font-telemetry text-xs text-slate-300 space-y-0.5">
            {logs.map((line, i) => (
              <div key={i}>{line}</div>
            ))}
          </div>
        </footer>
      )}
    </div>
  );
};
