import React, { useCallback, useEffect, useState } from "react";
import {
  CatalogResponse,
  ChampionItem,
  DesignRunItem,
  DesignRunRequest,
  FeedArchitecture,
  NozzleArchitecture,
  PropulsionRegime,
  RunProgressEvent,
  RunSummaryPayload,
} from "./types/polecat";
import { Viewport3D } from "./components/Viewport3D";
import { AnalyticsDrawer } from "./components/AnalyticsDrawer";
import { TestStandLive } from "./components/TestStandLive";

const API_BASE = "http://127.0.0.1:8765";
const WS_BASE = "ws://127.0.0.1:8765";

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
    nozzle_architecture: "RAO_BELL",
    aerospike_truncation_fraction: 0.32,
    aerospike_expansion_ratio: 18.0,
    oxidizer_tank_pressure_Pa: 5.5e6,
    hybrid_port_geometry: "SINGLE_PORT",
  });

  const handleRegimeChange = (nextRegime: PropulsionRegime) => {
    const matchingPairs = (catalog?.propellant_pairs ?? []).filter(
      (p) => p.regime === nextRegime
    );
    const defaultPair =
      nextRegime === "LIQUID_REGEN"
        ? matchingPairs[0]?.pair_id ?? "LOX/Ethanol_E100"
        : nextRegime === "HYBRID"
          ? matchingPairs[0]?.pair_id ?? "N2O/HTPB"
          : form.propellant_pair_id;
    const defaultOf =
      nextRegime === "LIQUID_REGEN"
        ? matchingPairs[0]?.of_nominal ?? 1.6
        : nextRegime === "HYBRID"
          ? matchingPairs[0]?.of_nominal ?? 2.8
          : form.of_ratio;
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

  return (
    <div className="flex h-screen w-screen flex-col bg-[#0B0F19] text-slate-100 select-none">
      {/* Top Workstation Header Bar */}
      <header className="flex items-center justify-between px-4 py-2 bg-[#111827] border-b border-[#1E293B]">
        <div className="flex items-center gap-3">
          <button
            onClick={() => setLeftDockCollapsed(!leftDockCollapsed)}
            className="px-2 py-1 rounded bg-slate-800 border border-slate-700 text-xs font-telemetry text-sky-400"
          >
            {leftDockCollapsed ? "▸ Params" : "◂ Params"}
          </button>
          <img
            src="/polecat_works_logo.png"
            alt="Polecat Works Logo"
            className="h-7 w-7 rounded-md border border-slate-700 object-cover"
          />
          <span className="font-telemetry text-sm font-bold tracking-wider text-sky-400">
            POLECAT WORKS
          </span>
          <span className="text-[11px] font-telemetry text-slate-400">
            v1.0.1
          </span>
          <span className="text-xs font-telemetry text-slate-400">
            Cal: {catalog?.active_calibration_version ?? "nominal-v1"}
          </span>
          <div className="flex items-center rounded bg-[#0B0F19] border border-slate-700 p-0.5 font-telemetry text-xs">
            <button
              onClick={() => setWorkspaceMode("design")}
              className={`px-2.5 py-0.5 rounded ${
                workspaceMode === "design"
                  ? "bg-sky-500 text-slate-950 font-bold"
                  : "text-slate-300 hover:text-white"
              }`}
            >
              Design Workstation
            </button>
            <button
              onClick={() => setWorkspaceMode("test_stand")}
              className={`px-2.5 py-0.5 rounded ${
                workspaceMode === "test_stand"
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
          <aside className="w-72 flex flex-col bg-[#111827] border border-[#1E293B] rounded-md p-3 space-y-2.5 overflow-y-auto">
            <h2 className="font-telemetry text-xs font-bold uppercase tracking-wider text-sky-400">
              Mission &amp; Manufacturing Parameters
            </h2>

            {/* Propulsion Regime Switcher */}
            <div className="space-y-1">
              <span className="text-[11px] font-telemetry text-slate-400">
                Propulsion Regime
              </span>
              <div className="grid grid-cols-3 gap-1 rounded bg-[#0B0F19] border border-slate-700 p-0.5 font-telemetry text-[11px]">
                {(["SOLID", "LIQUID_REGEN", "HYBRID"] as PropulsionRegime[]).map((reg) => {
                  const active = form.propulsion_regime === reg;
                  const shortLabel =
                    reg === "LIQUID_REGEN" ? "LIQUID" : reg === "HYBRID" ? "HYBRID" : "SOLID";
                  return (
                    <button
                      key={reg}
                      type="button"
                      onClick={() => handleRegimeChange(reg)}
                      className={`py-1 rounded text-center transition-colors ${
                        active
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

            {/* Nozzle Topology Selector */}
            <div className="space-y-1">
              <span className="text-[11px] font-telemetry text-slate-400">
                Nozzle Topology
              </span>
              <div className="grid grid-cols-3 gap-1 rounded bg-[#0B0F19] border border-slate-700 p-0.5 font-telemetry text-[10px]">
                {(
                  [
                    { id: "CONICAL", label: "CONICAL" },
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
                      className={`py-1 rounded text-center transition-colors ${
                        active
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
                        min={1.2}
                        max={3.5}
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
                        <option value="GRCop-42">GRCop-42</option>
                        <option value="Inconel_625">Inconel 625</option>
                      </select>
                    </label>
                  </div>
                  <label className="block">
                    <span className="text-slate-400">Feed Cycle Architecture</span>
                    <select
                      value={form.feed_architecture ?? "PRESSURE_FED"}
                      onChange={(e) =>
                        setForm({
                          ...form,
                          feed_architecture: e.target.value as FeedArchitecture,
                        })
                      }
                      className="mt-1 w-full rounded bg-[#0B0F19] border border-slate-700 px-2 py-1 text-[11px]"
                    >
                      <option value="PRESSURE_FED">PRESSURE_FED (Regulated Tank)</option>
                      <option value="GAS_GENERATOR_PUMP_FED">
                        GAS_GENERATOR_PUMP_FED (Turbopump)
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
                <span className="text-slate-400">Casing Material</span>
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
              className="w-full py-2 rounded bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-slate-950 font-telemetry font-bold text-xs uppercase tracking-wider"
            >
              {running
                ? `Running (${progressPct.toFixed(0)}%)...`
                : `Execute ${form.propulsion_regime === "LIQUID_REGEN" ? "Liquid Regen" : form.propulsion_regime === "HYBRID" ? "Hybrid Motor" : "Stages 1–11"} Pipeline`}
            </button>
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
          onUpdateSummary={handleUpdateSummary}
        />
      </div>
      )}

      {/* Bottom Collapsible WebSocket Solver Terminal */}
      {!terminalCollapsed && (
        <footer className="h-36 flex flex-col bg-[#111827] border-t border-[#1E293B] px-4 py-2">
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
