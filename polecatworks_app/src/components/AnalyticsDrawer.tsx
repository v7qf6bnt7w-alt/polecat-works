import React, { useCallback, useMemo, useState } from "react";
import ReactECharts from "echarts-for-react";
import { Activity, Award, Download, Flame, Gauge, Rocket, ShieldCheck, ShieldX } from "lucide-react";
import {
  ChampionItem,
  DesignRunItem,
  FeedArchitecture,
  FeedNetworkPayload,
  FlightMissionTelemetry,
  NozzleCFDTelemetry,
  RunSummaryPayload,
  TurbopumpPayload,
  VehicleAirframeConfig,
} from "../types/polecat";
import { extractHttpError, saveBackendArtifact } from "../utils/exportDownload";

interface AnalyticsDrawerProps {
  apiBase?: string;
  activeRunId: string | null;
  summary: RunSummaryPayload | null;
  historyRuns: DesignRunItem[];
  champions: ChampionItem[];
  onSelectRun: (runId: string) => void;
  onExportManufacturingPack?: (runId: string) => void;
  onExportLog?: (message: string) => void;
  onToast?: (toast: { kind: "ok" | "error"; message: string; path?: string }) => void;
  onUpdateSummary?: (patch: Partial<RunSummaryPayload>) => void;
  exportingPack?: boolean;
  lastExportMessage?: string | null;
}

type AnalyticsTab = "ballistics" | "dfm_mc" | "pareto" | "flight_cfd" | "feed_transients";

const CALIBRATION_PALETTE = [
  "#38BDF8",
  "#22C55E",
  "#F97316",
  "#A855F7",
  "#EAB308",
  "#EC4899",
];

function computeNonDominatedPareto(
  points: { dryMass: number; impulse: number; runId: string }[]
): [number, number][] {
  const pareto = points.filter(
    (p) =>
      !points.some(
        (other) =>
          other.runId !== p.runId &&
          other.dryMass <= p.dryMass &&
          other.impulse >= p.impulse &&
          (other.dryMass < p.dryMass || other.impulse > p.impulse)
      )
  );
  return pareto
    .sort((a, b) => a.dryMass - b.dryMass)
    .map((p) => [p.dryMass, p.impulse]);
}

export const AnalyticsDrawer: React.FC<AnalyticsDrawerProps> = ({
  apiBase = "http://127.0.0.1:8765",
  activeRunId,
  summary,
  historyRuns,
  champions,
  onSelectRun,
  onExportManufacturingPack,
  onExportLog,
  onToast,
  onUpdateSummary,
  exportingPack: externalExportingPack,
  lastExportMessage: externalExportMessage,
}) => {
  const [activeTab, setActiveTab] = useState<AnalyticsTab>("ballistics");
  const [internalExporting, setInternalExporting] = useState(false);
  const [internalExportMsg, setInternalExportMsg] = useState<string | null>(null);
  const [runningCfd, setRunningCfd] = useState(false);
  const [runningFlight, setRunningFlight] = useState(false);
  const [runningFluids, setRunningFluids] = useState(false);
  const [selectedFeedArch, setSelectedFeedArch] = useState<FeedArchitecture>(
    "GAS_GENERATOR_PUMP_FED"
  );
  const [cfdStamp, setCfdStamp] = useState<number>(0);
  const [airframeCfg, setAirframeCfg] = useState<VehicleAirframeConfig>({
    airframe_mass_kg: 3.2,
    caliber_m: 0.085,
    length_m: 1.65,
    nose_length_m: 0.32,
    fin_count: 4,
    rail_length_m: 3.0,
    launch_altitude_m: 250.0,
  });

  const handleRunSu2Cfd = useCallback(async () => {
    if (!activeRunId) return;
    setRunningCfd(true);
    try {
      onExportLog?.(`[CFD] Launching SU2_CFD SST axisymmetric solve for ${activeRunId}...`);
      const resp = await fetch(`${apiBase}/api/runs/${encodeURIComponent(activeRunId)}/cfd`, {
        method: "POST",
      });
      if (!resp.ok) {
        throw new Error(await extractHttpError(resp));
      }
      const cfdData: NozzleCFDTelemetry = await resp.json();
      setCfdStamp(Date.now());
      onUpdateSummary?.({
        cfd: cfdData,
        artifacts: {
          ...(summary?.artifacts ?? {}),
          mach_contour: cfdData.mach_contour_url,
        },
      });
      onExportLog?.(
        `[CFD] ${cfdData.solver_backend ?? "SU2_CFD"} converged: Cf=${cfdData.Cf_cfd.toFixed(3)}, eta=${cfdData.eta_nozzle_cfd.toFixed(3)}, sep=${String(cfdData.flow_separation_detected)}`
      );
    } catch (err) {
      onExportLog?.(`[ERROR] SU2 CFD failed: ${String(err)}`);
      onToast?.({ kind: "error", message: `Nozzle CFD failed: ${String(err)}` });
    } finally {
      setRunningCfd(false);
    }
  }, [activeRunId, apiBase, onExportLog, onToast, onUpdateSummary, summary]);

  const handleRunRocketPyFlight = useCallback(async () => {
    if (!activeRunId) return;
    setRunningFlight(true);
    try {
      onExportLog?.(`[Mission] Running 6-DoF flight simulation for ${activeRunId}...`);
      const resp = await fetch(
        `${apiBase}/api/runs/${encodeURIComponent(activeRunId)}/flight`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(airframeCfg),
        }
      );
      if (!resp.ok) {
        throw new Error(await extractHttpError(resp));
      }
      const flightData: FlightMissionTelemetry = await resp.json();
      onUpdateSummary?.({ flight: flightData });
      onExportLog?.(
        `[Mission] (${flightData.solver_backend ?? "6DoF"}) Apogee=${flightData.apogee_m.toFixed(0)} m, MaxMach=${flightData.max_mach.toFixed(2)}, MaxG=${(flightData.max_g ?? 0).toFixed(1)} g, V_rail=${flightData.rail_exit_velocity_m_s.toFixed(1)} m/s`
      );
    } catch (err) {
      onExportLog?.(`[ERROR] 6-DoF flight failed: ${String(err)}`);
      onToast?.({ kind: "error", message: `6-DoF flight failed: ${String(err)}` });
    } finally {
      setRunningFlight(false);
    }
  }, [activeRunId, airframeCfg, apiBase, onExportLog, onToast, onUpdateSummary]);

  const handleRunFluidsEval = useCallback(async () => {
    if (!activeRunId) return;
    setRunningFluids(true);
    try {
      onExportLog?.(
        `[Fluids] Solving ${selectedFeedArch} network, 50 ms MOC surge & turbopump CAD for ${activeRunId}...`
      );
      const resp = await fetch(
        `${apiBase}/api/runs/${encodeURIComponent(activeRunId)}/fluids`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ feed_architecture: selectedFeedArch }),
        }
      );
      if (!resp.ok) {
        throw new Error(await extractHttpError(resp));
      }
      const data: {
        feed_architecture: FeedArchitecture;
        feed_network: FeedNetworkPayload;
        turbopump: TurbopumpPayload | null;
        artifacts: Record<string, string>;
      } = await resp.json();
      onUpdateSummary?.({
        feed_architecture: data.feed_architecture,
        feed_network: data.feed_network,
        turbopump: data.turbopump,
        artifacts: {
          ...(summary?.artifacts ?? {}),
          ...data.artifacts,
        },
      });
      onExportLog?.(
        `[Fluids] ${data.feed_architecture}: P_ox_tank=${(data.feed_network.oxidizer_line.required_tank_pressure_Pa * 1e-5).toFixed(1)} bar, P_surge=${(data.feed_network.oxidizer_line.peak_surge_pressure_Pa * 1e-5).toFixed(1)} bar.`
      );
    } catch (err) {
      onExportLog?.(`[ERROR] Feed/turbopump solve failed: ${String(err)}`);
      onToast?.({ kind: "error", message: `Fluids solve failed: ${String(err)}` });
    } finally {
      setRunningFluids(false);
    }
  }, [activeRunId, apiBase, onExportLog, onToast, onUpdateSummary, selectedFeedArch, summary]);

  const isExporting = externalExportingPack ?? internalExporting;
  const displayedExportMsg = internalExportMsg ?? externalExportMessage ?? null;

  const handleExportPack = useCallback(async () => {
    if (!activeRunId) return;
    if (onExportManufacturingPack) {
      onExportManufacturingPack(activeRunId);
      return;
    }

    setInternalExporting(true);
    setInternalExportMsg(null);
    const saved = await saveBackendArtifact({
      apiBase,
      urlPath: `/api/artifacts/${encodeURIComponent(activeRunId)}/export-pack`,
      defaultFilename: `polecat_${activeRunId}_manufacturing_pack.zip`,
      dialogTitle: "Export Polecat Works CAD STEP, DXF, NGC, CLI & Specs Bundle",
      filterName: "ZIP Archive",
      extensions: ["zip"],
      method: "POST",
      onLog: onExportLog,
      onToast,
    });
    if (saved) {
      setInternalExportMsg(`Saved: ${saved}`);
    } else {
      setInternalExportMsg("Export failed (see console / toast)");
    }
    setInternalExporting(false);
  }, [activeRunId, apiBase, onExportLog, onExportManufacturingPack, onToast]);

  const handleExportCamPack = useCallback(async () => {
    if (!activeRunId) return;
    setInternalExporting(true);
    setInternalExportMsg(null);
    const saved = await saveBackendArtifact({
      apiBase,
      urlPath: `/api/artifacts/${encodeURIComponent(activeRunId)}/export-cam-pack`,
      defaultFilename: `polecat_${activeRunId}_cam_slice_pack.zip`,
      dialogTitle: "Export G-Code (.ngc) & LPBF Slice (.cli) Pack",
      filterName: "ZIP Archive",
      extensions: ["zip"],
      method: "POST",
      onLog: onExportLog,
      onToast,
    });
    if (saved) {
      setInternalExportMsg(`CAM Saved: ${saved}`);
    }
    setInternalExporting(false);
  }, [activeRunId, apiBase, onExportLog, onToast]);

  // 1. Synchronized Dual/Triple-Axis Ballistics ECharts Option: Pc(t) bar, Thrust(t) N, Kn(t)
  const ballisticsOption = useMemo(() => {
    const t = summary?.t_s ?? [0, 0.25, 0.5, 1.0, 1.5, 2.0];
    const pcBar = summary?.Pc_bar ?? [42.0, 48.5, 50.2, 49.4, 47.8, 0.0];
    const thrust = summary?.F_thrust_N ?? [690, 790, 820, 808, 780, 0];
    const kn = summary?.Kn ?? [165, 178, 182, 180, 175, 0];

    return {
      backgroundColor: "#000000",
      animation: false,
      grid: { left: 48, right: 86, top: 38, bottom: 32 },
      tooltip: {
        trigger: "axis",
        axisPointer: {
          type: "cross",
          lineStyle: { color: "#64748B", width: 1, type: "dashed" },
          crossStyle: { color: "#64748B" },
        },
        backgroundColor: "#090909",
        borderColor: "#334155",
        textStyle: { color: "#F8FAFC", fontFamily: "JetBrains Mono", fontSize: 11 },
      },
      legend: {
        top: 4,
        textStyle: { color: "#CBD5E1", fontFamily: "JetBrains Mono", fontSize: 10 },
      },
      xAxis: {
        type: "category",
        data: t.map((v) => v.toFixed(2)),
        name: "t [s]",
        axisLine: { lineStyle: { color: "#334155" } },
        axisLabel: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 10 },
      },
      yAxis: [
        {
          type: "value",
          name: "Pc [bar]",
          position: "left",
          axisLine: { lineStyle: { color: "#38BDF8" } },
          axisLabel: { color: "#38BDF8", fontFamily: "JetBrains Mono", fontSize: 10 },
          splitLine: { lineStyle: { color: "#242424" } },
        },
        {
          type: "value",
          name: "Thrust [N]",
          position: "right",
          axisLine: { lineStyle: { color: "#F97316" } },
          axisLabel: { color: "#F97316", fontFamily: "JetBrains Mono", fontSize: 10 },
          splitLine: { show: false },
        },
        {
          type: "value",
          name: "Kn",
          position: "right",
          offset: 46,
          axisLine: { lineStyle: { color: "#A855F7" } },
          axisLabel: { color: "#A855F7", fontFamily: "JetBrains Mono", fontSize: 10 },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: "Pc [bar]",
          type: "line",
          yAxisIndex: 0,
          smooth: true,
          showSymbol: false,
          lineStyle: { width: 2.2, color: "#38BDF8" },
          areaStyle: { color: "rgba(56, 189, 248, 0.12)" },
          data: pcBar,
        },
        {
          name: "Thrust [N]",
          type: "line",
          yAxisIndex: 1,
          smooth: true,
          showSymbol: false,
          lineStyle: { width: 2.2, color: "#F97316" },
          data: thrust,
        },
        {
          name: "Kn [-]",
          type: "line",
          yAxisIndex: 2,
          smooth: true,
          showSymbol: false,
          lineStyle: { width: 1.6, type: "dashed", color: "#A855F7" },
          data: kn,
        },
      ],
    };
  }, [summary]);

  // 2. 200-Sample Monte Carlo Tolerance Distribution Histogram ECharts Option
  const mcHistogramOption = useMemo(() => {
    const reqFos = summary?.required_safety_factor ?? 1.5;
    const samples =
      summary?.mc_sampled_fos && summary.mc_sampled_fos.length > 0
        ? summary.mc_sampled_fos
        : Array.from({ length: 200 }, (_, i) => 1.62 + 0.14 * Math.sin(i * 0.37));
    const minV = Math.min(...samples);
    const maxV = Math.max(...samples);
    const bins = 16;
    const step = Math.max(0.01, (maxV - minV) / bins);
    const counts = new Array<number>(bins).fill(0);
    const labels: string[] = [];

    for (let b = 0; b < bins; b += 1) {
      labels.push((minV + (b + 0.5) * step).toFixed(2));
    }
    for (const val of samples) {
      const idx = Math.min(bins - 1, Math.max(0, Math.floor((val - minV) / step)));
      counts[idx] = (counts[idx] ?? 0) + 1;
    }

    return {
      backgroundColor: "#000000",
      animation: false,
      grid: { left: 38, right: 18, top: 28, bottom: 28 },
      tooltip: {
        trigger: "axis",
        backgroundColor: "#090909",
        borderColor: "#334155",
        textStyle: { color: "#F8FAFC", fontFamily: "JetBrains Mono", fontSize: 10 },
      },
      xAxis: {
        type: "category",
        data: labels,
        axisLabel: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 9 },
        axisLine: { lineStyle: { color: "#334155" } },
      },
      yAxis: {
        type: "value",
        name: "Count",
        axisLabel: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 9 },
        splitLine: { lineStyle: { color: "#242424" } },
      },
      series: [
        {
          name: "200-Sample +/-0.05 mm MC FoS",
          type: "bar",
          data: counts.map((c, idx) => ({
            value: c,
            itemStyle: {
              color: Number(labels[idx]) >= reqFos ? "#38BDF8" : "#EF4444",
            },
          })),
        },
      ],
    };
  }, [summary]);

  // 3. Retroactive Lineage & Pareto Frontier Scatter Plot (Dry Mass vs Total Impulse)
  const paretoOption = useMemo(() => {
    const byCalibration = new Map<
      string,
      { value: [number, number, string, string]; itemStyle?: { borderColor: string; borderWidth: number } }[]
    >();
    const allPts: { dryMass: number; impulse: number; runId: string }[] = [];

    for (const r of historyRuns) {
      const dry = Number(r.solved_metrics.dry_mass_kg ?? 0);
      const imp = Number(r.solved_metrics.total_impulse_Ns ?? 0);
      if (dry <= 0 || imp <= 0) continue;
      allPts.push({ dryMass: dry, impulse: imp, runId: r.run_id });
      const cal = r.calibration_version || "nominal-v1";
      const list = byCalibration.get(cal) ?? [];
      list.push(
        r.run_id === activeRunId
          ? {
              value: [dry, imp, r.run_id, r.status],
              itemStyle: { borderColor: "#FFFFFF", borderWidth: 2 },
            }
          : { value: [dry, imp, r.run_id, r.status] }
      );
      byCalibration.set(cal, list);
    }

    const frontier = computeNonDominatedPareto(allPts);
    const seriesList: Record<string, unknown>[] = Array.from(
      byCalibration.entries()
    ).map(([cal, pts], idx) => ({
      name: cal,
      type: "scatter",
      symbolSize: 10,
      color: CALIBRATION_PALETTE[idx % CALIBRATION_PALETTE.length],
      data: pts,
    }));

    if (frontier.length >= 2) {
      seriesList.push({
        name: "Pareto Frontier",
        type: "line",
        data: frontier,
        lineStyle: { color: "#FACC15", width: 2, type: "dashed" },
        showSymbol: false,
      });
    }

    if (champions.length > 0) {
      seriesList.push({
        name: "Class Champions",
        type: "scatter",
        symbol: "diamond",
        symbolSize: 14,
        itemStyle: { color: "#FACC15" },
        data: champions.map((c) => [
          c.dry_mass_kg,
          c.total_impulse_Ns,
          c.run_id,
          `Class ${c.impulse_class}`,
        ]),
      });
    }

    return {
      backgroundColor: "#000000",
      animation: false,
      grid: { left: 48, right: 20, top: 34, bottom: 34 },
      tooltip: {
        trigger: "item",
        backgroundColor: "#090909",
        borderColor: "#334155",
        textStyle: { color: "#F8FAFC", fontFamily: "JetBrains Mono", fontSize: 10 },
        formatter: (params: { value?: [number, number, string?, string?] }) => {
          const v = params.value;
          if (!v) return "";
          return `<b>${v[2] ?? "Pareto"}</b><br/>Dry Mass: ${v[0].toFixed(3)} kg<br/>Impulse: ${v[1].toFixed(1)} N·s<br/>${v[3] ?? ""}`;
        },
      },
      legend: {
        top: 2,
        textStyle: { color: "#CBD5E1", fontFamily: "JetBrains Mono", fontSize: 10 },
      },
      xAxis: {
        type: "value",
        name: "Dry Mass [kg]",
        axisLabel: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 10 },
        splitLine: { lineStyle: { color: "#242424" } },
      },
      yAxis: {
        type: "value",
        name: "Impulse [N·s]",
        axisLabel: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 10 },
        splitLine: { lineStyle: { color: "#242424" } },
      },
      series: seriesList,
    };
  }, [historyRuns, champions, activeRunId]);

  const flightChartOption = useMemo(() => {
    const fl = summary?.flight;
    const t = fl?.t_s ?? [0, 2, 6, 12, 18, 24];
    const alt = fl?.altitude_m ?? [0, 320, 1180, 2050, 2440, 2483];
    const vel = fl?.velocity_m_s ?? [0, 310, 245, 130, 42, 0];
    const acc = fl?.acceleration_m_s2 ?? [140, 110, -28, -14, -10, -9.8];

    return {
      backgroundColor: "#000000",
      animation: false,
      grid: { left: 46, right: 86, top: 34, bottom: 30 },
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "cross" },
        backgroundColor: "#090909",
        borderColor: "#334155",
        textStyle: { color: "#F8FAFC", fontFamily: "JetBrains Mono", fontSize: 10 },
      },
      legend: {
        top: 2,
        textStyle: { color: "#CBD5E1", fontFamily: "JetBrains Mono", fontSize: 9 },
      },
      xAxis: {
        type: "category",
        data: t.map((v) => v.toFixed(1)),
        name: "t [s]",
        axisLabel: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 9 },
      },
      yAxis: [
        {
          type: "value",
          name: "Alt [m]",
          axisLabel: { color: "#38BDF8", fontFamily: "JetBrains Mono", fontSize: 9 },
          splitLine: { lineStyle: { color: "#242424" } },
        },
        {
          type: "value",
          name: "Vel [m/s]",
          position: "right",
          axisLabel: { color: "#22C55E", fontFamily: "JetBrains Mono", fontSize: 9 },
          splitLine: { show: false },
        },
        {
          type: "value",
          name: "Acc [m/s²]",
          position: "right",
          offset: 46,
          axisLabel: { color: "#F97316", fontFamily: "JetBrains Mono", fontSize: 9 },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: "Altitude [m]",
          type: "line",
          yAxisIndex: 0,
          smooth: true,
          showSymbol: false,
          lineStyle: { width: 2.0, color: "#38BDF8" },
          data: alt,
        },
        {
          name: "Velocity [m/s]",
          type: "line",
          yAxisIndex: 1,
          smooth: true,
          showSymbol: false,
          lineStyle: { width: 1.8, color: "#22C55E" },
          data: vel,
        },
        {
          name: "Accel [m/s²]",
          type: "line",
          yAxisIndex: 2,
          smooth: true,
          showSymbol: false,
          lineStyle: { width: 1.4, type: "dashed", color: "#F97316" },
          data: acc,
        },
      ],
    };
  }, [summary]);

  const feedCascadeOption = useMemo(() => {
    const oxC = summary?.feed_network?.oxidizer_cascade ?? [
      { label: "Tank Ullage", pressure_bar: 66.8 },
      { label: "Main Valve", pressure_bar: 65.4 },
      { label: "Cavitating Venturi", pressure_bar: 64.0 },
      { label: "Injector Manifold", pressure_bar: 57.6 },
      { label: "Chamber Pc", pressure_bar: 49.5 },
    ];
    const fuC = summary?.feed_network?.fuel_cascade ?? [];
    const labels = (fuC.length > oxC.length ? fuC : oxC).map((x) => x.label);
    const oxMap = new Map(oxC.map((x) => [x.label, x.pressure_bar]));
    const fuMap = new Map(fuC.map((x) => [x.label, x.pressure_bar]));

    return {
      backgroundColor: "#000000",
      animation: false,
      grid: { left: 44, right: 16, top: 30, bottom: 44 },
      tooltip: {
        trigger: "axis",
        backgroundColor: "#090909",
        borderColor: "#334155",
        textStyle: { color: "#F8FAFC", fontFamily: "JetBrains Mono", fontSize: 10 },
      },
      legend: {
        top: 2,
        textStyle: { color: "#CBD5E1", fontFamily: "JetBrains Mono", fontSize: 10 },
      },
      xAxis: {
        type: "category",
        data: labels,
        axisLabel: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 8, rotate: 22 },
        axisLine: { lineStyle: { color: "#334155" } },
      },
      yAxis: {
        type: "value",
        name: "bar",
        axisLabel: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 9 },
        splitLine: { lineStyle: { color: "#242424" } },
      },
      series: [
        {
          name: "Oxidizer [bar]",
          type: "bar",
          data: labels.map((l) => oxMap.get(l) ?? null),
          itemStyle: { color: "#38BDF8" },
        },
        ...(fuC.length > 0
          ? [
              {
                name: "Fuel [bar]",
                type: "bar",
                data: labels.map((l) => fuMap.get(l) ?? null),
                itemStyle: { color: "#F97316" },
              },
            ]
          : []),
      ],
    };
  }, [summary]);

  const mocSurgeOption = useMemo(() => {
    const moc = summary?.feed_network?.moc_transient;
    const tMs = moc?.t_ms ?? [0, 25, 50, 100, 125, 160, 190, 220];
    const pOx = moc?.P_ox_valve_bar ?? [65.0, 62.5, 59.8, 60.1, 68.4, 71.9, 63.2, 65.1];
    const pFu = moc?.P_fuel_valve_bar ?? [71.0, 68.8, 66.2, 66.4, 74.5, 78.0, 69.5, 71.1];
    const tau = moc?.valve_opening ?? [0, 0.5, 1, 1, 0.5, 0, 0, 0];

    return {
      backgroundColor: "#000000",
      animation: false,
      grid: { left: 42, right: 42, top: 30, bottom: 28 },
      tooltip: {
        trigger: "axis",
        backgroundColor: "#090909",
        borderColor: "#334155",
        textStyle: { color: "#F8FAFC", fontFamily: "JetBrains Mono", fontSize: 10 },
      },
      legend: {
        top: 2,
        textStyle: { color: "#CBD5E1", fontFamily: "JetBrains Mono", fontSize: 10 },
      },
      xAxis: {
        type: "category",
        data: tMs.map((v) => v.toFixed(0)),
        name: "ms",
        axisLabel: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 9 },
        axisLine: { lineStyle: { color: "#334155" } },
      },
      yAxis: [
        {
          type: "value",
          name: "bar",
          axisLabel: { color: "#38BDF8", fontFamily: "JetBrains Mono", fontSize: 9 },
          splitLine: { lineStyle: { color: "#242424" } },
        },
        {
          type: "value",
          name: "Valve",
          min: 0,
          max: 1.1,
          axisLabel: { color: "#A855F7", fontFamily: "JetBrains Mono", fontSize: 9 },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: "Ox Surge [bar]",
          type: "line",
          yAxisIndex: 0,
          showSymbol: false,
          lineStyle: { width: 2.0, color: "#38BDF8" },
          data: pOx,
        },
        {
          name: "Fuel Surge [bar]",
          type: "line",
          yAxisIndex: 0,
          showSymbol: false,
          lineStyle: { width: 2.0, color: "#F97316" },
          data: pFu,
        },
        {
          name: "Valve τ",
          type: "line",
          yAxisIndex: 1,
          showSymbol: false,
          lineStyle: { width: 1.4, type: "dashed", color: "#A855F7" },
          data: tau,
        },
      ],
    };
  }, [summary]);

  const onParetoChartEvents = useMemo<
    Record<string, (params: { value?: unknown }) => void>
  >(
    () => ({
      click: (params: { value?: unknown }) => {
        if (Array.isArray(params.value) && typeof params.value[2] === "string") {
          onSelectRun(params.value[2]);
        }
      },
    }),
    [onSelectRun]
  );

  const barlowMpa = (summary?.barlow_hoop_stress_Pa ?? 7.4e7) * 1e-6;
  const feaMpa = (summary?.S_vm_max_Pa ?? 9.2e7) * 1e-6;
  const soakMargin = summary?.thermal_soak_margin ?? 0.14;
  const mcWorstFos = summary?.mc_worst_case_fos ?? 1.65;
  const reqFos = summary?.required_safety_factor ?? 1.5;
  const dfmPassed = summary?.dfm_passed ?? true;

  return (
    <aside className="w-[430px] flex flex-col bg-[#090909] border border-[#242424] rounded-md overflow-hidden">
      {/* Analytics Tab Switcher */}
      <div className="flex items-center border-b border-[#242424] bg-[#0F172A] px-2 pt-2 gap-1 font-telemetry text-[11px]">
        <button
          onClick={() => setActiveTab("ballistics")}
          className={`flex items-center gap-1.5 px-3 py-1.5 rounded-t border-t border-x ${
            activeTab === "ballistics"
              ? "bg-[#090909] border-[#242424] text-sky-400 font-bold"
              : "border-transparent text-slate-400 hover:text-slate-200"
          }`}
        >
          <Activity className="h-3.5 w-3.5" />
          <span>Ballistics</span>
        </button>
        <button
          onClick={() => setActiveTab("dfm_mc")}
          className={`flex items-center gap-1.5 px-3 py-1.5 rounded-t border-t border-x ${
            activeTab === "dfm_mc"
              ? "bg-[#090909] border-[#242424] text-sky-400 font-bold"
              : "border-transparent text-slate-400 hover:text-slate-200"
          }`}
        >
          {dfmPassed ? (
            <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
          ) : (
            <ShieldX className="h-3.5 w-3.5 text-red-400" />
          )}
          <span>DFM &amp; MC Audit</span>
        </button>
        <button
          onClick={() => setActiveTab("pareto")}
          className={`flex items-center gap-1 px-2.5 py-1.5 rounded-t border-t border-x ${
            activeTab === "pareto"
              ? "bg-[#090909] border-[#242424] text-sky-400 font-bold"
              : "border-transparent text-slate-400 hover:text-slate-200"
          }`}
        >
          <Award className="h-3.5 w-3.5 text-amber-400" />
          <span>Pareto</span>
        </button>
        <button
          onClick={() => setActiveTab("flight_cfd")}
          className={`flex items-center gap-1 px-2.5 py-1.5 rounded-t border-t border-x ${
            activeTab === "flight_cfd"
              ? "bg-[#090909] border-[#242424] text-sky-400 font-bold"
              : "border-transparent text-slate-400 hover:text-slate-200"
          }`}
        >
          <Rocket className="h-3.5 w-3.5 text-sky-400" />
          <span>Flight &amp; CFD</span>
        </button>
        <button
          onClick={() => setActiveTab("feed_transients")}
          className={`flex items-center gap-1 px-2 py-1.5 rounded-t border-t border-x ${
            activeTab === "feed_transients"
              ? "bg-[#090909] border-[#242424] text-amber-300 font-bold"
              : "border-transparent text-slate-400 hover:text-slate-200"
          }`}
        >
          <Gauge className="h-3.5 w-3.5 text-amber-400" />
          <span>Feed</span>
        </button>
      </div>

      {/* Tab Body */}
      <div className="flex-1 min-h-0 flex flex-col p-3 space-y-3 overflow-y-auto">
        {activeTab === "ballistics" && (
          <>
            <div className="h-72 rounded border border-[#242424] overflow-hidden">
              <ReactECharts
                option={ballisticsOption}
                style={{ height: "100%", width: "100%" }}
              />
            </div>
            <div className="grid grid-cols-2 gap-2 font-telemetry text-xs">
              <div className="p-2.5 rounded bg-[#000000] border border-[#242424]">
                <div className="text-slate-400">Total Impulse</div>
                <div className="text-sm font-bold text-sky-400">
                  {(summary?.total_impulse_Ns ?? 1600).toFixed(1)} N·s
                </div>
              </div>
              <div className="p-2.5 rounded bg-[#000000] border border-[#242424]">
                <div className="text-slate-400">Propellant Mass Frac</div>
                <div className="text-sm font-bold text-emerald-400">
                  {((summary?.propellant_mass_fraction ?? 0.56) * 100).toFixed(2)}%
                </div>
              </div>
              <div className="p-2.5 rounded bg-[#000000] border border-[#242424]">
                <div className="text-slate-400">Barlow / 3D S_vm</div>
                <div className="text-sm font-bold text-slate-100">
                  {barlowMpa.toFixed(1)} / {feaMpa.toFixed(1)} MPa
                </div>
              </div>
              <div className="p-2.5 rounded bg-[#000000] border border-[#242424]">
                <div className="text-slate-400">Thermal Soak Margin</div>
                <div
                  className={`text-sm font-bold ${
                    soakMargin >= 0 ? "text-emerald-400" : "text-red-400"
                  }`}
                >
                  {(soakMargin * 100).toFixed(1)}%
                </div>
              </div>
            </div>
          </>
        )}

        {activeTab === "dfm_mc" && (
          <>
            <div className="flex items-center justify-between px-2.5 py-2 rounded bg-[#000000] border border-[#242424] font-telemetry text-xs">
              <span>
                Profile:{" "}
                <strong className="text-sky-400">
                  {summary?.dfm_profile ?? "CNC_LATHE_MILL"}
                </strong>
              </span>
              <span
                className={`px-2 py-0.5 rounded font-bold ${
                  dfmPassed
                    ? "bg-emerald-500/20 text-emerald-400 border border-emerald-500/40"
                    : "bg-red-500/20 text-red-400 border border-red-500/40"
                }`}
              >
                {dfmPassed ? "DFM PASS" : "DFM HOLD"}
              </span>
            </div>

            <div className="space-y-1.5 font-telemetry text-[11px]">
              {(summary?.dfm_checks ?? []).map((chk) => (
                <div
                  key={chk.check_name}
                  className="flex items-center justify-between px-2.5 py-1.5 rounded bg-[#000000] border border-[#242424]"
                >
                  <span className="text-slate-300 truncate pr-2">{chk.check_name}</span>
                  <span
                    className={`font-bold ${
                      chk.passed ? "text-emerald-400" : "text-red-400"
                    }`}
                  >
                    {chk.passed ? "PASS" : "FAIL"}
                  </span>
                </div>
              ))}
            </div>

            <div className="rounded border border-[#242424] bg-[#000000] p-2">
              <div className="flex justify-between font-telemetry text-[11px] mb-1 px-1">
                <span className="text-sky-400 font-semibold">
                  200-Sample +/-0.05 mm MC FoS Histogram
                </span>
                <span
                  className={
                    mcWorstFos >= reqFos ? "text-emerald-400 font-bold" : "text-red-400 font-bold"
                  }
                >
                  Worst {mcWorstFos.toFixed(3)} / Req {reqFos.toFixed(2)}
                </span>
              </div>
              <div className="h-44">
                <ReactECharts
                  option={mcHistogramOption}
                  style={{ height: "100%", width: "100%" }}
                />
              </div>
            </div>
          </>
        )}

        {activeTab === "pareto" && (
          <>
            <div className="h-64 rounded border border-[#242424] overflow-hidden">
              <ReactECharts
                option={paretoOption}
                onEvents={onParetoChartEvents}
                style={{ height: "100%", width: "100%" }}
              />
            </div>

            <div className="space-y-1.5 font-telemetry text-[11px] max-h-44 overflow-y-auto">
              {champions.map((c) => (
                <button
                  key={c.impulse_class}
                  onClick={() => onSelectRun(c.run_id)}
                  className="w-full flex items-center justify-between px-2.5 py-1.5 rounded bg-sky-950/35 border border-sky-500/40 hover:bg-sky-900/50 text-left"
                >
                  <span className="font-bold text-amber-300">
                    Class {c.impulse_class} Champion
                  </span>
                  <span className="text-slate-200">{c.dry_mass_kg.toFixed(3)} kg</span>
                  <span className="text-sky-400">{c.total_impulse_Ns.toFixed(0)} N·s</span>
                </button>
              ))}
              {historyRuns.slice(0, 12).map((r) => (
                <button
                  key={r.run_id}
                  onClick={() => onSelectRun(r.run_id)}
                  className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded border text-left ${
                    r.run_id === activeRunId
                      ? "bg-slate-800 border-sky-400"
                      : "bg-[#000000] border-[#242424] hover:border-slate-600"
                  }`}
                >
                  <span className="text-slate-200 truncate">{r.run_id}</span>
                  <span className="text-slate-400">{r.calibration_version}</span>
                  <span
                    className={
                      r.status === "CONVERGED" ? "text-emerald-400" : "text-amber-400"
                    }
                  >
                    {r.status}
                  </span>
                </button>
              ))}
            </div>
          </>
        )}

        {activeTab === "flight_cfd" && (
          <>
            <div className="flex items-center justify-between font-telemetry text-xs text-sky-400 font-bold">
              <span className="flex items-center gap-1.5">
                <Flame className="h-3.5 w-3.5 text-orange-400" />
                <span>Flight &amp; Nozzle CFD</span>
              </span>
              {summary?.cfd && (
                <span
                  className={`px-2 py-0.5 rounded text-[10px] border ${
                    summary.cfd.flow_separation_detected
                      ? "bg-red-500/20 text-red-300 border-red-500/40"
                      : "bg-emerald-500/20 text-emerald-300 border-emerald-500/40"
                  }`}
                >
                  {summary.cfd.flow_separation_detected ? "SEPARATION" : "ATTACHED"}
                </span>
              )}
            </div>

            {/* SU2 Axisymmetric Nozzle CFD Section */}
            <div className="rounded border border-[#242424] bg-[#000000] p-2 space-y-2">
              <div className="flex items-center justify-between font-telemetry text-[11px]">
                <span className="text-slate-300 font-semibold">SU2 Axisymmetric SST RANS</span>
                <button
                  disabled={!activeRunId || runningCfd}
                  onClick={handleRunSu2Cfd}
                  className="px-2 py-1 rounded bg-sky-500 hover:bg-sky-400 disabled:opacity-40 text-slate-950 font-bold text-[10px]"
                >
                  {runningCfd ? "Solving SU2..." : "Run SU2 Nozzle CFD"}
                </button>
              </div>
              {activeRunId && (summary?.artifacts?.mach_contour || summary?.cfd) ? (
                <img
                  src={`${apiBase}/api/artifacts/${encodeURIComponent(activeRunId)}/mach_contour.png?t=${cfdStamp}`}
                  alt="SU2 Nozzle Mach Contour"
                  className="w-full rounded border border-[#242424] bg-[#000000]"
                />
              ) : (
                <div className="h-24 flex items-center justify-center rounded border border-dashed border-slate-700 font-telemetry text-[11px] text-slate-400">
                  Run SU2 Nozzle CFD to visualize Mach contour &amp; heat flux
                </div>
              )}
              {summary?.cfd && (
                <div className="grid grid-cols-2 gap-1.5 font-telemetry text-[11px]">
                  <div className="px-2 py-1 rounded bg-[#090909] border border-[#242424]">
                    <span className="text-slate-400">Cf_cfd / eta: </span>
                    <strong className="text-sky-400">
                      {summary.cfd.Cf_cfd.toFixed(3)} / {(summary.cfd.eta_nozzle_cfd * 100).toFixed(1)}%
                    </strong>
                  </div>
                  <div className="px-2 py-1 rounded bg-[#090909] border border-[#242424]">
                    <span className="text-slate-400">M_max / q_peak: </span>
                    <strong className="text-amber-300">
                      {summary.cfd.max_mach.toFixed(2)} / {(summary.cfd.peak_wall_heat_flux_W_m2 * 1e-6).toFixed(2)} MW/m²
                    </strong>
                  </div>
                  <div className="col-span-2 px-2 py-0.5 rounded bg-[#090909] border border-[#242424] text-[10px] text-slate-400 flex justify-between">
                    <span>Backend: {summary.cfd.solver_backend ?? "SU2_CFD"}</span>
                    <span>{summary.cfd.iterations_completed} iters</span>
                  </div>
                </div>
              )}
            </div>

            {/* RocketPy 6-DoF Flight Simulation Section */}
            <div className="rounded border border-[#242424] bg-[#000000] p-2 space-y-2">
              <div className="flex items-center justify-between font-telemetry text-[11px]">
                <span className="text-slate-300 font-semibold">RocketPy 6-DoF Trajectory</span>
                <button
                  disabled={!activeRunId || runningFlight}
                  onClick={handleRunRocketPyFlight}
                  className="px-2 py-1 rounded bg-emerald-500 hover:bg-emerald-400 disabled:opacity-40 text-slate-950 font-bold text-[10px]"
                >
                  {runningFlight ? "Simulating..." : "Run 6-DoF Flight"}
                </button>
              </div>
              <div className="grid grid-cols-4 gap-1.5 font-telemetry text-[10px]">
                <label>
                  <span className="text-slate-400">AF Mass</span>
                  <input
                    type="number"
                    step="0.2"
                    value={airframeCfg.airframe_mass_kg}
                    onChange={(e) =>
                      setAirframeCfg({ ...airframeCfg, airframe_mass_kg: Number(e.target.value) })
                    }
                    className="mt-0.5 w-full rounded bg-[#090909] border border-slate-700 px-1.5 py-0.5"
                  />
                </label>
                <label>
                  <span className="text-slate-400">Caliber</span>
                  <input
                    type="number"
                    step="0.005"
                    value={airframeCfg.caliber_m}
                    onChange={(e) =>
                      setAirframeCfg({ ...airframeCfg, caliber_m: Number(e.target.value) })
                    }
                    className="mt-0.5 w-full rounded bg-[#090909] border border-slate-700 px-1.5 py-0.5"
                  />
                </label>
                <label>
                  <span className="text-slate-400">Rail [m]</span>
                  <input
                    type="number"
                    step="0.5"
                    value={airframeCfg.rail_length_m}
                    onChange={(e) =>
                      setAirframeCfg({ ...airframeCfg, rail_length_m: Number(e.target.value) })
                    }
                    className="mt-0.5 w-full rounded bg-[#090909] border border-slate-700 px-1.5 py-0.5"
                  />
                </label>
                <label>
                  <span className="text-slate-400">Alt [m]</span>
                  <input
                    type="number"
                    step="50"
                    value={airframeCfg.launch_altitude_m}
                    onChange={(e) =>
                      setAirframeCfg({ ...airframeCfg, launch_altitude_m: Number(e.target.value) })
                    }
                    className="mt-0.5 w-full rounded bg-[#090909] border border-slate-700 px-1.5 py-0.5"
                  />
                </label>
              </div>
              <div className="h-44 rounded border border-[#242424] overflow-hidden">
                <ReactECharts
                  option={flightChartOption}
                  style={{ height: "100%", width: "100%" }}
                />
              </div>
              <div className="grid grid-cols-2 gap-1.5 font-telemetry text-[11px]">
                <div className="px-2 py-1 rounded bg-[#090909] border border-[#242424]">
                  <span className="text-slate-400">Apogee / Max M: </span>
                  <strong className="text-sky-400">
                    {(summary?.flight?.apogee_m ?? 0).toFixed(0)} m / {(summary?.flight?.max_mach ?? 0).toFixed(2)}
                  </strong>
                </div>
                <div className="px-2 py-1 rounded bg-[#090909] border border-[#242424]">
                  <span className="text-slate-400">V_rail / Min SM: </span>
                  <strong
                    className={
                      (summary?.flight?.rail_exit_velocity_m_s ?? 0) >= 20
                        ? "text-emerald-400"
                        : "text-amber-300"
                    }
                  >
                    {(summary?.flight?.rail_exit_velocity_m_s ?? 0).toFixed(1)} m/s / {(summary?.flight?.min_static_margin_calibers ?? 0).toFixed(2)} cal
                  </strong>
                </div>
                {summary?.flight && (
                  <div className="col-span-2 px-2 py-0.5 rounded bg-[#090909] border border-[#242424] text-[10px] text-slate-400 flex justify-between">
                    <span>
                      MaxG: <strong className="text-slate-200">{(summary.flight.max_g ?? 0).toFixed(1)} g</strong> •
                      Downrange: <strong className="text-slate-200">{(summary.flight.downrange_at_apogee_m ?? 0).toFixed(0)} m</strong>
                    </span>
                    <span>{summary.flight.solver_backend ?? "6-DoF RK4"}</span>
                  </div>
                )}
              </div>
            </div>
          </>
        )}

        {activeTab === "feed_transients" && (
          <>
            <div className="flex items-center justify-between gap-2 font-telemetry text-xs">
              <span className="flex items-center gap-1.5 font-bold text-amber-300">
                <Gauge className="h-3.5 w-3.5" />
                <span>Feed System &amp; Transients</span>
              </span>
              <div className="flex items-center gap-1">
                <select
                  value={selectedFeedArch}
                  onChange={(e) => setSelectedFeedArch(e.target.value as FeedArchitecture)}
                  className="rounded bg-[#000000] border border-slate-700 px-1.5 py-0.5 text-[10px]"
                >
                  <option value="PRESSURE_FED">Pressure-Fed</option>
                  <option value="GAS_GENERATOR_PUMP_FED">GG Turbopump</option>
                </select>
                <button
                  disabled={!activeRunId || runningFluids}
                  onClick={handleRunFluidsEval}
                  className="px-2 py-0.5 rounded bg-amber-500 hover:bg-amber-400 disabled:opacity-40 text-slate-950 font-bold text-[10px]"
                >
                  {runningFluids ? "Solving..." : "Analyze"}
                </button>
              </div>
            </div>

            <div className="space-y-1">
              <div className="font-telemetry text-[10px] text-slate-400 uppercase tracking-wider">
                Hydraulic Pressure Cascade Waterfall
              </div>
              <div className="h-44 rounded border border-[#242424] overflow-hidden">
                <ReactECharts
                  option={feedCascadeOption}
                  style={{ height: "100%", width: "100%" }}
                />
              </div>
            </div>

            <div className="space-y-1">
              <div className="font-telemetry text-[10px] text-slate-400 uppercase tracking-wider">
                50 ms Main Valve MOC Water-Hammer Surge
              </div>
              <div className="h-44 rounded border border-[#242424] overflow-hidden">
                <ReactECharts
                  option={mocSurgeOption}
                  style={{ height: "100%", width: "100%" }}
                />
              </div>
            </div>

            {summary?.feed_network && (
              <div className="grid grid-cols-2 gap-1.5 font-telemetry text-[10px]">
                <div className="px-2 py-1.5 rounded bg-[#000000] border border-[#242424]">
                  <span className="text-slate-400">Ox NPSH Margin: </span>
                  <strong
                    className={
                      summary.feed_network.oxidizer_line.cavitation_ok
                        ? "text-emerald-400"
                        : "text-red-400"
                    }
                  >
                    {summary.feed_network.oxidizer_line.npsh_margin_ratio.toFixed(2)}x (&gt;1.3x)
                  </strong>
                </div>
                <div className="px-2 py-1.5 rounded bg-[#000000] border border-[#242424]">
                  <span className="text-slate-400">Peak Surge / Chug: </span>
                  <strong className="text-sky-400">
                    {(summary.feed_network.oxidizer_line.peak_surge_pressure_Pa * 1e-5).toFixed(1)} bar •{" "}
                    {summary.feed_network.all_checks_passed ? "STABLE" : "CHECK"}
                  </strong>
                </div>
              </div>
            )}

            {summary?.turbopump && (
              <div className="p-2 rounded bg-[#000000] border border-amber-500/30 font-telemetry text-[10px] space-y-1">
                <div className="flex justify-between text-amber-300 font-bold">
                  <span>CENTRIFUGAL TURBOPUMP &amp; GG CYCLE</span>
                  <span>{summary.turbopump.shaft_rpm.toFixed(0)} RPM</span>
                </div>
                <div className="grid grid-cols-2 gap-1 text-slate-300">
                  <span>
                    Ox Ns / D2: {summary.turbopump.oxidizer_impeller.specific_speed_ns.toFixed(2)} /{" "}
                    {(summary.turbopump.oxidizer_impeller.tip_diameter_m * 1e3).toFixed(1)} mm
                  </span>
                  <span>
                    Fuel Ns / β2: {summary.turbopump.fuel_impeller.specific_speed_ns.toFixed(2)} /{" "}
                    {summary.turbopump.fuel_impeller.blade_exit_angle_deg.toFixed(0)}°
                  </span>
                  <span>
                    Turbine P / GG mdot: {(summary.turbopump.turbine_power_W * 1e-3).toFixed(1)} kW /{" "}
                    {summary.turbopump.turbine_mdot_gg_kg_s.toFixed(3)} kg/s
                  </span>
                  <span>
                    Pump Mass / Net T/W: {summary.turbopump.turbopump_mass_kg.toFixed(2)} kg /{" "}
                    {summary.turbopump.net_thrust_to_weight.toFixed(1)}
                  </span>
                </div>
              </div>
            )}
          </>
        )}

        {/* Stage 38: Closure & Cycle Balance Summary Card */}
        {(summary?.closure || summary?.engine_cycle) && (
          <div className="p-2.5 rounded bg-[#000000] border border-[#242424] font-telemetry text-[10px] space-y-1.5">
            <div className="flex items-center justify-between border-b border-[#242424] pb-1">
              <span className="font-bold uppercase tracking-wider text-sky-400">
                Closure &amp; Cycle Balance
              </span>
              {summary.closure && (
                <span
                  className={`px-1.5 py-0.5 rounded font-bold ${
                    summary.closure.passed
                      ? "bg-emerald-500/15 text-emerald-300"
                      : "bg-red-500/20 text-red-300"
                  }`}
                >
                  {summary.closure.galling_risk
                    ? "GALLING RISK"
                    : summary.closure.passed
                      ? "JOINT PASS"
                      : "JOINT CHECK"}
                </span>
              )}
            </div>
            {summary.closure && (
              <div className="space-y-0.5 text-slate-300">
                <div className="flex justify-between">
                  <span className="text-slate-400">Joint: {summary.closure.closure_type}</span>
                  <span>
                    Blowoff {(summary.closure.axial_blowoff_load_N * 1e-3).toFixed(2)} kN · FoS{" "}
                    <strong className="text-slate-100">
                      {summary.closure.governing_safety_factor.toFixed(2)}
                    </strong>
                  </span>
                </div>
                {summary.closure.engagement_length_m > 0 && (
                  <div className="text-slate-400">
                    Pitch {(summary.closure.thread_pitch_m * 1e3).toFixed(2)} mm · L_eng{" "}
                    {(summary.closure.engagement_length_m * 1e3).toFixed(1)} mm · Relief{" "}
                    {(summary.closure.relief_undercut_width_m * 1e3).toFixed(2)} mm
                  </div>
                )}
                {summary.closure.screw_count > 0 && (
                  <div className="text-slate-400">
                    {summary.closure.screw_count}× M
                    {(summary.closure.screw_diameter_m * 1e3).toFixed(1)}
                    {summary.closure.bolt_preload_torque_Nm > 0
                      ? ` · Torque ${summary.closure.bolt_preload_torque_Nm.toFixed(1)} N·m · C=${summary.closure.joint_stiffness_ratio.toFixed(2)}`
                      : ` · Edge ${(summary.closure.edge_margin_m * 1e3).toFixed(1)} mm`}
                  </div>
                )}
              </div>
            )}
            {summary.engine_cycle && (
              <div className="pt-1 border-t border-[#242424] space-y-0.5 text-slate-300">
                <div className="flex justify-between text-amber-300 font-semibold">
                  <span>{summary.engine_cycle.cycle}</span>
                  <span>
                    Isp_sys {summary.engine_cycle.isp_system_s.toFixed(1)} s · T/W{" "}
                    {summary.engine_cycle.engine_thrust_to_weight.toFixed(1)}
                  </span>
                </div>
                <div className="text-slate-400">
                  Shaft {(summary.engine_cycle.total_shaft_power_W * 1e-3).toFixed(2)} kW · T_turb{" "}
                  {summary.engine_cycle.turbine_inlet_temp_K.toFixed(0)} K · Bleed{" "}
                  {(summary.engine_cycle.bleed_mass_fraction * 100).toFixed(2)}%
                </div>
                <div className="text-[9px] text-slate-500 truncate">
                  {summary.engine_cycle.schematic_nodes.join(" → ")}
                </div>
              </div>
            )}
          </div>
        )}

        {/* Native Tauri Manufacturing & CAM/CLI Export Buttons */}
        <div className="pt-1 border-t border-[#242424] space-y-1.5">
          <button
            disabled={!activeRunId || isExporting}
            onClick={handleExportPack}
            className="w-full flex items-center justify-center gap-2 py-2 px-3 rounded bg-emerald-500 hover:bg-emerald-400 disabled:opacity-40 text-slate-950 font-telemetry font-bold text-xs uppercase tracking-wider transition"
          >
            <Download className="h-4 w-4" />
            <span>
              {isExporting
                ? "Generating STEP/DXF/PDF & Bundling..."
                : "Export CAD & Specs Bundle (.ZIP)"}
            </span>
          </button>
          <button
            disabled={!activeRunId || isExporting}
            onClick={handleExportCamPack}
            className="w-full flex items-center justify-center gap-2 py-1.5 px-3 rounded bg-[#141414] hover:bg-[#1E293B] border border-sky-500/40 disabled:opacity-40 text-sky-300 font-telemetry font-bold text-[11px] uppercase tracking-wider transition"
          >
            <Download className="h-3.5 w-3.5" />
            <span>Export G-Code (.ngc) / CLI Slice Pack</span>
          </button>
          {displayedExportMsg && (
            <div className="font-telemetry text-[10px] text-emerald-300 truncate">
              {displayedExportMsg}
            </div>
          )}
        </div>
      </div>
    </aside>
  );
};
