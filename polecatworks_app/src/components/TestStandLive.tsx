import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import ReactECharts from "echarts-for-react";
import {
  AlertTriangle,
  CheckCircle2,
  Database,
  Play,
  Radio,
  ShieldAlert,
  Square,
  X,
} from "lucide-react";
import {
  DAQAnomalyEvent,
  DAQCalibrationSummary,
  DAQStartResponse,
  DAQStreamFrame,
  DAQStreamSample,
  PredictedTwinEnvelopePayload,
  TestStandState,
} from "../types/polecat";

interface TestStandLiveProps {
  apiBase: string;
  wsBase: string;
  activeDesignRunId: string | null;
  onMemoryRefresh?: () => void;
  onLog?: (message: string) => void;
}

const STATE_SEQUENCE: TestStandState[] = [
  "IDLE",
  "ARMED",
  "IGNITION_DETECTED",
  "POST_BURN_CALIBRATING",
];

function buildConfidenceStripOption(
  title: string,
  unit: string,
  liveColor: string,
  bandFill: string,
  envT: number[],
  predMean: number[],
  predLower: number[],
  predUpper: number[],
  livePoints: [number, number][]
) {
  const lowerPts: [number, number][] = envT.map((tv, i) => [tv, predLower[i] ?? 0]);
  const bandPts: [number, number][] = envT.map((tv, i) => [
    tv,
    Math.max(0, (predUpper[i] ?? 0) - (predLower[i] ?? 0)),
  ]);
  const meanPts: [number, number][] = envT.map((tv, i) => [tv, predMean[i] ?? 0]);

  return {
    backgroundColor: "#000000",
    animation: false,
    grid: { left: 52, right: 16, top: 32, bottom: 26 },
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "cross" },
      backgroundColor: "#090909",
      borderColor: "#334155",
      textStyle: { color: "#F8FAFC", fontFamily: "JetBrains Mono", fontSize: 10 },
    },
    legend: {
      top: 4,
      data: ["Predicted", "Live DAQ"],
      textStyle: { color: "#CBD5E1", fontFamily: "JetBrains Mono", fontSize: 10 },
    },
    title: {
      text: `${title} [${unit}]`,
      left: 10,
      top: 4,
      textStyle: { color: "#E2E8F0", fontFamily: "JetBrains Mono", fontSize: 11 },
    },
    xAxis: {
      type: "value",
      name: "t [s]",
      min: 0,
      axisLabel: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 9 },
      splitLine: { lineStyle: { color: "#242424" } },
    },
    yAxis: {
      type: "value",
      scale: true,
      axisLabel: { color: "#94A3B8", fontFamily: "JetBrains Mono", fontSize: 9 },
      splitLine: { lineStyle: { color: "#242424" } },
    },
    series: [
      {
        name: "Lower2S",
        type: "line",
        stack: "envBand",
        symbol: "none",
        lineStyle: { opacity: 0 },
        areaStyle: { opacity: 0 },
        tooltip: { show: false },
        data: lowerPts,
      },
      {
        name: "+/- 2σ Band",
        type: "line",
        stack: "envBand",
        symbol: "none",
        lineStyle: { opacity: 0 },
        areaStyle: { color: bandFill },
        tooltip: { show: false },
        data: bandPts,
      },
      {
        name: "Predicted",
        type: "line",
        symbol: "none",
        smooth: true,
        lineStyle: { width: 1.8, type: "dashed", color: "#94A3B8" },
        data: meanPts,
      },
      {
        name: "Live DAQ",
        type: "line",
        symbol: "none",
        lineStyle: { width: 2.2, color: liveColor },
        data: livePoints,
      },
    ],
  };
}

export const TestStandLive: React.FC<TestStandLiveProps> = ({
  apiBase,
  wsBase,
  activeDesignRunId,
  onMemoryRefresh,
  onLog,
}) => {
  const [transport, setTransport] = useState<"replay" | "serial" | "udp">("replay");
  const [serialPort, setSerialPort] = useState("/dev/ttyUSB0");
  const [udpPort, setUdpPort] = useState(9900);
  const [sampleRateHz, setSampleRateHz] = useState(200);
  const [timeScale, setTimeScale] = useState(5);
  const [injectAnomaly, setInjectAnomaly] = useState(false);

  const [testRunId, setTestRunId] = useState<string | null>(null);
  const [standState, setStandState] = useState<TestStandState>("IDLE");
  const [streaming, setStreaming] = useState(false);
  const [packetCount, setPacketCount] = useState(0);
  const [effectiveHz, setEffectiveHz] = useState(0);
  const [envelope, setEnvelope] = useState<PredictedTwinEnvelopePayload | null>(null);
  const [samples, setSamples] = useState<DAQStreamSample[]>([]);
  const [latest, setLatest] = useState<DAQStreamSample | null>(null);
  const [anomalies, setAnomalies] = useState<DAQAnomalyEvent[]>([]);
  const [calSummary, setCalSummary] = useState<DAQCalibrationSummary | null>(null);
  const [committing, setCommitting] = useState(false);
  const [showCommitModal, setShowCommitModal] = useState(false);

  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    return () => {
      if (wsRef.current) {
        wsRef.current.close();
      }
    };
  }, []);

  const handleStartStream = useCallback(async () => {
    if (wsRef.current) {
      wsRef.current.close();
    }
    setSamples([]);
    setAnomalies([]);
    setLatest(null);
    setCalSummary(null);
    setPacketCount(0);

    try {
      const resp = await fetch(`${apiBase}/api/daq/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          design_run_id: activeDesignRunId,
          transport,
          armed: standState === "ARMED" || standState === "IDLE" || standState === "CALIBRATED",
          serial_port: serialPort,
          udp_host: "127.0.0.1",
          udp_port: udpPort,
          sample_rate_hz: sampleRateHz,
          time_scale: timeScale,
          inject_anomaly: injectAnomaly,
        }),
      });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const data: DAQStartResponse = await resp.json();
      setTestRunId(data.test_run_id);
      setStandState(data.state);
      setEnvelope(data.predicted_envelope);
      setStreaming(true);
      onLog?.(
        `[DAQ] Started ${data.transport.toUpperCase()} stream ${data.test_run_id} (linked run: ${data.design_run_id ?? "default"})`
      );

      const ws = new WebSocket(`${wsBase}${data.ws_url}`);
      wsRef.current = ws;
      ws.onmessage = (evt: MessageEvent) => {
        const frame: DAQStreamFrame = JSON.parse(String(evt.data));
        setStandState(frame.state);
        setPacketCount(frame.packet_count);
        setEffectiveHz(frame.effective_hz);
        if (frame.samples.length > 0) {
          setSamples((prev) => [...prev, ...frame.samples].slice(-900));
        }
        if (frame.latest) {
          setLatest(frame.latest);
        }
        if (frame.anomalies.length > 0) {
          setAnomalies((prev) => [...prev, ...frame.anomalies]);
          frame.anomalies.forEach((a) => onLog?.(`[${a.warning_type}] ${a.message}`));
        }
        if (frame.calibration_summary) {
          setCalSummary(frame.calibration_summary);
        }
        if (frame.stream_finished) {
          setStreaming(false);
          ws.close();
          onLog?.(`[DAQ] Stream ${frame.test_run_id} complete (${frame.packet_count} packets logged to WAL).`);
        }
      };
      ws.onerror = () => setStreaming(false);
    } catch (err) {
      onLog?.(`[ERROR] Failed to start DAQ stream: ${String(err)}`);
      setStreaming(false);
    }
  }, [
    activeDesignRunId,
    apiBase,
    injectAnomaly,
    onLog,
    sampleRateHz,
    serialPort,
    standState,
    timeScale,
    transport,
    udpPort,
    wsBase,
  ]);

  const handleToggleArm = useCallback(async () => {
    const nextArmed = standState !== "ARMED";
    if (!testRunId) {
      setStandState(nextArmed ? "ARMED" : "DISARMED");
      return;
    }
    try {
      const resp = await fetch(`${apiBase}/api/daq/arm`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ test_run_id: testRunId, armed: nextArmed }),
      });
      if (resp.ok) {
        const res: { state: TestStandState } = await resp.json();
        setStandState(res.state);
      }
    } catch (err) {
      onLog?.(`[ERROR] ARM/DISARM toggle failed: ${String(err)}`);
    }
  }, [apiBase, onLog, standState, testRunId]);

  const handleStopStream = useCallback(async () => {
    if (!testRunId) return;
    try {
      const resp = await fetch(`${apiBase}/api/daq/stop`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ test_run_id: testRunId }),
      });
      if (resp.ok) {
        const res: {
          state: TestStandState;
          calibration_summary?: DAQCalibrationSummary | null;
        } = await resp.json();
        setStandState(res.state);
        if (res.calibration_summary) {
          setCalSummary(res.calibration_summary);
        }
      }
    } finally {
      setStreaming(false);
      wsRef.current?.close();
    }
  }, [apiBase, testRunId]);

  const handleCommitToRetroactiveMemory = useCallback(async () => {
    if (!testRunId) return;
    setCommitting(true);
    try {
      const resp = await fetch(`${apiBase}/api/daq/commit`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ test_run_id: testRunId }),
      });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const summary: DAQCalibrationSummary = await resp.json();
      setCalSummary(summary);
      setStandState("CALIBRATED");
      setShowCommitModal(true);
      onMemoryRefresh?.();
      onLog?.(
        `[Calibration] Committed ${summary.calibration_version} (Pc RMSE ${summary.pressure_rmse_improvement_pct.toFixed(1)}% improvement).`
      );
    } catch (err) {
      onLog?.(`[ERROR] Calibration commit failed: ${String(err)}`);
    } finally {
      setCommitting(false);
    }
  }, [apiBase, onLog, onMemoryRefresh, testRunId]);

  const envT = useMemo(() => envelope?.t_s ?? [0, 0.5, 1.0, 1.5, 2.0, 2.5], [envelope]);
  const alignedSamples = useMemo(
    () => samples.map((s) => ({ ...s, tPlot: s.t_rel_s ?? s.t_s })),
    [samples]
  );

  const pcChartOption = useMemo(
    () =>
      buildConfidenceStripOption(
        "Chamber Pressure Pc(t)",
        "bar",
        "#38BDF8",
        "rgba(56, 189, 248, 0.16)",
        envT,
        envelope?.pc_pred_bar ?? [1, 46, 50, 48, 42, 1],
        envelope?.pc_lower_2sigma_bar ?? [0.5, 42, 46, 44, 38, 0.5],
        envelope?.pc_upper_2sigma_bar ?? [3, 51, 55, 53, 47, 3],
        alignedSamples.map((s): [number, number] => [s.tPlot, s.pc_bar])
      ),
    [alignedSamples, envT, envelope]
  );

  const thrustChartOption = useMemo(
    () =>
      buildConfidenceStripOption(
        "Load Cell Thrust F(t)",
        "N",
        "#22C55E",
        "rgba(34, 197, 94, 0.16)",
        envT,
        envelope?.thrust_pred_N ?? [0, 740, 820, 790, 690, 0],
        envelope?.thrust_lower_2sigma_N ?? [0, 680, 750, 720, 620, 0],
        envelope?.thrust_upper_2sigma_N ?? [40, 810, 890, 860, 760, 40],
        alignedSamples.map((s): [number, number] => [s.tPlot, s.load_cell_N])
      ),
    [alignedSamples, envT, envelope]
  );

  const tempChartOption = useMemo(
    () =>
      buildConfidenceStripOption(
        "Nozzle Throat TC T_throat(t)",
        "K",
        "#F97316",
        "rgba(249, 115, 22, 0.16)",
        envT,
        envelope?.t_throat_pred_K ?? [295, 620, 810, 910, 975, 955],
        envelope?.t_throat_lower_2sigma_K ?? [270, 560, 740, 830, 890, 870],
        envelope?.t_throat_upper_2sigma_K ?? [320, 680, 880, 990, 1060, 1040],
        alignedSamples.map((s): [number, number] => [s.tPlot, s.tc_throat_K])
      ),
    [alignedSamples, envT, envelope]
  );

  const normalizedDisplayState: TestStandState =
    standState === "CALIBRATED" ? "POST_BURN_CALIBRATING" : standState;

  return (
    <div className="flex flex-1 min-h-0 flex-col gap-2 p-2 bg-[#000000] text-slate-100">
      {/* Control & State Machine Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[#242424] bg-[#090909] px-3 py-2 font-telemetry text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <span className="flex items-center gap-1.5 font-bold text-sky-400">
            <Radio className={`h-4 w-4 ${streaming ? "animate-pulse text-emerald-400" : ""}`} />
            <span>TEST STAND DAQ</span>
          </span>

          <select
            value={transport}
            disabled={streaming}
            onChange={(e) => setTransport(e.target.value as "replay" | "serial" | "udp")}
            className="rounded bg-[#000000] border border-slate-700 px-2 py-1 text-slate-200"
          >
            <option value="replay">Replay Simulator</option>
            <option value="serial">Serial USB/ACM (pyserial)</option>
            <option value="udp">UDP Socket Telemetry</option>
          </select>

          {transport === "serial" && (
            <input
              value={serialPort}
              onChange={(e) => setSerialPort(e.target.value)}
              className="w-32 rounded bg-[#000000] border border-slate-700 px-2 py-1"
              placeholder="/dev/ttyUSB0"
            />
          )}
          {transport === "udp" && (
            <input
              type="number"
              value={udpPort}
              onChange={(e) => setUdpPort(Number(e.target.value))}
              className="w-20 rounded bg-[#000000] border border-slate-700 px-2 py-1"
            />
          )}
          {transport === "replay" && (
            <>
              <label className="flex items-center gap-1 text-slate-300">
                <span>Hz</span>
                <input
                  type="number"
                  value={sampleRateHz}
                  onChange={(e) => setSampleRateHz(Number(e.target.value))}
                  className="w-16 rounded bg-[#000000] border border-slate-700 px-1.5 py-1"
                />
              </label>
              <label className="flex items-center gap-1 text-slate-300">
                <span>Speed</span>
                <input
                  type="number"
                  step="0.5"
                  value={timeScale}
                  onChange={(e) => setTimeScale(Number(e.target.value))}
                  className="w-14 rounded bg-[#000000] border border-slate-700 px-1.5 py-1"
                />
              </label>
              <label className="flex items-center gap-1 text-amber-300">
                <input
                  type="checkbox"
                  checked={injectAnomaly}
                  onChange={(e) => setInjectAnomaly(e.target.checked)}
                />
                <span>Inject Anomaly</span>
              </label>
            </>
          )}
        </div>

        {/* ARM/DISARM + State Stepper + Start/Stop */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1 rounded bg-[#000000] border border-[#242424] p-1 text-[10px]">
            {STATE_SEQUENCE.map((st) => {
              const active = normalizedDisplayState === st;
              const pillColor =
                st === "IGNITION_DETECTED"
                  ? "bg-orange-500 text-slate-950 font-bold"
                  : st === "ARMED"
                    ? "bg-amber-400 text-slate-950 font-bold"
                    : st === "POST_BURN_CALIBRATING"
                      ? "bg-emerald-400 text-slate-950 font-bold"
                      : "bg-sky-500 text-slate-950 font-bold";
              return (
                <span
                  key={st}
                  className={`px-2 py-0.5 rounded ${active ? pillColor : "text-slate-500"}`}
                >
                  {st}
                </span>
              );
            })}
          </div>

          <button
            onClick={handleToggleArm}
            className={`px-2.5 py-1 rounded font-bold border ${
              standState === "ARMED"
                ? "bg-amber-500 text-slate-950 border-amber-300"
                : "bg-slate-800 text-amber-300 border-slate-700 hover:border-amber-400"
            }`}
          >
            {standState === "ARMED" ? "DISARM" : "ARM"}
          </button>

          {!streaming ? (
            <button
              onClick={handleStartStream}
              className="flex items-center gap-1 px-3 py-1 rounded bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-bold"
            >
              <Play className="h-3.5 w-3.5" />
              <span>Start DAQ</span>
            </button>
          ) : (
            <button
              onClick={handleStopStream}
              className="flex items-center gap-1 px-3 py-1 rounded bg-red-500 hover:bg-red-400 text-white font-bold"
            >
              <Square className="h-3.5 w-3.5" />
              <span>Stop DAQ</span>
            </button>
          )}
        </div>
      </div>

      {/* Main Live Plots + Side Telemetry / Anomaly Drawer */}
      <div className="flex flex-1 min-h-0 gap-2">
        {/* 3 Synchronized Strip Charts */}
        <div className="flex-1 min-w-0 grid grid-rows-3 gap-2">
          <div className="rounded-md border border-[#242424] bg-[#000000] overflow-hidden">
            <ReactECharts option={pcChartOption} style={{ height: "100%", width: "100%" }} />
          </div>
          <div className="rounded-md border border-[#242424] bg-[#000000] overflow-hidden">
            <ReactECharts option={thrustChartOption} style={{ height: "100%", width: "100%" }} />
          </div>
          <div className="rounded-md border border-[#242424] bg-[#000000] overflow-hidden">
            <ReactECharts option={tempChartOption} style={{ height: "100%", width: "100%" }} />
          </div>
        </div>

        {/* Right Instrumentation & Calibration Console */}
        <aside className="w-80 flex flex-col gap-2 rounded-md border border-[#242424] bg-[#090909] p-3 font-telemetry text-xs">
          <div className="flex items-center justify-between border-b border-[#242424] pb-2">
            <span className="font-bold text-sky-400">DIGITAL TWIN COMPARATOR</span>
            <span className="text-[11px] text-slate-400">
              {packetCount} pkts ({effectiveHz.toFixed(0)} Hz)
            </span>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div className="p-2 rounded bg-[#000000] border border-[#242424]">
              <div className="text-slate-400 text-[10px]">Live Pc / ΔPc</div>
              <div className="text-sky-400 font-bold">
                {(latest?.pc_bar ?? 1.01).toFixed(2)} bar
              </div>
              <div className="text-[10px] text-slate-300">
                Δ {(latest?.delta_Pc_bar ?? 0).toFixed(2)} bar
              </div>
            </div>
            <div className="p-2 rounded bg-[#000000] border border-[#242424]">
              <div className="text-slate-400 text-[10px]">Live Thrust / ΔF</div>
              <div className="text-emerald-400 font-bold">
                {(latest?.load_cell_N ?? 0).toFixed(1)} N
              </div>
              <div className="text-[10px] text-slate-300">
                Δ {(latest?.delta_F_N ?? 0).toFixed(1)} N
              </div>
            </div>
            <div className="p-2 rounded bg-[#000000] border border-[#242424]">
              <div className="text-slate-400 text-[10px]">Throat TC / ΔT</div>
              <div className="text-orange-400 font-bold">
                {(latest?.tc_throat_K ?? 295).toFixed(1)} K
              </div>
              <div className="text-[10px] text-slate-300">
                Δ {(latest?.delta_T_K ?? 0).toFixed(1)} K
              </div>
            </div>
            <div className="p-2 rounded bg-[#000000] border border-[#242424]">
              <div className="text-slate-400 text-[10px]">Bulkhead TC</div>
              <div className="text-slate-200 font-bold">
                {(latest?.tc_bulkhead_K ?? 294).toFixed(1)} K
              </div>
              <div className="text-[10px] text-slate-400">State: {standState}</div>
            </div>
          </div>

          {/* Anomaly Monitor */}
          <div className="flex-1 min-h-0 flex flex-col rounded border border-[#242424] bg-[#000000] p-2">
            <div className="flex items-center justify-between mb-1.5 text-[11px]">
              <span className="flex items-center gap-1 font-bold text-amber-300">
                <ShieldAlert className="h-3.5 w-3.5" />
                <span>ANOMALY_WARNING STREAM</span>
              </span>
              <span className="text-slate-400">{anomalies.length}</span>
            </div>
            <div className="flex-1 overflow-y-auto space-y-1 text-[10px]">
              {anomalies.length === 0 ? (
                <div className="text-emerald-400/80 py-2">
                  All channels nominal within surrogate +/- 2σ corridor.
                </div>
              ) : (
                anomalies.map((a, idx) => (
                  <div
                    key={idx}
                    className="p-1.5 rounded border border-red-500/40 bg-red-950/30 text-red-200"
                  >
                    <div className="flex items-center gap-1 font-bold text-red-400">
                      <AlertTriangle className="h-3 w-3" />
                      <span>{a.warning_type}</span>
                    </div>
                    <div>{a.message}</div>
                  </div>
                ))
              )}
            </div>
          </div>

          {/* One-Click Commit to Retroactive Memory */}
          <button
            disabled={!testRunId || committing}
            onClick={handleCommitToRetroactiveMemory}
            className="w-full flex items-center justify-center gap-2 py-2 px-3 rounded bg-sky-500 hover:bg-sky-400 disabled:opacity-40 text-slate-950 font-bold uppercase tracking-wider"
          >
            <Database className="h-4 w-4" />
            <span>
              {committing ? "Calibrating & Auditing..." : "Commit Static Fire to Retroactive Memory"}
            </span>
          </button>
        </aside>
      </div>

      {/* Calibration Summary Modal */}
      {showCommitModal && calSummary && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 font-telemetry text-xs">
          <div className="w-full max-w-lg rounded-md border border-sky-500/50 bg-[#090909] p-4 space-y-3 shadow-2xl">
            <div className="flex items-center justify-between border-b border-[#242424] pb-2">
              <span className="flex items-center gap-2 text-sm font-bold text-emerald-400">
                <CheckCircle2 className="h-4 w-4" />
                <span>Static Fire Committed — {calSummary.calibration_version}</span>
              </span>
              <button
                onClick={() => setShowCommitModal(false)}
                className="text-slate-400 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div className="p-2.5 rounded bg-[#000000] border border-[#242424]">
                <div className="text-slate-400">Chamber Pressure RMSE</div>
                <div className="text-slate-200">
                  {calSummary.pressure_rmse_before_bar.toFixed(2)} bar →{" "}
                  <strong className="text-emerald-400">
                    {calSummary.pressure_rmse_after_bar.toFixed(2)} bar
                  </strong>
                </div>
                <div className="text-emerald-400 font-bold">
                  {calSummary.pressure_rmse_improvement_pct >= 0 ? "+" : ""}
                  {calSummary.pressure_rmse_improvement_pct.toFixed(1)}% Improvement
                </div>
              </div>
              <div className="p-2.5 rounded bg-[#000000] border border-[#242424]">
                <div className="text-slate-400">Axial Thrust RMSE</div>
                <div className="text-slate-200">
                  {calSummary.thrust_rmse_before_N.toFixed(1)} N →{" "}
                  <strong className="text-emerald-400">
                    {calSummary.thrust_rmse_after_N.toFixed(1)} N
                  </strong>
                </div>
                <div className="text-emerald-400 font-bold">
                  {calSummary.thrust_rmse_improvement_pct >= 0 ? "+" : ""}
                  {calSummary.thrust_rmse_improvement_pct.toFixed(1)}% Improvement
                </div>
              </div>
            </div>
            <div className="p-2.5 rounded bg-[#000000] border border-[#242424] space-y-1 text-[11px]">
              <div>
                Calibrated Kinetics: a={calSummary.a_calibrated.toExponential(3)}, n=
                {calSummary.n_calibrated.toFixed(4)}, η_c*={calSummary.eta_c_star_calibrated.toFixed(3)}
              </div>
              <div className="text-slate-400">
                Retroactive Audit: {calSummary.audited_runs} runs checked |{" "}
                {calSummary.invalidated_runs} invalidated | {calSummary.promoted_champions} Pareto
                champions updated
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
