export interface CatalogPropellantItem {
  propellant_id: string;
  name: string;
  density_kg_m3: number;
  c_star_ideal_m_s: number;
  gamma: number;
  flame_temp_K: number;
  burn_rate_coeff_a: number;
  pressure_exponent_n: number;
}

export type PropulsionRegime = "SOLID" | "LIQUID_REGEN" | "HYBRID";
export type FeedArchitecture = "PRESSURE_FED" | "GAS_GENERATOR_PUMP_FED";
export type EngineCycle =
  | "PRESSURE_FED"
  | "OPEN_CYCLE_GG"
  | "CLOSED_CYCLE_ORSC"
  | "CLOSED_CYCLE_FRSC"
  | "FULL_FLOW_STAGED_COMBUSTION";
export type ClosureType =
  | "THREADED_CLOSURE"
  | "RADIAL_SCREW_RING"
  | "BOLTED_FLANGE"
  | "SNAP_RING";
export type NozzleArchitecture = "CONICAL" | "RAO_BELL" | "TOROIDAL_AEROSPIKE";
export type GeometryKernelMode = "POLECAT_NATIVE" | "PICOGK_OPENVDB" | "HYBRID_FUSION";
export type PicoGKPreset =
  | "regen_jacket_lattice"
  | "hollow_nozzle"
  | "aerospike_plug"
  | "monolithic_engine";
export type MonolithicInjectorArch = "COAXIAL_SWIRL" | "LIKE_DOUBLET" | "PINTLE";
export type PortStandardType = "AN-6" | "AN-8" | "AN-12" | "BOLTED_FLANGE";

export interface CatalogPropellantPairItem {
  pair_id: string;
  name: string;
  regime: PropulsionRegime;
  oxidizer_name: string;
  fuel_name: string;
  of_min: number;
  of_max: number;
  of_nominal: number;
}

export interface CatalogMaterialItem {
  material_id: string;
  name: string;
  category: string;
  is_brittle: boolean;
  reference_density_kg_m3: number;
  max_service_temp_K: number;
  cte_mean_per_K: number;
}

export interface CatalogResponse {
  propellants: CatalogPropellantItem[];
  propellant_pairs?: CatalogPropellantPairItem[];
  propulsion_regimes?: PropulsionRegime[];
  feed_architectures?: FeedArchitecture[];
  engine_cycles?: EngineCycle[];
  closure_types?: ClosureType[];
  nozzle_architectures?: NozzleArchitecture[];
  materials: CatalogMaterialItem[];
  casing_materials: CatalogMaterialItem[];
  manufacturing_profiles: string[];
  geometry_kernels?: GeometryKernelMode[];
  picogk_available?: boolean;
  active_calibration_version: string;
}

export interface DesignRunRequest {
  target_avg_thrust_N: number;
  burn_time_s: number;
  max_outer_diameter_m: number;
  design_chamber_pressure_Pa: number;
  safety_factor: number;
  propellant_id: string;
  casing_material_id: string;
  nozzle_material_id: string;
  theta_conv: number;
  r_fillet: number;
  manufacturing_profile: "CNC_LATHE_MILL" | "METAL_LPBF";
  self_learn: boolean;
  run_fea: boolean;
  run_thermal: boolean;
  post_burn_soak_s: number;
  propulsion_regime: PropulsionRegime;
  propellant_pair_id?: string;
  of_ratio?: number;
  l_star_m?: number;
  coolant_channel_count?: number;
  helical_twist_deg?: number;
  injector_type?: "IMPINGING_DOUBLET" | "COAXIAL_SWIRL";
  liner_material?: string;
  feed_architecture?: FeedArchitecture;
  engine_cycle?: EngineCycle;
  closure_type?: ClosureType;
  nozzle_architecture?: NozzleArchitecture;
  aerospike_truncation_fraction?: number;
  aerospike_expansion_ratio?: number;
  oxidizer_tank_pressure_Pa?: number;
  hybrid_port_geometry?: "SINGLE_PORT" | "WAGON_WHEEL";
  geometry_kernel?: GeometryKernelMode;
}

export interface DFMCheckItem {
  check_name: string;
  passed: boolean;
  observed_value: number;
  limit_value: number;
  units: string;
  message: string;
}

export type ViewportDisplayMode = "assembly" | "stress" | "thermal" | "topology";
export type StressPalette = "turbo" | "viridis";
export type PartName =
  | "casing"
  | "nozzle"
  | "forward_bulkhead"
  | "aft_ring"
  | "regen_liner"
  | "cooling_channels"
  | "outer_jacket"
  | "injector_plate"
  | "impeller"
  | "volute"
  | "outer_cowl"
  | "central_spike"
  | "spike_channels"
  | "coax_return";
export type PartVisibility = Record<PartName, boolean>;

export interface RunArtifactsMap {
  telemetry_glb?: string;
  stress_glb?: string;
  thermal_glb?: string;
  assembly_glb?: string;
  assembly_step?: string;
  turbopump_glb?: string;
  turbopump_step?: string;
  telemetry_vtk?: string;
  manufacturing_pack?: string;
  export_pack?: string;
  fabrication_pdf?: string;
  mach_contour?: string;
  dxf_drawings?: Record<string, string>;
}

export interface VehicleAirframeConfig {
  airframe_mass_kg: number;
  caliber_m: number;
  length_m: number;
  nose_length_m: number;
  fin_count: number;
  rail_length_m: number;
  launch_altitude_m: number;
}

export interface NozzleCFDTelemetry {
  Cf_cfd: number;
  Cf_ideal: number;
  eta_nozzle_cfd: number;
  thrust_cfd_N: number;
  max_mach: number;
  peak_wall_heat_flux_W_m2: number;
  flow_separation_detected: boolean;
  separation_location_m: number | null;
  separation_reason: string;
  iterations_completed: number;
  mach_contour_url: string;
  wall_x_m: number[];
  wall_pressure_Pa: number[];
  wall_heat_flux_W_m2: number[];
}

export interface FlightMissionTelemetry {
  apogee_m: number;
  apogee_asl_m: number;
  apogee_time_s: number;
  max_mach: number;
  max_velocity_m_s: number;
  max_acceleration_m_s2: number;
  max_dynamic_pressure_Pa: number;
  rail_exit_velocity_m_s: number;
  min_static_margin_calibers: number;
  max_static_margin_calibers: number;
  burnout_time_s: number;
  t_s: number[];
  altitude_m: number[];
  velocity_m_s: number[];
  acceleration_m_s2: number[];
  mach_profile: number[];
  dynamic_pressure_Pa: number[];
  airframe?: VehicleAirframeConfig;
}

export interface RegenCoolingTelemetry {
  channel_count: number;
  channel_width_throat_m: number;
  channel_height_m: number;
  min_rib_thickness_m: number;
  liner_wall_thickness_m: number;
  helical_twist_deg: number;
  coolant_inlet_temp_K: number;
  coolant_outlet_temp_K: number;
  coolant_boiling_temp_K: number;
  coolant_boiling_margin_K: number;
  peak_hot_wall_temp_K: number;
  liner_melt_temp_K: number;
  hot_wall_temp_ratio: number;
  peak_heat_flux_W_m2: number;
  coolant_pressure_drop_Pa: number;
  max_coolant_velocity_m_s: number;
  thermal_margin_ok: boolean;
  T_wall_hot_K?: number[];
  T_coolant_K?: number[];
}

export interface LiquidInjectorTelemetry {
  injector_type: string;
  element_count: number;
  orifice_d_ox_m: number;
  orifice_d_fuel_m: number;
  delta_p_inj_Pa: number;
  stiffness_ratio: number;
  mdot_ox_kg_s: number;
  mdot_fuel_kg_s: number;
}

export interface HybridTelemetryPayload {
  propellant_pair_id: string;
  port_geometry: string;
  initial_port_radius_m: number;
  final_port_radius_m: number;
  grain_length_m: number;
  initial_tank_pressure_Pa: number;
  final_tank_pressure_Pa: number;
  avg_of_ratio: number;
  peak_g_ox_kg_m2s: number;
  oxidizer_mass_kg: number;
  fuel_mass_burned_kg: number;
  P_tank_bar?: number[];
  of_ratio_t?: number[];
  g_ox_kg_m2s?: number[];
}

export interface FeedLineSummaryPayload {
  line_name: string;
  required_tank_pressure_Pa: number;
  total_line_dp_Pa: number;
  valve_dp_Pa: number;
  venturi_dp_Pa: number;
  jacket_dp_Pa: number;
  injector_dp_Pa: number;
  npsh_available_m: number;
  npsh_required_m: number;
  npsh_margin_ratio: number;
  cavitation_ok: boolean;
  peak_surge_pressure_Pa: number;
  surge_ratio: number;
  tau_feed_s: number;
  tau_c_star_s: number;
  chugging_stable: boolean;
}

export interface FeedCascadeNodePayload {
  label: string;
  pressure_bar: number;
}

export interface MOCTransientPayload {
  t_ms: number[];
  valve_opening: number[];
  P_ox_valve_bar: number[];
  P_fuel_valve_bar: number[];
  wave_speed_ox_m_s: number;
  wave_speed_fuel_m_s: number;
}

export interface FeedNetworkPayload {
  feed_architecture: FeedArchitecture;
  oxidizer_line: FeedLineSummaryPayload;
  fuel_line: FeedLineSummaryPayload;
  chugging_margin_ratio: number;
  all_checks_passed: boolean;
  oxidizer_cascade: FeedCascadeNodePayload[];
  fuel_cascade: FeedCascadeNodePayload[];
  moc_transient: MOCTransientPayload;
}

export interface ImpellerStagePayload {
  fluid_name: string;
  specific_speed_ns: number;
  tip_diameter_m: number;
  inlet_eye_diameter_m: number;
  exit_blade_width_m: number;
  blade_exit_angle_deg: number;
  blade_count: number;
  head_rise_m: number;
  pressure_rise_Pa: number;
  hydraulic_efficiency: number;
  shaft_power_W: number;
  axial_thrust_net_N: number;
  npsh_required_m: number;
}

export interface TurbopumpPayload {
  feed_architecture: FeedArchitecture;
  shaft_rpm: number;
  shaft_omega_rad_s: number;
  oxidizer_impeller: ImpellerStagePayload;
  fuel_impeller: ImpellerStagePayload;
  turbine_type: string;
  turbine_power_W: number;
  turbine_mdot_gg_kg_s: number;
  turbine_pitch_diameter_m: number;
  turbine_efficiency: number;
  axial_thrust_imbalance_N: number;
  axial_balance_ok: boolean;
  turbopump_mass_kg: number;
  engine_dry_mass_total_kg: number;
  net_thrust_to_weight: number;
  delivered_isp_net_s: number;
}

export interface AerospikeTelemetryPayload {
  nozzle_architecture: NozzleArchitecture;
  expansion_ratio: number;
  truncation_fraction: number;
  outer_lip_radius_m: number;
  throat_gap_m: number;
  throat_cant_angle_deg: number;
  design_mach: number;
  full_spike_length_m: number;
  truncated_spike_length_m: number;
  base_radius_m: number;
  sea_level_thrust_N: number;
  vacuum_thrust_N: number;
  base_bleed_thrust_sl_N: number;
  sea_level_cf: number;
  vacuum_cf: number;
  rao_sea_level_thrust_N: number;
  sl_thrust_gain_pct: number;
  contour_x_m?: number[];
  contour_r_m?: number[];
  altitude_km?: number[];
  F_aerospike_N?: number[];
  F_rao_bell_N?: number[];
  F_base_N?: number[];
}

export interface ClosureAnalysisPayload {
  closure_type: ClosureType;
  axial_blowoff_load_N: number;
  governing_safety_factor: number;
  passed: boolean;
  thread_pitch_m: number;
  engagement_length_m: number;
  thread_tensile_area_m2: number;
  internal_shear_area_m2: number;
  external_shear_area_m2: number;
  relief_undercut_width_m: number;
  galling_factor: number;
  galling_risk: boolean;
  screw_count: number;
  screw_diameter_m: number;
  edge_margin_m: number;
  bearing_stress_Pa: number;
  shear_stress_Pa: number;
  bolt_preload_N: number;
  bolt_preload_torque_Nm: number;
  joint_stiffness_ratio: number;
  gasket_seating_load_N: number;
  separation_margin: number;
  recommendation: string;
}

export interface CycleSchematicEdgePayload {
  source: string;
  target: string;
  stream_label: string;
  mass_flow_kg_s: number;
  pressure_Pa: number;
  temp_K: number;
}

export interface EngineCyclePayload {
  cycle: EngineCycle;
  propulsion_regime: PropulsionRegime;
  chamber_pressure_Pa: number;
  main_mdot_kg_s: number;
  ox_mdot_kg_s: number;
  fuel_mdot_kg_s: number;
  ox_pump_discharge_Pa: number;
  fuel_pump_discharge_Pa: number;
  ox_pump_power_W: number;
  fuel_pump_power_W: number;
  total_shaft_power_W: number;
  turbine_power_W: number;
  turbine_inlet_temp_K: number;
  ox_preburner_of: number | null;
  fuel_preburner_of: number | null;
  bleed_mdot_kg_s: number;
  bleed_mass_fraction: number;
  isp_main_s: number;
  isp_system_s: number;
  engine_dry_mass_kg: number;
  engine_thrust_to_weight: number;
  schematic_nodes: string[];
  schematic_edges: CycleSchematicEdgePayload[];
  summary: string;
}

export interface RunSummaryPayload {
  run_id: string;
  propulsion_regime?: PropulsionRegime;
  feed_architecture?: FeedArchitecture;
  nozzle_architecture?: NozzleArchitecture;
  status: string;
  impulse_class: string;
  t_s: number[];
  Pc_bar: number[];
  F_thrust_N: number[];
  Kn: number[];
  max_Pc_Pa?: number;
  total_impulse_Ns: number;
  specific_impulse_s?: number;
  dry_mass_kg: number;
  propellant_mass_fraction: number;
  S_vm_max_Pa: number;
  barlow_hoop_stress_Pa: number;
  allowable_stress_Pa: number;
  fos_actual: number;
  required_safety_factor: number;
  safety_margin: number;
  peak_stress_coords_m: [number, number, number];
  von_mises_min_pa: number;
  von_mises_max_pa: number;
  temp_min_k: number;
  temp_max_k: number;
  thermal_soak_margin: number;
  peak_casing_temp_K: number;
  peak_nozzle_temp_K: number;
  dfm_passed: boolean;
  dfm_profile: string;
  dfm_violations: string[];
  dfm_checks: DFMCheckItem[];
  mc_worst_case_fos: number;
  mc_nominal_fos: number;
  mc_sampled_fos: number[];
  mc_sampled_von_mises_mpa: number[];
  requirements?: Record<string, unknown>;
  artifacts: RunArtifactsMap;
  cfd?: NozzleCFDTelemetry | null;
  flight?: FlightMissionTelemetry | null;
  regen_cooling?: RegenCoolingTelemetry | null;
  liquid_injector?: LiquidInjectorTelemetry | null;
  hybrid_telemetry?: HybridTelemetryPayload | null;
  feed_network?: FeedNetworkPayload | null;
  turbopump?: TurbopumpPayload | null;
  aerospike?: AerospikeTelemetryPayload | null;
  closure?: ClosureAnalysisPayload | null;
  engine_cycle?: EngineCyclePayload | null;
}

export type TestStandState =
  | "IDLE"
  | "ARMED"
  | "IGNITION_DETECTED"
  | "POST_BURN_CALIBRATING"
  | "CALIBRATED"
  | "DISARMED";

export interface PredictedTwinEnvelopePayload {
  design_run_id: string | null;
  t_s: number[];
  pc_pred_bar: number[];
  pc_lower_2sigma_bar: number[];
  pc_upper_2sigma_bar: number[];
  thrust_pred_N: number[];
  thrust_lower_2sigma_N: number[];
  thrust_upper_2sigma_N: number[];
  t_throat_pred_K: number[];
  t_throat_lower_2sigma_K: number[];
  t_throat_upper_2sigma_K: number[];
  surrogate_rel_sigma: number;
  burn_time_pred_s: number;
}

export interface DAQAnomalyEvent {
  warning_type: string;
  severity: string;
  t_rel_s: number;
  observed_value: number;
  limit_value: number;
  units: string;
  message: string;
}

export interface DAQCalibrationSummary {
  test_run_id: string;
  design_run_id: string | null;
  calibration_version: string;
  a_prior: number;
  n_prior: number;
  eta_c_star_prior: number;
  a_calibrated: number;
  n_calibrated: number;
  eta_c_star_calibrated: number;
  pressure_rmse_before_bar: number;
  pressure_rmse_after_bar: number;
  pressure_rmse_improvement_pct: number;
  thrust_rmse_before_N: number;
  thrust_rmse_after_N: number;
  thrust_rmse_improvement_pct: number;
  audited_runs: number;
  invalidated_runs: number;
  promoted_champions: number;
  committed_to_memory: boolean;
}

export interface DAQStreamSample {
  seq_no: number;
  t_s: number;
  t_rel_s: number | null;
  pc_bar: number;
  load_cell_N: number;
  tc_throat_K: number;
  tc_bulkhead_K: number;
  pc_pred_bar: number;
  thrust_pred_N: number;
  t_throat_pred_K: number;
  delta_Pc_bar: number;
  delta_F_N: number;
  delta_T_K: number;
}

export interface DAQStreamFrame {
  test_run_id: string;
  state: TestStandState;
  packet_count: number;
  effective_hz: number;
  stream_finished: boolean;
  samples: DAQStreamSample[];
  latest: DAQStreamSample | null;
  anomalies: DAQAnomalyEvent[];
  total_anomalies: number;
  calibration_summary: DAQCalibrationSummary | null;
}

export interface DAQStartResponse {
  test_run_id: string;
  design_run_id: string | null;
  transport: "replay" | "serial" | "udp";
  state: TestStandState;
  ws_url: string;
  sample_rate_hz: number;
  udp_bound_port: number | null;
  predicted_envelope: PredictedTwinEnvelopePayload;
}

export interface RunProgressEvent {
  run_id: string;
  stage: string;
  progress_pct: number;
  log_line: string;
  intermediate_metrics: Record<string, unknown>;
  status: string;
}

export interface DesignRunItem {
  run_id: string;
  timestamp: string;
  parent_run_id: string | null;
  calibration_version: string;
  status: string;
  fea_iterations: number;
  wall_clock_s: number;
  thermal_soak_margin: number;
  dfm_passed: boolean;
  dfm_profile: string;
  requirements: Record<string, unknown>;
  geometry_params: Record<string, number>;
  solved_metrics: Record<string, number>;
}

export interface ChampionItem {
  impulse_class: string;
  run_id: string;
  propellant_mass_fraction: number;
  specific_impulse_s: number;
  total_impulse_Ns: number;
  dry_mass_kg: number;
  propellant_mass_kg: number;
  step_path: string;
  report_path: string;
  promoted_at_utc: string;
}

export interface ShapeKernelCrownPayload {
  crown_id: string;
  glb_url: string;
  enclosed_volume_cm3: number;
  vertex_count: number;
  triangle_count: number;
  overhang_area_pct: number;
  min_wall_thickness_mm: number;
  trapped_pocket_count: number;
  dfm_passed: boolean;
  ox_manifold_inlet_area_mm2: number;
  ox_manifold_tail_area_mm2: number;
  fuel_manifold_inlet_area_mm2: number;
  rib_helix_angle_deg: number;
}

export interface PicoGKKernelDfmPayload {
  overhang_area_pct: number;
  min_wall_thickness_mm: number;
  trapped_pocket_count: number;
  max_overhang_angle_deg: number;
  mesh_overhang_pct: number;
  dfm_passed: boolean;
}

export interface PicoGKKernelFemPayload {
  s_vm_max_pa: number;
  s_vm_p99_pa: number;
  allowable_stress_pa: number;
  fos_actual: number;
  max_temp_k: number;
  min_temp_k: number;
  max_displacement_m: number;
  cell_count: number;
  converged: boolean;
  elapsed_ms: number;
}

export interface MonolithicSynthesisPayload {
  synthesis_id: string;
  preset_name: string;
  propulsion_regime: PropulsionRegime;
  nozzle_architecture: NozzleArchitecture;
  propellant_pair_id: string;
  chamber_pressure_Pa: number;
  avg_thrust_N: number;
  specific_impulse_s: number;
  mdot_total_kg_s: number;
  of_ratio: number;
  injector: {
    delta_p_inj_Pa: number;
    stiffness_ratio: number;
    orifice_d_ox_mm: number;
    orifice_d_fuel_mm: number;
  };
  regen_cooling: {
    peak_hot_wall_temp_K: number;
    coolant_outlet_temp_K: number;
    coolant_pressure_drop_Pa: number;
    thermal_margin_ok: boolean;
  };
  aerospike: {
    sl_thrust_gain_pct: number;
    truncation_fraction: number | null;
    expansion_ratio: number | null;
  } | null;
  curves: {
    t_s: number[];
    Pc_bar: number[];
    F_thrust_N: number[];
  };
  engine_cycle: EngineCyclePayload | null;
  kernel: PicoGKVoxelKernelPayload;
}

export interface QualificationPackPayload {
  pack_id: string;
  zip_url: string;
  blueprint_pdf_light_url: string;
  blueprint_pdf_dark_url: string;
  blueprint_dxf_url: string;
  blueprint_svg_urls: string[];
  cht_plot_url: string;
  redline_h_url: string;
  fmea_status: string;
  cg_z_from_injector_mm: number;
  archive_entries: string[];
}

export interface PicoGKVoxelKernelPayload {
  artifact_id: string;
  pico_id: string;
  kernel_mode: GeometryKernelMode;
  backend_used: string;
  picogk_native_loaded: boolean;
  preset: PicoGKPreset;
  glb_url: string;
  vdb_url: string | null;
  vertex_count: number;
  triangle_count: number;
  enclosed_volume_cm3: number;
  voxel_size_mm: number;
  part_names: string[];
  dfm: PicoGKKernelDfmPayload;
  fem: PicoGKKernelFemPayload | null;
  elapsed_ms: number;
}

export interface MonolithicSynthesisPayload {
  synthesis_id: string;
  preset_name: string;
  propulsion_regime: PropulsionRegime;
  nozzle_architecture: NozzleArchitecture;
  propellant_pair_id: string;
  chamber_pressure_Pa: number;
  avg_thrust_N: number;
  specific_impulse_s: number;
  mdot_total_kg_s: number;
  of_ratio: number;
  injector: {
    delta_p_inj_Pa: number;
    stiffness_ratio: number;
    orifice_d_ox_mm: number;
    orifice_d_fuel_mm: number;
  };
  regen_cooling: {
    peak_hot_wall_temp_K: number;
    coolant_outlet_temp_K: number;
    coolant_pressure_drop_Pa: number;
    thermal_margin_ok: boolean;
  };
  aerospike: {
    sl_thrust_gain_pct: number;
    truncation_fraction: number | null;
    expansion_ratio: number | null;
  } | null;
  curves: {
    t_s: number[];
    Pc_bar: number[];
    F_thrust_N: number[];
  };
  engine_cycle: EngineCyclePayload | null;
  kernel: PicoGKVoxelKernelPayload;
}

export interface QualificationPackPayload {
  pack_id: string;
  zip_url: string;
  blueprint_pdf_light_url: string;
  blueprint_pdf_dark_url: string;
  blueprint_dxf_url: string;
  blueprint_svg_urls: string[];
  cht_plot_url: string;
  redline_h_url: string;
  fmea_status: string;
  cg_z_from_injector_mm: number;
  archive_entries: string[];
}
