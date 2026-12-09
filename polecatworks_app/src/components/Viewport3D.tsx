import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import "@react-three/fiber";
import { Canvas, useFrame } from "@react-three/fiber";
import {
  GizmoHelper,
  GizmoViewport,
  Grid,
  Html,
  OrbitControls,
} from "@react-three/drei";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import * as THREE from "three";
import { GLTFLoader, type GLTF } from "three/examples/jsm/loaders/GLTFLoader.js";
import {
  Eye,
  EyeOff,
  Flame,
  Layers,
  RotateCcw,
  Scissors,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import {
  NozzleArchitecture,
  PartName,
  PartVisibility,
  PropulsionRegime,
  RunSummaryPayload,
  StressPalette,
  ViewportDisplayMode,
} from "../types/polecat";

interface Viewport3DProps {
  apiBase: string;
  runId: string | null;
  summary: RunSummaryPayload | null;
  casingMaterialId: string;
  outerDiameterMm: number;
  throatConvDeg: number;
  propulsionRegime?: PropulsionRegime;
  nozzleArchitecture?: NozzleArchitecture;
  aerospikeTruncationPct?: number;
  coolantChannelCount?: number;
  helicalTwistDeg?: number;
  customGlbUrl?: string | null;
  customTitle?: string | null;
}

interface ParsedPartMesh {
  name: PartName;
  geometry: THREE.BufferGeometry;
}

const SOLID_PART_LABELS: Record<
  "forward_bulkhead" | "casing" | "nozzle" | "aft_ring",
  string
> = {
  forward_bulkhead: "Fwd Bulkhead",
  casing: "Casing Tube",
  nozzle: "De Laval Nozzle",
  aft_ring: "Aft Ring",
};

const LIQUID_PART_LABELS: Record<
  "injector_plate" | "regen_liner" | "cooling_channels",
  string
> = {
  injector_plate: "Injector Plate",
  regen_liner: "Regen Chamber",
  cooling_channels: "Cooling Channels",
};

const TURBOPUMP_PART_LABELS: Record<"impeller" | "volute", string> = {
  impeller: "Centrifugal Impeller",
  volute: "Spiral Volute",
};

const AEROSPIKE_PART_LABELS: Record<
  "outer_cowl" | "central_spike" | "spike_channels" | "coax_return",
  string
> = {
  outer_cowl: "Outer Cowl",
  central_spike: "MOC Central Spike",
  spike_channels: "Coolant Channels",
  coax_return: "Coax Return Tube",
};

const EXPLODE_AXIAL_FACTORS: Record<PartName, number> = {
  forward_bulkhead: -0.09,
  casing: 0.0,
  nozzle: 0.085,
  aft_ring: 0.145,
  injector_plate: -0.08,
  regen_liner: 0.0,
  cooling_channels: 0.02,
  outer_jacket: 0.04,
  impeller: -0.025,
  volute: 0.025,
  outer_cowl: -0.02,
  central_spike: 0.03,
  spike_channels: 0.0,
  coax_return: -0.04,
};

const HEATMAP_VERTEX_SHADER = `
  attribute float aScalar;
  varying float vScalar;
  varying vec3 vNormalView;
  varying vec3 vViewPos;
  #include <common>
  #include <clipping_planes_pars_vertex>
  void main() {
    vScalar = aScalar;
    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
    vViewPos = -mvPosition.xyz;
    vNormalView = normalize(normalMatrix * normal);
    gl_Position = projectionMatrix * mvPosition;
    #include <clipping_planes_vertex>
  }
`;

const HEATMAP_FRAGMENT_SHADER = `
  uniform float uMin;
  uniform float uMax;
  uniform int uPalette; // 0 = Turbo, 1 = Viridis, 2 = Inferno
  varying float vScalar;
  varying vec3 vNormalView;
  varying vec3 vViewPos;
  #include <common>
  #include <clipping_planes_pars_fragment>

  vec3 turboColormap(float t) {
    const vec4 rVec = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
    const vec4 gVec = vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
    const vec4 bVec = vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
    const vec2 r2 = vec2(-152.94239396, 59.28637943);
    const vec2 g2 = vec2(4.27729857, 2.82956604);
    const vec2 b2 = vec2(-89.90310912, 27.34824973);
    vec4 v4 = vec4(1.0, t, t * t, t * t * t);
    vec2 v2 = v4.zw * v4.z;
    return clamp(vec3(
      dot(v4, rVec) + dot(v2, r2),
      dot(v4, gVec) + dot(v2, g2),
      dot(v4, bVec) + dot(v2, b2)
    ), 0.0, 1.0);
  }

  vec3 viridisColormap(float t) {
    vec3 c0 = vec3(0.267, 0.005, 0.329);
    vec3 c1 = vec3(0.230, 0.322, 0.545);
    vec3 c2 = vec3(0.128, 0.567, 0.551);
    vec3 c3 = vec3(0.369, 0.789, 0.383);
    vec3 c4 = vec3(0.993, 0.906, 0.144);
    float s = t * 4.0;
    if (s < 1.0) return mix(c0, c1, s);
    if (s < 2.0) return mix(c1, c2, s - 1.0);
    if (s < 3.0) return mix(c2, c3, s - 2.0);
    return mix(c3, c4, s - 3.0);
  }

  vec3 infernoColormap(float t) {
    vec3 c0 = vec3(0.015, 0.010, 0.080);
    vec3 c1 = vec3(0.341, 0.062, 0.429);
    vec3 c2 = vec3(0.735, 0.216, 0.330);
    vec3 c3 = vec3(0.978, 0.558, 0.035);
    vec3 c4 = vec3(0.988, 0.998, 0.645);
    float s = t * 4.0;
    if (s < 1.0) return mix(c0, c1, s);
    if (s < 2.0) return mix(c1, c2, s - 1.0);
    if (s < 3.0) return mix(c2, c3, s - 2.0);
    return mix(c3, c4, s - 3.0);
  }

  void main() {
    #include <clipping_planes_fragment>
    float t = clamp((vScalar - uMin) / max(1e-6, uMax - uMin), 0.0, 1.0);
    vec3 baseCol = uPalette == 0
      ? turboColormap(t)
      : (uPalette == 1 ? viridisColormap(t) : infernoColormap(t));

    vec3 n = normalize(vNormalView);
    if (!gl_FrontFacing) n = -n;
    vec3 l1 = normalize(vec3(0.55, 0.80, 0.65));
    vec3 l2 = normalize(vec3(-0.60, -0.30, 0.50));
    vec3 v = normalize(vViewPos);
    float diff = 0.55 * max(dot(n, l1), 0.0) + 0.25 * max(dot(n, l2), 0.0) + 0.32;
    vec3 h = normalize(l1 + v);
    float spec = 0.22 * pow(max(dot(n, h), 0.0), 28.0);
    gl_FragColor = vec4(baseCol * diff + vec3(spec), 1.0);
  }
`;

function buildProceduralFallbackParts(
  outerDiameterMm: number,
  throatConvDeg: number
): ParsedPartMesh[] {
  const rOut = Math.max(0.02, outerDiameterMm * 0.5e-3);
  const rIn = rOut * 0.86;
  const rThroat = rIn * 0.36;
  const rExit = rIn * 0.78;
  const zMid = 0.14;

  const populateScalarAttrs = (
    geom: THREE.BufferGeometry,
    partName: PartName
  ): THREE.BufferGeometry => {
    const pos = geom.getAttribute("position");
    const n = pos.count;
    const vm = new Float32Array(n);
    const tk = new Float32Array(n);
    for (let i = 0; i < n; i += 1) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      const z = pos.getZ(i);
      const r = Math.hypot(x, y);
      const rFrac = Math.min(1, Math.max(0, (r - rThroat) / Math.max(1e-4, rOut - rThroat)));
      const grooveBoost =
        partName === "casing" && (Math.abs(z - 0.03) < 0.015 || Math.abs(z - 0.23) < 0.015)
          ? 1.32
          : 1.0;
      vm[i] = 8.4e7 * (1.15 - 0.3 * rFrac) * grooveBoost;
      tk[i] =
        partName === "nozzle"
          ? 480 + 700 * (1.0 - rFrac)
          : 325 + 48 * (1.0 - rFrac);
    }
    geom.setAttribute("_von_mises_pa", new THREE.BufferAttribute(vm, 1));
    geom.setAttribute("_temp_k", new THREE.BufferAttribute(tk, 1));
    return geom;
  };

  // Hollow cylindrical casing via Lathe around Y rotated to Z
  const buildLatheZ = (ptsRZ: [number, number][]): THREE.BufferGeometry => {
    const vecs = ptsRZ.map(([r, z]) => new THREE.Vector2(r, z));
    const g = new THREE.LatheGeometry(vecs, 56);
    g.rotateX(Math.PI / 2);
    g.computeVertexNormals();
    return g;
  };

  const casing = populateScalarAttrs(
    buildLatheZ([
      [rIn, 0.0],
      [rOut, 0.0],
      [rOut, 0.25],
      [rIn, 0.25],
      [rIn, 0.0],
    ]),
    "casing"
  );

  const bulkhead = populateScalarAttrs(
    buildLatheZ([
      [0.004, -0.025],
      [rOut, -0.025],
      [rOut, 0.0],
      [rIn * 0.98, 0.0],
      [rIn * 0.98, 0.024],
      [0.004, 0.024],
      [0.004, -0.025],
    ]),
    "forward_bulkhead"
  );

  const convLen = Math.max(0.012, (rIn - rThroat) / Math.tan((throatConvDeg * Math.PI) / 180));
  const zThroat = 0.21 + convLen;
  const nozzle = populateScalarAttrs(
    buildLatheZ([
      [rIn * 0.96, 0.21],
      [rThroat, zThroat],
      [rExit, zThroat + 0.048],
      [rExit + 0.004, zThroat + 0.048],
      [rIn * 0.98, 0.245],
      [rIn * 0.98, 0.21],
      [rIn * 0.96, 0.21],
    ]),
    "nozzle"
  );

  const aftRing = populateScalarAttrs(
    buildLatheZ([
      [rIn * 0.74, 0.232],
      [rIn * 0.98, 0.232],
      [rIn * 0.98, 0.249],
      [rIn * 0.74, 0.249],
      [rIn * 0.74, 0.232],
    ]),
    "aft_ring"
  );

  const parts: ParsedPartMesh[] = [
    { name: "forward_bulkhead", geometry: bulkhead },
    { name: "casing", geometry: casing },
    { name: "nozzle", geometry: nozzle },
    { name: "aft_ring", geometry: aftRing },
  ];
  for (const p of parts) {
    p.geometry.translate(0, 0, -zMid);
  }
  return parts;
}

function buildLiquidFallbackParts(
  outerDiameterMm: number,
  throatConvDeg: number,
  coolantChannelCount: number,
  helicalTwistDeg: number
): ParsedPartMesh[] {
  const rOut = Math.max(0.028, outerDiameterMm * 0.42e-3);
  const rChamb = rOut * 0.72;
  const rThroat = rChamb * 0.42;
  const rExit = rChamb * 0.84;
  const lChamb = 0.125;
  const zMid = 0.10;
  const convLen = Math.max(0.014, (rChamb - rThroat) / Math.tan((throatConvDeg * Math.PI) / 180));
  const zThroat = lChamb + convLen;
  const zExit = zThroat + 0.055;

  const rProfile = (z: number): number => {
    if (z <= lChamb) return rChamb;
    if (z <= zThroat) {
      const f = (z - lChamb) / Math.max(1e-5, zThroat - lChamb);
      return rChamb + f * (rThroat - rChamb);
    }
    const f = (z - zThroat) / Math.max(1e-5, zExit - zThroat);
    return rThroat + Math.pow(f, 0.85) * (rExit - rThroat);
  };

  const buildLatheZ = (ptsRZ: [number, number][]): THREE.BufferGeometry => {
    const vecs = ptsRZ.map(([r, z]) => new THREE.Vector2(r, z));
    const g = new THREE.LatheGeometry(vecs, 52);
    g.rotateX(Math.PI / 2);
    g.computeVertexNormals();
    return g;
  };

  const populateScalar = (geom: THREE.BufferGeometry, isCoolant: boolean) => {
    const pos = geom.getAttribute("position");
    const n = pos.count;
    const vm = new Float32Array(n);
    const tk = new Float32Array(n);
    for (let i = 0; i < n; i += 1) {
      const z = pos.getZ(i);
      const throatWeight = Math.exp(-Math.pow((z - zThroat) / 0.025, 2));
      vm[i] = isCoolant ? 3.5e7 : 8.5e7 * (1.0 + 0.35 * throatWeight);
      tk[i] = isCoolant ? 320 + 95 * (1 - z / zExit) : 520 + 420 * throatWeight;
    }
    geom.setAttribute("_von_mises_pa", new THREE.BufferAttribute(vm, 1));
    geom.setAttribute("_temp_k", new THREE.BufferAttribute(tk, 1));
    return geom;
  };

  const wallT = 0.0055;
  const chamberPts: [number, number][] = [];
  const steps = 16;
  for (let i = 0; i <= steps; i += 1) {
    const z = (zExit * i) / steps;
    chamberPts.push([rProfile(z), z]);
  }
  for (let i = steps; i >= 0; i -= 1) {
    const z = (zExit * i) / steps;
    chamberPts.push([rProfile(z) + wallT, z]);
  }
  if (chamberPts[0]) {
    chamberPts.push(chamberPts[0]);
  }
  const liner = populateScalar(buildLatheZ(chamberPts), false);

  const injector = populateScalar(
    buildLatheZ([
      [0.002, -0.018],
      [rChamb + wallT + 0.006, -0.018],
      [rChamb + wallT + 0.006, 0.0],
      [0.002, 0.0],
      [0.002, -0.018],
    ]),
    false
  );

  // Merge procedural helical cooling channel strips for live 3D cutaway visualization
  const nShow = Math.min(28, Math.max(12, coolantChannelCount));
  const twistRad = (helicalTwistDeg * Math.PI) / 180;
  const chPositions: number[] = [];
  const chIndices: number[] = [];
  const zSegs = 20;
  for (let c = 0; c < nShow; c += 1) {
    const theta0 = (2 * Math.PI * c) / nShow;
    let theta = theta0;
    const baseVert = chPositions.length / 3;
    for (let k = 0; k <= zSegs; k += 1) {
      const z = 0.008 + ((zExit - 0.014) * k) / zSegs;
      const rIn = rProfile(z) + 0.0012;
      if (k > 0) {
        const dz = (zExit - 0.014) / zSegs;
        theta += (dz * Math.tan(twistRad)) / Math.max(0.008, rIn);
      }
      const hw = 0.0008;
      const hh = 0.0014;
      const ct = Math.cos(theta);
      const st = Math.sin(theta);
      const nx = -st;
      const ny = ct;
      const pts: [number, number, number][] = [
        [rIn * ct - hw * nx, rIn * st - hw * ny, z],
        [(rIn + hh) * ct - hw * nx, (rIn + hh) * st - hw * ny, z],
        [(rIn + hh) * ct + hw * nx, (rIn + hh) * st + hw * ny, z],
        [rIn * ct + hw * nx, rIn * st + hw * ny, z],
      ];
      for (const p of pts) {
        chPositions.push(p[0], p[1], p[2]);
      }
      if (k > 0) {
        const prev = baseVert + (k - 1) * 4;
        const curr = baseVert + k * 4;
        for (let s = 0; s < 4; s += 1) {
          const sn = (s + 1) % 4;
          chIndices.push(prev + s, curr + s, curr + sn, prev + s, curr + sn, prev + sn);
        }
      }
    }
  }
  const chGeom = new THREE.BufferGeometry();
  chGeom.setAttribute("position", new THREE.Float32BufferAttribute(chPositions, 3));
  chGeom.setIndex(chIndices);
  chGeom.computeVertexNormals();
  populateScalar(chGeom, true);

  const parts: ParsedPartMesh[] = [
    { name: "injector_plate", geometry: injector },
    { name: "regen_liner", geometry: liner },
    { name: "cooling_channels", geometry: chGeom },
  ];
  for (const p of parts) {
    p.geometry.translate(0, 0, -zMid);
  }
  return parts;
}

function buildAerospikeFallbackParts(
  outerDiameterMm: number,
  truncPct: number
): ParsedPartMesh[] {
  const rCowlOut = Math.max(0.035, outerDiameterMm * 0.5e-3);
  const rLip = rCowlOut * 0.78;
  const rSpike0 = rLip * 0.86;
  const rCoax = rLip * 0.14;
  const zLip = 0.065;
  const fullL = rLip * 2.1;
  const zTip = zLip + (truncPct / 100) * fullL;
  const rBase = Math.max(rCoax + 0.005, rSpike0 * (1.0 - (truncPct / 100) * 0.82));

  const buildLatheZ = (ptsRZ: [number, number][]): THREE.BufferGeometry => {
    const vecs = ptsRZ.map(([r, z]) => new THREE.Vector2(r, z));
    const g = new THREE.LatheGeometry(vecs, 56);
    g.rotateX(Math.PI / 2);
    g.computeVertexNormals();
    return g;
  };

  const populateScalar = (geom: THREE.BufferGeometry, tempNom: number) => {
    const pos = geom.getAttribute("position");
    const n = pos.count;
    const vm = new Float32Array(n);
    const tk = new Float32Array(n);
    for (let i = 0; i < n; i += 1) {
      const z = pos.getZ(i);
      const tf = Math.exp(-Math.pow((z - zLip) / 0.025, 2));
      vm[i] = 9.0e7 * (0.85 + 0.35 * tf);
      tk[i] = tempNom + 260 * tf;
    }
    geom.setAttribute("_von_mises_pa", new THREE.BufferAttribute(vm, 1));
    geom.setAttribute("_temp_k", new THREE.BufferAttribute(tk, 1));
    return geom;
  };

  const outerCowl = populateScalar(
    buildLatheZ([
      [rLip + 0.006, 0.0],
      [rLip + 0.006, 0.042],
      [rLip, zLip],
      [rLip + 0.005, zLip],
      [rCowlOut, 0.042],
      [rCowlOut, 0.0],
      [rLip + 0.006, 0.0],
    ]),
    620
  );

  const spikePts: [number, number][] = [
    [rCoax, 0.0],
    [rSpike0 - 0.004, 0.0],
    [rSpike0 - 0.004, 0.042],
    [rSpike0, zLip],
  ];
  for (let k = 1; k <= 8; k += 1) {
    const f = k / 8;
    const z = zLip + f * (zTip - zLip);
    const r = rSpike0 + Math.pow(f, 0.72) * (rBase - rSpike0);
    spikePts.push([r, z]);
  }
  spikePts.push([rCoax, zTip], [rCoax, 0.0]);
  const centralSpike = populateScalar(buildLatheZ(spikePts), 860);

  const coaxReturn = populateScalar(
    buildLatheZ([
      [0.0005, 0.0],
      [rCoax * 0.92, 0.0],
      [rCoax * 0.92, zTip - 0.003],
      [0.0005, zTip - 0.003],
      [0.0005, 0.0],
    ]),
    385
  );

  // Conformal helical spike skin coolant strips
  const chPositions: number[] = [];
  const chIndices: number[] = [];
  const nCh = 16;
  for (let c = 0; c < nCh; c += 1) {
    const th0 = (2 * Math.PI * c) / nCh;
    const baseV = chPositions.length / 3;
    for (let k = 0; k <= 10; k += 1) {
      const f = k / 10;
      const z = 0.008 + f * (zTip - 0.012);
      const rSurf =
        z < zLip
          ? rSpike0 - 0.0045
          : rSpike0 + Math.pow((z - zLip) / Math.max(1e-4, zTip - zLip), 0.72) * (rBase - rSpike0);
      const rIn = rSurf - 0.0028;
      const rOut = rSurf - 0.0014;
      const th = th0 + f * 0.32;
      const ct = Math.cos(th);
      const st = Math.sin(th);
      const nx = -st;
      const ny = ct;
      const hw = 0.0008;
      const quad: [number, number, number][] = [
        [rIn * ct - hw * nx, rIn * st - hw * ny, z],
        [rOut * ct - hw * nx, rOut * st - hw * ny, z],
        [rOut * ct + hw * nx, rOut * st + hw * ny, z],
        [rIn * ct + hw * nx, rIn * st + hw * ny, z],
      ];
      for (const q of quad) chPositions.push(q[0], q[1], q[2]);
      if (k > 0) {
        const p = baseV + (k - 1) * 4;
        const n = baseV + k * 4;
        for (let s = 0; s < 4; s += 1) {
          const sn = (s + 1) % 4;
          chIndices.push(p + s, n + s, n + sn, p + s, n + sn, p + sn);
        }
      }
    }
  }
  const chGeom = new THREE.BufferGeometry();
  chGeom.setAttribute("position", new THREE.Float32BufferAttribute(chPositions, 3));
  chGeom.setIndex(chIndices);
  chGeom.computeVertexNormals();
  populateScalar(chGeom, 360);

  const zMid = 0.5 * zTip;
  const parts: ParsedPartMesh[] = [
    { name: "outer_cowl", geometry: outerCowl },
    { name: "central_spike", geometry: centralSpike },
    { name: "spike_channels", geometry: chGeom },
    { name: "coax_return", geometry: coaxReturn },
  ];
  for (const p of parts) {
    p.geometry.translate(0, 0, -zMid);
  }
  return parts;
}

function normalizePartName(rawName: string): PartName | null {
  const lower = rawName.toLowerCase();
  if (lower.includes("outer_cowl")) return "outer_cowl";
  if (lower.includes("central_spike")) return "central_spike";
  if (lower.includes("spike_channel")) return "spike_channels";
  if (lower.includes("coax_return")) return "coax_return";
  if (lower.includes("impeller")) return "impeller";
  if (lower.includes("volute")) return "volute";
  if (lower.includes("wet_fluid") || lower.includes("cooling_channel")) return "cooling_channels";
  if (lower.includes("injector")) return "injector_plate";
  if (
    lower.includes("monolithic_body") ||
    lower.includes("inlet_port") ||
    lower.includes("gimbal_lug")
  ) {
    return "outer_cowl";
  }
  if (lower.includes("regen") || lower.includes("liner")) return "regen_liner";
  if (lower.includes("jacket")) return "outer_jacket";
  if (lower.includes("forward") || lower.includes("bulkhead")) return "forward_bulkhead";
  if (lower.includes("aft") || lower.includes("ring")) return "aft_ring";
  if (lower.includes("nozzle")) return "nozzle";
  if (lower.includes("casing")) return "casing";
  return null;
}

interface HotspotBeaconProps {
  position: [number, number, number];
  stressMpa: number;
  fosActual: number;
  visible: boolean;
}

const HotspotBeacon: React.FC<HotspotBeaconProps> = ({
  position,
  stressMpa,
  fosActual,
  visible,
}) => {
  const meshRef = useRef<THREE.Mesh | null>(null);
  useFrame(({ clock }) => {
    if (!meshRef.current) return;
    const s = 1.0 + 0.25 * Math.sin(clock.getElapsedTime() * 4.5);
    meshRef.current.scale.set(s, s, s);
  });

  if (!visible) return null;
  return (
    <group position={position}>
      <mesh ref={meshRef}>
        <sphereGeometry args={[0.0045, 20, 20]} />
        <meshBasicMaterial color="#EF4444" toneMapped={false} />
      </mesh>
      <Html distanceFactor={0.45} position={[0.01, 0.015, 0]}>
        <div className="pointer-events-none whitespace-nowrap rounded border border-red-500/70 bg-[#000000]/95 px-2 py-1 font-telemetry text-[10px] text-slate-100 shadow-lg">
          <div className="font-bold text-red-400">PEAK S_vm: {stressMpa.toFixed(1)} MPa</div>
          <div className="text-sky-300">FoS_actual: {fosActual.toFixed(2)}</div>
        </div>
      </Html>
    </group>
  );
};

interface MotorSceneProps {
  parts: ParsedPartMesh[];
  zOffsetCenter: number;
  displayMode: ViewportDisplayMode;
  stressPalette: StressPalette;
  casingMaterialId: string;
  partVisibility: PartVisibility;
  explodeFraction: number;
  outerXrayOpacity: number;
  clippingPlanes: THREE.Plane[];
  scalarRange: { min: number; max: number };
  peakCoordsLocal: [number, number, number];
  peakStressMpa: number;
  fosActual: number;
}

const OUTER_XRAY_PARTS = new Set<PartName>([
  "casing",
  "outer_cowl",
  "outer_jacket",
  "regen_liner",
]);

const MotorSceneContent: React.FC<MotorSceneProps> = ({
  parts,
  zOffsetCenter,
  displayMode,
  stressPalette,
  casingMaterialId,
  partVisibility,
  explodeFraction,
  outerXrayOpacity,
  clippingPlanes,
  scalarRange,
  peakCoordsLocal,
  peakStressMpa,
  fosActual,
}) => {
  const pbrMaterials = useMemo(() => {
    const isSS = casingMaterialId === "SS_304L";
    const isInc = casingMaterialId === "Inconel_625";
    const isXray = outerXrayOpacity < 0.99;
    const casingMat = new THREE.MeshStandardMaterial({
      color: isSS ? "#94A3B8" : isInc ? "#A8A29E" : "#CBD5E1",
      metalness: 0.88,
      roughness: isSS ? 0.34 : 0.24,
      transparent: isXray,
      opacity: outerXrayOpacity,
      depthWrite: !isXray,
      side: THREE.DoubleSide,
      clippingPlanes,
      clipShadows: true,
    });
    const nozzleMat = new THREE.MeshStandardMaterial({
      color: "#27272A",
      metalness: 0.25,
      roughness: 0.78,
      side: THREE.DoubleSide,
      clippingPlanes,
      clipShadows: true,
    });
    const bulkheadMat = new THREE.MeshStandardMaterial({
      color: "#8B5CF6",
      metalness: 0.84,
      roughness: 0.28,
      side: THREE.DoubleSide,
      clippingPlanes,
      clipShadows: true,
    });
    const aftMat = new THREE.MeshStandardMaterial({
      color: "#10B981",
      metalness: 0.86,
      roughness: 0.30,
      side: THREE.DoubleSide,
      clippingPlanes,
      clipShadows: true,
    });
    const topoSolidMat = new THREE.MeshStandardMaterial({
      color: "#38BDF8",
      metalness: 0.72,
      roughness: 0.32,
      side: THREE.DoubleSide,
      clippingPlanes,
    });
    const topoWireMat = new THREE.MeshBasicMaterial({
      color: "#E0F2FE",
      wireframe: true,
      transparent: true,
      opacity: 0.28,
      clippingPlanes,
    });
    const ghostMat = new THREE.MeshStandardMaterial({
      color: "#475569",
      metalness: 0.4,
      roughness: 0.6,
      transparent: true,
      opacity: 0.14,
      depthWrite: false,
      side: THREE.DoubleSide,
      clippingPlanes,
    });
    const isOuterTrans = outerXrayOpacity < 0.99;
    const regenLinerMat = new THREE.MeshStandardMaterial({
      color: "#D97706",
      metalness: 0.86,
      roughness: 0.28,
      transparent: true,
      opacity: Math.min(0.68, outerXrayOpacity),
      depthWrite: false,
      side: THREE.DoubleSide,
      clippingPlanes,
      clipShadows: true,
    });
    const coolingChannelsMat = new THREE.MeshStandardMaterial({
      color: "#38BDF8",
      emissive: "#0284C7",
      emissiveIntensity: 0.45,
      metalness: 0.3,
      roughness: 0.25,
      side: THREE.DoubleSide,
      clippingPlanes,
    });
    const outerJacketMat = new THREE.MeshStandardMaterial({
      color: "#94A3B8",
      metalness: 0.85,
      roughness: 0.35,
      transparent: isOuterTrans,
      opacity: outerXrayOpacity,
      depthWrite: !isOuterTrans,
      side: THREE.DoubleSide,
      clippingPlanes,
    });
    const injectorPlateMat = new THREE.MeshStandardMaterial({
      color: "#CBD5E1",
      metalness: 0.9,
      roughness: 0.22,
      side: THREE.DoubleSide,
      clippingPlanes,
    });
    const impellerMat = new THREE.MeshStandardMaterial({
      color: "#F59E0B",
      metalness: 0.88,
      roughness: 0.20,
      side: THREE.DoubleSide,
      clippingPlanes,
      clipShadows: true,
    });
    const voluteMat = new THREE.MeshStandardMaterial({
      color: "#94A3B8",
      metalness: 0.84,
      roughness: 0.30,
      transparent: true,
      opacity: 0.65,
      side: THREE.DoubleSide,
      clippingPlanes,
    });
    const outerCowlMat = new THREE.MeshStandardMaterial({
      color: "#94A3B8",
      metalness: 0.84,
      roughness: 0.28,
      transparent: true,
      opacity: Math.min(0.78, outerXrayOpacity),
      depthWrite: false,
      side: THREE.DoubleSide,
      clippingPlanes,
    });
    const centralSpikeMat = new THREE.MeshStandardMaterial({
      color: "#D97706",
      metalness: 0.88,
      roughness: 0.24,
      transparent: true,
      opacity: 0.75,
      side: THREE.DoubleSide,
      clippingPlanes,
      clipShadows: true,
    });
    const spikeChannelsMat = new THREE.MeshStandardMaterial({
      color: "#38BDF8",
      emissive: "#0284C7",
      emissiveIntensity: 0.45,
      metalness: 0.3,
      roughness: 0.25,
      side: THREE.DoubleSide,
      clippingPlanes,
    });
    const coaxReturnMat = new THREE.MeshStandardMaterial({
      color: "#0EA5E9",
      emissive: "#0369A1",
      emissiveIntensity: 0.55,
      metalness: 0.4,
      roughness: 0.25,
      side: THREE.DoubleSide,
      clippingPlanes,
    });
    return {
      casing: casingMat,
      nozzle: nozzleMat,
      forward_bulkhead: bulkheadMat,
      aft_ring: aftMat,
      regen_liner: regenLinerMat,
      cooling_channels: coolingChannelsMat,
      outer_jacket: outerJacketMat,
      injector_plate: injectorPlateMat,
      impeller: impellerMat,
      volute: voluteMat,
      outer_cowl: outerCowlMat,
      central_spike: centralSpikeMat,
      spike_channels: spikeChannelsMat,
      coax_return: coaxReturnMat,
      topoSolidMat,
      topoWireMat,
      ghostMat,
    };
  }, [casingMaterialId, clippingPlanes, outerXrayOpacity]);

  const heatmapMaterial = useMemo(() => {
    const paletteCode =
      displayMode === "thermal" ? 2 : stressPalette === "viridis" ? 1 : 0;
    return new THREE.ShaderMaterial({
      vertexShader: HEATMAP_VERTEX_SHADER,
      fragmentShader: HEATMAP_FRAGMENT_SHADER,
      uniforms: {
        uMin: { value: scalarRange.min },
        uMax: { value: scalarRange.max },
        uPalette: { value: paletteCode },
      },
      side: THREE.DoubleSide,
      clipping: true,
      clippingPlanes,
    });
  }, [displayMode, stressPalette, scalarRange.min, scalarRange.max, clippingPlanes]);

  useEffect(() => {
    return () => {
      heatmapMaterial.dispose();
    };
  }, [heatmapMaterial]);

  // Populate active scalar buffer `aScalar` on each geometry when mode switches
  const preparedParts = useMemo(() => {
    const attrKeyPrimary =
      displayMode === "thermal" ? "_temp_k" : "_von_mises_pa";
    const attrKeyFallback =
      displayMode === "thermal" ? "temp_k" : "von_mises_pa";

    return parts.map((p) => {
      const g = p.geometry;
      const src =
        g.getAttribute(attrKeyPrimary) ??
        g.getAttribute(attrKeyFallback) ??
        g.getAttribute("position");
      const count = g.getAttribute("position").count;
      const arr = new Float32Array(count);
      if (src && src.itemSize === 1) {
        for (let i = 0; i < count; i += 1) {
          arr[i] = src.getX(i);
        }
      } else {
        arr.fill(scalarRange.min);
      }
      g.setAttribute("aScalar", new THREE.BufferAttribute(arr, 1));
      return p;
    });
  }, [parts, displayMode, scalarRange.min]);

  return (
    <group rotation={[0, Math.PI / 2, 0]} position={[0, 0.02, 0]}>
      <group position={[0, 0, -zOffsetCenter]}>
        {preparedParts.map((part) => {
          const isVisible =
            displayMode === "assembly" ? partVisibility[part.name] : true;
          if (!isVisible) return null;

          const zExplode =
            displayMode === "assembly"
              ? EXPLODE_AXIAL_FACTORS[part.name] * explodeFraction
              : 0;

          if (displayMode === "topology") {
            if (part.name === "forward_bulkhead") {
              return (
                <group key={part.name} position={[0, 0, zExplode]}>
                  <mesh geometry={part.geometry} material={pbrMaterials.topoSolidMat} />
                  <mesh geometry={part.geometry} material={pbrMaterials.topoWireMat} />
                </group>
              );
            }
            if (part.name === "casing") {
              return (
                <mesh
                  key={part.name}
                  geometry={part.geometry}
                  material={pbrMaterials.ghostMat}
                />
              );
            }
            return null;
          }

          const mat =
            displayMode === "stress" || displayMode === "thermal"
              ? heatmapMaterial
              : pbrMaterials[part.name];
          const renderOrderVal =
            OUTER_XRAY_PARTS.has(part.name) && outerXrayOpacity < 0.99 ? 10 : 1;

          return (
            <mesh
              key={part.name}
              geometry={part.geometry}
              material={mat}
              position={[0, 0, zExplode]}
              renderOrder={renderOrderVal}
            />
          );
        })}

        <HotspotBeacon
          position={peakCoordsLocal}
          stressMpa={peakStressMpa}
          fosActual={fosActual}
          visible={displayMode === "stress"}
        />
      </group>
    </group>
  );
};

export const Viewport3D: React.FC<Viewport3DProps> = ({
  apiBase,
  runId,
  summary,
  casingMaterialId,
  outerDiameterMm,
  throatConvDeg,
  propulsionRegime = "SOLID",
  nozzleArchitecture = "RAO_BELL",
  aerospikeTruncationPct = 32,
  coolantChannelCount = 32,
  helicalTwistDeg = 15.0,
  customGlbUrl = null,
  customTitle = null,
}) => {
  const [displayMode, setDisplayMode] = useState<ViewportDisplayMode>("assembly");
  const [assetTarget, setAssetTarget] = useState<"chamber" | "turbopump">("chamber");
  const [stressPalette, setStressPalette] = useState<StressPalette>("turbo");
  const [explodePct, setExplodePct] = useState<number>(0);
  const [outerXrayPct, setOuterXrayPct] = useState<number>(75);
  const [sliceAxis, setSliceAxis] = useState<"XZ" | "XY">("XZ");
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const [partVisibility, setPartVisibility] = useState<PartVisibility>({
    forward_bulkhead: true,
    casing: true,
    nozzle: true,
    aft_ring: true,
    regen_liner: true,
    cooling_channels: true,
    outer_jacket: true,
    injector_plate: true,
    impeller: true,
    volute: true,
    outer_cowl: true,
    central_spike: true,
    spike_channels: true,
    coax_return: true,
  });

  // Cross-section clipping plane sliders (auto-section liquid/aerospike for cooling channels)
  const [axialClipEnabled, setAxialClipEnabled] = useState(false);
  const [axialClipOffsetM, setAxialClipOffsetM] = useState(0.06);
  const [radialClipEnabled, setRadialClipEnabled] = useState(
    propulsionRegime === "LIQUID_REGEN" || nozzleArchitecture === "TOROIDAL_AEROSPIKE"
  );
  const [radialClipOffsetM, setRadialClipOffsetM] = useState(0.0);

  useEffect(() => {
    setRadialClipEnabled(
      propulsionRegime === "LIQUID_REGEN" || nozzleArchitecture === "TOROIDAL_AEROSPIKE"
    );
  }, [propulsionRegime, nozzleArchitecture]);

  const [loadedParts, setLoadedParts] = useState<ParsedPartMesh[] | null>(null);
  const [loadingGlb, setLoadingGlb] = useState(false);

  const fallbackParts = useMemo(
    () =>
      nozzleArchitecture === "TOROIDAL_AEROSPIKE"
        ? buildAerospikeFallbackParts(outerDiameterMm, aerospikeTruncationPct)
        : propulsionRegime === "LIQUID_REGEN"
          ? buildLiquidFallbackParts(
              outerDiameterMm,
              throatConvDeg,
              coolantChannelCount,
              helicalTwistDeg
            )
          : buildProceduralFallbackParts(outerDiameterMm, throatConvDeg),
    [
      nozzleArchitecture,
      aerospikeTruncationPct,
      propulsionRegime,
      outerDiameterMm,
      throatConvDeg,
      coolantChannelCount,
      helicalTwistDeg,
    ]
  );

  const activeLabels = useMemo(() => {
    if (
      assetTarget === "turbopump" ||
      loadedParts?.some((p) => p.name === "impeller")
    ) {
      return TURBOPUMP_PART_LABELS;
    }
    if (
      nozzleArchitecture === "TOROIDAL_AEROSPIKE" ||
      loadedParts?.some((p) => p.name === "central_spike")
    ) {
      return AEROSPIKE_PART_LABELS;
    }
    return propulsionRegime === "LIQUID_REGEN" ||
      loadedParts?.some((p) => p.name === "cooling_channels")
      ? LIQUID_PART_LABELS
      : SOLID_PART_LABELS;
  }, [assetTarget, nozzleArchitecture, propulsionRegime, loadedParts]);

  const resetCameraView = useCallback(() => {
    const ctrl = controlsRef.current;
    if (!ctrl) return;
    ctrl.object.position.set(0.34, 0.21, 0.34);
    ctrl.target.set(0, 0, 0);
    ctrl.update();
  }, []);

  useEffect(() => {
    const onKeyDown = (evt: KeyboardEvent) => {
      if (
        evt.key.toLowerCase() === "r" &&
        !(evt.target instanceof HTMLInputElement) &&
        !(evt.target instanceof HTMLSelectElement)
      ) {
        resetCameraView();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [resetCameraView]);

  useEffect(() => {
    if (!runId && !customGlbUrl) {
      setLoadedParts(null);
      setAssetTarget("chamber");
      return;
    }
    let cancelled = false;
    setLoadingGlb(true);
    const loader = new GLTFLoader();
    const useTp = assetTarget === "turbopump" && Boolean(summary?.artifacts?.turbopump_glb);
    const glbUrl = customGlbUrl
      ? customGlbUrl.startsWith("http")
        ? customGlbUrl
        : `${apiBase}${customGlbUrl}`
      : useTp
        ? `${apiBase}${summary?.artifacts?.turbopump_glb}`
        : `${apiBase}/api/artifacts/${encodeURIComponent(runId ?? "")}/assembly.glb`;

    loader.load(
      glbUrl,
      (gltf: GLTF) => {
        if (cancelled) return;
        const ctrl = controlsRef.current;
        const savedPos = ctrl ? ctrl.object.position.clone() : null;
        const savedTarget = ctrl ? ctrl.target.clone() : null;
        const extracted: ParsedPartMesh[] = [];
        gltf.scene.updateMatrixWorld(true);
        gltf.scene.traverse((obj: THREE.Object3D) => {
          if (obj instanceof THREE.Mesh) {
            const geom = obj.geometry.clone();
            geom.applyMatrix4(obj.matrixWorld);
            geom.computeVertexNormals();
            const partKey =
              normalizePartName(obj.name) ??
              normalizePartName(obj.parent?.name ?? "") ??
              (["forward_bulkhead", "casing", "nozzle", "aft_ring"][
                extracted.length % 4
              ] as PartName);
            extracted.push({ name: partKey, geometry: geom });
          }
        });
        setLoadedParts(extracted.length > 0 ? extracted : null);
        setLoadingGlb(false);
        if (ctrl && savedPos && savedTarget) {
          requestAnimationFrame(() => {
            ctrl.object.position.copy(savedPos);
            ctrl.target.copy(savedTarget);
            ctrl.update();
          });
        }
      },
      undefined,
      () => {
        if (!cancelled) {
          setLoadedParts(null);
          setLoadingGlb(false);
        }
      }
    );

    return () => {
      cancelled = true;
    };
  }, [apiBase, runId, assetTarget, summary?.artifacts?.turbopump_glb, customGlbUrl]);

  const activeParts = loadedParts ?? fallbackParts;

  // Center axial extent around world origin
  const { zOffsetCenter, axialSpanM } = useMemo(() => {
    const box = new THREE.Box3();
    for (const p of activeParts) {
      p.geometry.computeBoundingBox();
      if (p.geometry.boundingBox) box.union(p.geometry.boundingBox);
    }
    const zMin = box.min.z;
    const zMax = box.max.z;
    return {
      zOffsetCenter: 0.5 * (zMin + zMax),
      axialSpanM: Math.max(0.18, zMax - zMin),
    };
  }, [activeParts]);

  const clippingPlanes = useMemo(() => {
    const planes: THREE.Plane[] = [];
    // Longitudinal thrust axis is World +X (local +Z rotated by +pi/2 around Y):
    // XZ longitudinal cutaway cuts orthogonal Y (normal 0,-1,0); XY cuts orthogonal Z (normal 0,0,-1).
    if (radialClipEnabled) {
      const normal =
        sliceAxis === "XZ"
          ? new THREE.Vector3(0, -1, 0)
          : new THREE.Vector3(0, 0, -1);
      planes.push(new THREE.Plane(normal, radialClipOffsetM));
    }
    if (axialClipEnabled) {
      planes.push(new THREE.Plane(new THREE.Vector3(-1, 0, 0), axialClipOffsetM));
    }
    return planes;
  }, [axialClipEnabled, axialClipOffsetM, radialClipEnabled, radialClipOffsetM, sliceAxis]);

  const stressMinMpa = ((summary?.von_mises_min_pa ?? 4.2e7) * 1e-6);
  const stressMaxMpa = ((summary?.von_mises_max_pa ?? summary?.S_vm_max_Pa ?? 1.25e8) * 1e-6);
  const allowableMpa = ((summary?.allowable_stress_Pa ?? 1.75e8) * 1e-6);
  const fosActual = summary?.fos_actual ?? 1.78;
  const tempMinK = summary?.temp_min_k ?? 310.0;
  const tempMaxK = summary?.temp_max_k ?? summary?.peak_nozzle_temp_K ?? 1185.0;

  const scalarRange = useMemo(() => {
    if (displayMode === "thermal") {
      return {
        min: tempMinK,
        max: Math.max(tempMinK + 10.0, tempMaxK),
      };
    }
    return {
      min: stressMinMpa * 1e6,
      max: Math.max((stressMinMpa + 1.0) * 1e6, stressMaxMpa * 1e6),
    };
  }, [displayMode, stressMinMpa, stressMaxMpa, tempMinK, tempMaxK]);

  const peakCoordsLocal: [number, number, number] = summary?.peak_stress_coords_m ?? [
    outerDiameterMm * 0.42e-3,
    0.0,
    zOffsetCenter * 0.65,
  ];

  const modeButtons: {
    id: ViewportDisplayMode;
    label: string;
    icon: React.ReactNode;
  }[] = [
    { id: "assembly", label: "CAD Assembly", icon: <Layers className="h-3.5 w-3.5" /> },
    { id: "stress", label: "Von Mises (MPa)", icon: <ShieldAlert className="h-3.5 w-3.5" /> },
    { id: "thermal", label: "Thermal Soak (K)", icon: <Flame className="h-3.5 w-3.5" /> },
    { id: "topology", label: "Topology Bulkhead", icon: <Sparkles className="h-3.5 w-3.5" /> },
  ];

  return (
    <div className="relative flex flex-1 flex-col min-w-0 bg-[#000000] border border-[#242424] rounded-md overflow-hidden">
      {/* Top Display Mode Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2 bg-[#090909] border-b border-[#242424]">
        <div className="flex items-center gap-2.5">
          <span
            className={`h-2 w-2 rounded-full ${
              loadingGlb ? "bg-amber-400 animate-ping" : "bg-sky-400"
            }`}
          />
          <span className="font-telemetry text-xs font-semibold tracking-wider text-[#F5F5F5] uppercase">
            {customTitle
              ? customTitle
              : loadedParts
                ? `GLB ASSEMBLY • ${runId}`
                : "PROCEDURAL PREVIEW (RUN TO LOAD STEP GLB)"}
          </span>
          {summary?.artifacts?.turbopump_glb && (
            <div className="flex rounded bg-[#000000] border border-slate-700 p-0.5 font-telemetry text-[10px]">
              <button
                onClick={() => setAssetTarget("chamber")}
                className={`px-2 py-0.5 rounded ${
                  assetTarget === "chamber"
                    ? "bg-sky-500 text-slate-950 font-bold"
                    : "text-slate-300"
                }`}
              >
                Chamber
              </button>
              <button
                onClick={() => setAssetTarget("turbopump")}
                className={`px-2 py-0.5 rounded ${
                  assetTarget === "turbopump"
                    ? "bg-amber-500 text-slate-950 font-bold"
                    : "text-slate-300"
                }`}
              >
                Turbopump
              </button>
            </div>
          )}
        </div>

        <div className="flex items-center gap-1">
          {modeButtons.map((btn) => (
            <button
              key={btn.id}
              onClick={() => setDisplayMode(btn.id)}
              className={`flex items-center gap-1.5 px-2.5 py-1 rounded font-telemetry text-[11px] transition ${
                displayMode === btn.id
                  ? "bg-sky-500 text-slate-950 font-bold shadow-sm"
                  : "bg-[#141414] border border-[#242424] text-[#9CA3AF] hover:text-white"
              }`}
            >
              {btn.icon}
              <span>{btn.label}</span>
            </button>
          ))}
          <button
            type="button"
            onClick={resetCameraView}
            title="Reset Camera View (R)"
            className="flex items-center gap-1 px-2 py-1 rounded bg-[#141414] border border-[#242424] font-telemetry text-[11px] text-[#9CA3AF] hover:text-white"
          >
            <RotateCcw className="h-3 w-3" />
            <span>Reset View (R)</span>
          </button>
        </div>
      </div>

      {/* Interactive R3F Canvas */}
      <div className="relative flex-1 min-h-[340px]">
        <Canvas
          gl={{ antialias: true, localClippingEnabled: true }}
          camera={{ position: [0.34, 0.21, 0.34], fov: 38, near: 0.002, far: 25 }}
          dpr={[1, 2]}
        >
          <color attach="background" args={["#000000"]} />
          <ambientLight intensity={0.65} />
          <directionalLight position={[1.5, 2.0, 1.5]} intensity={1.85} />
          <directionalLight position={[-1.4, -0.8, -1.2]} intensity={0.75} color="#38BDF8" />

          <MotorSceneContent
            parts={activeParts}
            zOffsetCenter={zOffsetCenter}
            displayMode={displayMode}
            stressPalette={stressPalette}
            casingMaterialId={casingMaterialId}
            partVisibility={partVisibility}
            explodeFraction={explodePct / 100}
            outerXrayOpacity={outerXrayPct / 100}
            clippingPlanes={clippingPlanes}
            scalarRange={scalarRange}
            peakCoordsLocal={peakCoordsLocal}
            peakStressMpa={stressMaxMpa}
            fosActual={fosActual}
          />

          <Grid
            args={[2.4, 2.4]}
            cellSize={0.025}
            cellThickness={0.6}
            cellColor="#141414"
            sectionSize={0.125}
            sectionThickness={1.0}
            sectionColor="#242424"
            fadeDistance={2.2}
            position={[0, -0.09, 0]}
          />

          <OrbitControls ref={controlsRef} makeDefault enableDamping dampingFactor={0.08} />
          <GizmoHelper alignment="bottom-right" margin={[64, 64]}>
            <GizmoViewport
              axisColors={["#EF4444", "#22C55E", "#38BDF8"]}
              labelColor="#F8FAFC"
            />
          </GizmoHelper>
        </Canvas>

        {/* Left Floating Inspection & Cutaway Control Overlay */}
        <div className="absolute top-3 left-3 w-64 rounded border border-[#242424] bg-[#0D0D0D]/92 backdrop-blur-sm p-2.5 space-y-2.5 font-telemetry text-[11px] text-slate-200">
          {displayMode === "assembly" && (
            <>
              <div>
                <div className="flex justify-between text-sky-400 font-semibold mb-1">
                  <span>OUTER CASING X-RAY</span>
                  <span>{outerXrayPct}%</span>
                </div>
                <input
                  type="range"
                  min={5}
                  max={100}
                  value={outerXrayPct}
                  onChange={(e) => setOuterXrayPct(Number(e.target.value))}
                  className="w-full accent-sky-400"
                />
              </div>
              <div>
                <div className="flex justify-between text-sky-400 font-semibold mb-1">
                  <span>EXPLODED VIEW</span>
                  <span>{explodePct}%</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={100}
                  value={explodePct}
                  onChange={(e) => setExplodePct(Number(e.target.value))}
                  className="w-full accent-sky-400"
                />
              </div>
              <div className="grid grid-cols-2 gap-1 pt-1 border-t border-slate-800">
                {(Object.keys(activeLabels) as (keyof typeof activeLabels)[]).map((pname) => (
                  <button
                    key={pname}
                    onClick={() =>
                      setPartVisibility((prev) => ({ ...prev, [pname]: !prev[pname] }))
                    }
                    className={`flex items-center justify-between px-1.5 py-1 rounded border text-[10px] ${
                      partVisibility[pname]
                        ? "border-sky-500/40 bg-sky-950/40 text-slate-100"
                        : "border-slate-700 bg-slate-900/60 text-slate-500"
                    }`}
                  >
                    <span className="truncate">{activeLabels[pname]}</span>
                    {partVisibility[pname] ? (
                      <Eye className="h-3 w-3 text-sky-400" />
                    ) : (
                      <EyeOff className="h-3 w-3 text-slate-500" />
                    )}
                  </button>
                ))}
              </div>
            </>
          )}

          {displayMode === "stress" && (
            <div className="flex items-center justify-between">
              <span className="text-slate-400">COLORMAP</span>
              <div className="flex gap-1">
                {(["turbo", "viridis"] as StressPalette[]).map((pal) => (
                  <button
                    key={pal}
                    onClick={() => setStressPalette(pal)}
                    className={`px-2 py-0.5 rounded uppercase text-[10px] ${
                      stressPalette === pal
                        ? "bg-sky-500 text-slate-950 font-bold"
                        : "bg-slate-800 text-slate-300"
                    }`}
                  >
                    {pal}
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Cross-Section Clipping Plane Controls */}
          <div className="pt-1 border-t border-[#242424] space-y-1.5">
            <div className="flex items-center justify-between text-sky-400 font-semibold">
              <div className="flex items-center gap-1.5">
                <Scissors className="h-3 w-3" />
                <span>THRUST-AXIS SECTION</span>
              </div>
              <select
                value={sliceAxis}
                onChange={(e) => setSliceAxis(e.target.value === "XY" ? "XY" : "XZ")}
                className="rounded bg-[#000000] border border-[#242424] px-1 py-0.5 text-[10px] text-[#F5F5F5]"
              >
                <option value="XZ">XZ</option>
                <option value="XY">XY</option>
              </select>
            </div>

            <label className="flex items-center justify-between cursor-pointer">
              <span className="text-slate-300">Longitudinal Cut ({sliceAxis})</span>
              <input
                type="checkbox"
                checked={radialClipEnabled}
                onChange={(e) => setRadialClipEnabled(e.target.checked)}
                className="accent-sky-400"
              />
            </label>
            {radialClipEnabled && (
              <input
                type="range"
                min={-0.06}
                max={0.06}
                step={0.001}
                value={radialClipOffsetM}
                onChange={(e) => setRadialClipOffsetM(Number(e.target.value))}
                className="w-full accent-sky-400"
              />
            )}

            <label className="flex items-center justify-between cursor-pointer">
              <span className="text-slate-300">Transverse Slice (X)</span>
              <input
                type="checkbox"
                checked={axialClipEnabled}
                onChange={(e) => setAxialClipEnabled(e.target.checked)}
                className="accent-sky-400"
              />
            </label>
            {axialClipEnabled && (
              <input
                type="range"
                min={-axialSpanM * 0.5}
                max={axialSpanM * 0.5}
                step={0.002}
                value={axialClipOffsetM}
                onChange={(e) => setAxialClipOffsetM(Number(e.target.value))}
                className="w-full accent-sky-400"
              />
            )}
          </div>
        </div>

        {/* Compact Regime Telemetry Overlay Badge */}
        {summary?.regen_cooling && (
          <div className="absolute top-3 right-3 rounded border border-amber-500/40 bg-[#090909]/92 backdrop-blur-sm px-2.5 py-2 font-telemetry text-[10px] text-slate-200 space-y-0.5">
            <div className="font-bold text-amber-400">REGEN COOLING &amp; INJECTOR</div>
            <div>
              T_wall_hot: {summary.regen_cooling.peak_hot_wall_temp_K.toFixed(0)} K (
              {(summary.regen_cooling.hot_wall_temp_ratio * 100).toFixed(1)}% T_melt)
            </div>
            <div>
              Coolant Margin: +{summary.regen_cooling.coolant_boiling_margin_K.toFixed(1)} K • Rib{" "}
              {(summary.regen_cooling.min_rib_thickness_m * 1e3).toFixed(2)} mm
            </div>
            {summary.liquid_injector && (
              <div>
                {summary.liquid_injector.element_count} elem • ΔP/Pc{" "}
                {(summary.liquid_injector.stiffness_ratio * 100).toFixed(1)}%
              </div>
            )}
          </div>
        )}
        {summary?.aerospike && (
          <div className="absolute top-3 right-3 rounded border border-amber-400/50 bg-[#090909]/92 backdrop-blur-sm px-2.5 py-2 font-telemetry text-[10px] text-slate-200 space-y-0.5">
            <div className="font-bold text-amber-300">TOROIDAL MOC AEROSPIKE</div>
            <div>
              ε={summary.aerospike.expansion_ratio.toFixed(1)} • Trunc{" "}
              {(summary.aerospike.truncation_fraction * 100).toFixed(0)}% • Cant{" "}
              {summary.aerospike.throat_cant_angle_deg.toFixed(1)}°
            </div>
            <div>
              SL Gain vs Rao: +{summary.aerospike.sl_thrust_gain_pct.toFixed(1)}% • F_base:{" "}
              {summary.aerospike.base_bleed_thrust_sl_N.toFixed(1)} N
            </div>
          </div>
        )}
        {summary?.hybrid_telemetry && (
          <div className="absolute top-3 right-3 rounded border border-emerald-500/40 bg-[#090909]/92 backdrop-blur-sm px-2.5 py-2 font-telemetry text-[10px] text-slate-200 space-y-0.5">
            <div className="font-bold text-emerald-400">
              HYBRID N2O BLOWDOWN ({summary.hybrid_telemetry.port_geometry})
            </div>
            <div>
              Avg O/F: {summary.hybrid_telemetry.avg_of_ratio.toFixed(2)} • Peak G_ox:{" "}
              {summary.hybrid_telemetry.peak_g_ox_kg_m2s.toFixed(0)} kg/m²s
            </div>
            <div>
              Tank P: {(summary.hybrid_telemetry.initial_tank_pressure_Pa * 1e-5).toFixed(1)} →{" "}
              {(summary.hybrid_telemetry.final_tank_pressure_Pa * 1e-5).toFixed(1)} bar
            </div>
          </div>
        )}

        {/* Calibrated Floating Color Legend Bar */}
        {(displayMode === "stress" || displayMode === "thermal") && (
          <div className="absolute bottom-3 left-3 w-72 rounded border border-[#242424] bg-[#090909]/95 px-3 py-2 font-telemetry text-[11px]">
            <div className="flex items-center justify-between mb-1">
              <span className="font-bold text-slate-200">
                {displayMode === "stress"
                  ? "Von Mises Stress [MPa]"
                  : "Post-Soak Temperature [K]"}
              </span>
              <span className="text-sky-400 font-semibold">
                {displayMode === "stress"
                  ? `FoS_actual ${fosActual.toFixed(2)}`
                  : `Al Limit 423 K`}
              </span>
            </div>
            <div
              className="h-2.5 w-full rounded"
              style={{
                background:
                  displayMode === "thermal"
                    ? "linear-gradient(90deg, #040214 0%, #57106e 28%, #bc3754 55%, #f98e09 80%, #fcffa4 100%)"
                    : stressPalette === "viridis"
                      ? "linear-gradient(90deg, #440154 0%, #3b528b 25%, #21918c 50%, #5ec962 75%, #fde725 100%)"
                      : "linear-gradient(90deg, #30123b 0%, #28bbec 28%, #a2fc3c 55%, #fb8022 80%, #7a0403 100%)",
              }}
            />
            <div className="flex justify-between mt-1 text-[10px] text-slate-400">
              {displayMode === "stress" ? (
                <>
                  <span>{stressMinMpa.toFixed(1)} MPa</span>
                  <span className="text-amber-400">Allow {allowableMpa.toFixed(1)}</span>
                  <span className="text-red-400">{stressMaxMpa.toFixed(1)} MPa</span>
                </>
              ) : (
                <>
                  <span>{tempMinK.toFixed(0)} K</span>
                  <span className="text-sky-400">423 K T6</span>
                  <span className="text-orange-400">{tempMaxK.toFixed(0)} K</span>
                </>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
