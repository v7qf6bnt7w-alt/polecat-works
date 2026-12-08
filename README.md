# Polecat Works v1.1.0

A deterministic, self-learning **Computational Engineering Model (CEM)** for solid,
liquid regenerative-cooled, hybrid, and aerospike rocket propulsion organized into a
clean 4-pillar architecture: pure-Rust geometry (`polecat_gk/`), LEAP 71-inspired
functional ShapeKernel (`polecat_sk/`), dual Rust/Python runtime (`polecat_rt/`),
and native Tauri v2 + React + Three.js workstation (`polecatworks_app/`).

## What's New in v1.1.0 (Stages 37–40)

* **Stage 40 — Analytical Surface Fitting & Native AP214 `.step` B-Rep Reconstruction:**
  Parallel curvature clustering and RANSAC primitive recognition (`polecat_gk::brep_reconstructor`)
  fits exact `Plane`, `Cylinder`, `Cone`, `Sphere`, `Torus`, and `SurfaceOfRevolution`
  faces (reserving B-spline patches solely for freeform regions) and reconstructs
  watertight AP214 `.step` assemblies (`reconstruct_step_from_sdf`) compatible with
  FreeCAD, SolidWorks, Fusion 360, and Onshape.
* **Stage 39 — Adaptive Multiresolution Octree & Quintic $G^2$ Blending:** Parallel
  `AdaptiveSdfTree` spans `0.02 mm`–`2.5 mm` leaf sizes via curvature thresholds and
  `RefinementZone` bounds with crack-free Dual Contouring and quintic `smin_g2` fillets (`Kt < 1.10`).
* **Stage 38 — Propellant Catalog, Alloys, Threaded Closures & Engine Cycles:** 8 solid
  nitrate/perchlorate propellants (`KNPSB`, `KNSU`, `KNDX`, etc.), `LOX_KEROSENE` /
  `LOX_METHANE` / `HYBRID_LOX_*` tables, `77 K – 1400 K` steels/composites with
  orthotropic hoop FEM, `THREADED_CLOSURE` / `RADIAL_SCREW_RING` / `BOLTED_FLANGE`
  solvers, and `OPEN_CYCLE_GG` / `ORSC` / `FRSC` / `FULL_FLOW_STAGED_COMBUSTION` cycles.

* **4-Pillar Engineering Architecture:** Clean separation between `polecat_gk/`
  (pure-Rust `rlib` geometry kernel with zero Python dependencies), `polecat_sk/`
  (Rust + PyO3 functional ShapeKernel), `polecat_rt/` (`polecat_rt_core` Rust compute
  + `polecat_rt` Python runtime), and `polecatworks_app/` (Obsidian `#000000` Tauri v2
  workstation using `logo_desktop.png`).
* **Polecat Shape Kernel (`polecat_sk`):** Functional 1D `LineModulation` and 2D
  `SurfaceModulation` curves (splines, harmonic ripples, physics-field `q_wall`/`sigma_vm`
  lookups) driving `BaseCylinder`, `BasePipe`, `BaseRing`, and `BaseLens` atoms, plus
  `ConstantVelocityManifold` (`A(phi) = A_inlet * (1 - phi/(2*pi))`),
  `RibbedPressureShell` (G2 `smin` + `>= 45 deg` LPBF overhang), and
  `MonolithicInjectorCrown` generating single-solid cooling/TPMS/orifice crowns.
* **Stage 36 As-Built 3D Metrology & Pre-Fire Re-Qualification:** Parallel
  Horn-quaternion ICP scan alignment (`.stl` / `.ply` / `.xyz` + CMM inspection) onto
  nominal `SparseField`, wall-thickness & O-ring gland compliance heatmaps (`.glb`),
  and deterministic `GO_FOR_HOT_FIRE` / `NO_GO_REJECT` pre-fire qualification.
* **Obsidian Three.js Viewport & Controls (`polecatworks_app`):** Pure `#000000`
  workstation with Propulsion Regime (`SOLID` | `HYBRID` | `LIQUID_REGEN`), Nozzle
  Architecture (`DE_LAVAL_CONICAL` | `RAO_BELL` | `TOROIDAL_AEROSPIKE`), Monolithic
  ShapeKernel Generator preset, camera preservation (`Reset View (R)`), depth-sorted
  X-ray casing transparency, and longitudinal thrust-axis cross-section clipping.

## Repository Layout

```text
polecat-works/
├── Cargo.toml                     # Cargo workspace: polecat_gk, polecat_sk, polecat_rt/rust_compute
├── polecat_gk/                    # Pure Rust rlib geometry kernel (zero Python deps)
│   └── src/                       # sparse_grid, primitives, csg, eikonal, dual_contour, dfm_field, diff, metrology, cam/
├── polecat_sk/                    # Rust rlib + PyO3 ShapeKernel depending on polecat_gk
│   └── src/                       # modulations, base_shapes, aerospace, injector_crown, aerospace_fields, py_bindings
├── polecat_rt/                    # Runtime Backbone
│   ├── rust_compute/              # Rust PyO3 crate polecat_rt_core: voxel_fem, two_phase, physics, daq_ring
│   └── python/polecat_rt/         # Python orchestration: config, database, solvers, fluids, cad_bridge, external_solvers, api
├── polecatworks_app/              # Native Ubuntu 26.04 Wayland Tauri v2 + React + Three.js + ECharts desktop app
├── logo_desktop.png               # Workstation desktop & window icon
├── scripts/install_desktop.sh     # Builds polecat_sk + polecat_rt_core via maturin & polecatworks_app
├── data/                          # materials_propellants.db & polecat_memory.db
└── tests/                         # Stages 1–37 & regression pytest suites
```

## Download & Install Polecat Works v1.1.0 on Linux Ubuntu 26.04 LTS

Follow these steps to download, build, and install **Polecat Works (`v1.1.0`)** on **Ubuntu 26.04 LTS** (Wayland or X11).

### 1. Install System Dependencies (APT, CalculiX, Gmsh, Compilers & Tauri GTK/WebKit)
```bash
sudo apt-get update
sudo apt-get install -y \
  git curl build-essential g++ pkg-config libssl-dev \
  libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev \
  calculix-ccx gmsh nodejs npm
```

### 2. Install `uv` (Python Toolchain) and Rust (`cargo` / `rustc`)
```bash
# Install uv for Python 3.12+ / 3.14 virtualenv & lockfile sync
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install Rust via rustup (compiles polecat_gk, polecat_sk, polecat_rt_core & Tauri v2)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y

# Load toolchains into current shell
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
```

### 3. Download / Clone Polecat Works `v1.1.0`
```bash
git clone https://github.com/v7qf6bnt7w-alt/polecat-works.git polecat-works
cd polecat-works
git checkout v1.1.0
```
*(Alternatively, download and extract the `polecat-works-v1.1.0.tar.gz` release archive and `cd` into `polecat-works/`.)*

### 4. Build Both Rust Extensions (`polecat_sk` + `polecat_rt_core`) & Seed Databases
```bash
uv sync
VIRTUAL_ENV="$(pwd)/.venv" PATH="$HOME/.cargo/bin:$PATH" \
  uvx maturin develop --release -m polecat_sk/Cargo.toml
VIRTUAL_ENV="$(pwd)/.venv" PATH="$HOME/.cargo/bin:$PATH" \
  uvx maturin develop --release -m polecat_rt/rust_compute/Cargo.toml
uv pip install --no-deps -e .
uv run polecat-seed-db
```

### 5. Build & Install `polecatworks_app` Desktop Workstation
Run everything (dual `maturin` builds + database seed + Tauri v2 build + desktop launcher) in one command:
```bash
chmod +x scripts/install_desktop.sh
./scripts/install_desktop.sh --full
```
Or run step-by-step:
```bash
cd polecatworks_app
npm install
npm run build

# Compile the native Ubuntu Tauri v2 desktop app and .deb / .AppImage packages
cd src-tauri
cargo build --release
cd ../..

# Install the Ubuntu 26.04 LTS application launcher (logo_desktop.png)
./scripts/install_desktop.sh
```
*(Optional)* To install the bundled `.deb` package system-wide:
```bash
sudo apt install ./polecatworks_app/src-tauri/target/release/bundle/deb/*.deb
```

### 6. Verify Installation & Launch
```bash
uv run polecat --help
uv run python -c "import polecat_rt, polecat_sk, polecat_rt_core; print(polecat_rt.__version__, polecat_sk.version(), polecat_rt_core.version())"
uv run pytest tests/test_config.py tests/test_database.py tests/test_stage37_shapekernel_and_architecture.py -q
./polecatworks_app/src-tauri/target/release/polecat-works-desktop
```

## Quick Start

```bash
uv sync                                        # create .venv with runtime + dev deps
uv run polecat-seed-db                         # build data/materials_propellants.db
uv run pytest                                  # full test suite
uv run ruff check . && uv run mypy polecat_rt/python/polecat_rt
cargo clippy --workspace -- -D warnings && cargo test --workspace
```

```python
from polecat_rt import (
    DesignRequirements,
    EngineState,
    build_monolithic_injector_crown,
    get_material_props,
    get_propellant_props,
)

req = DesignRequirements(
    target_avg_thrust_N=250.0,
    burn_time_s=2.0,
    max_outer_diameter_m=0.054,
    design_chamber_pressure_Pa=5.0e6,
    safety_factor=1.5,
    propellant_id="KNSO",
    casing_material_id="Al_6061_T6",
    nozzle_material_id="Isomolded_Graphite",
)
state = EngineState(requirements=req)
crown = build_monolithic_injector_crown(tpms_type="gyroid", glb_path="outputs/crown.glb")
print(crown.enclosed_volume_cm3, crown.overhang_area_pct, crown.dfm_passed)
```
