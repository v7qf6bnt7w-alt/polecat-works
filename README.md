# Polecat Works v1.0.2

A deterministic, self-learning **Computational Engineering Model (CEM)** for solid,
liquid regenerative-cooled, hybrid, and aerospike rocket propulsion — combining
native Rust SDF/FEA/CAM/fluid kernels (`polecat_core`), B-Rep STEP/DXF CAD
generation, headless Gmsh/CalculiX FEA, two-phase CHF & transient startup physics,
TVC/GNC closed-loop dynamics, hardware-ready DAQ redline compilation, and a
A dual PySide6 / Tauri v2 desktop workstation (`v1.0.2`).

## What's New in v1.0.2

* **Stage 36 As-Built 3D Metrology & Pre-Fire Re-Qualification:** Parallel Horn-quaternion ICP scan alignment (`.stl` / `.ply` / `.xyz` + CMM inspection) onto nominal `SparseField`, wall-thickness & O-ring gland compliance heatmaps (`.glb`), SDF perturbation + native cut-voxel thermo-structural FEM re-verification issuing deterministic `GO_FOR_HOT_FIRE` / `NO_GO_REJECT` certificates with Stage 24 empirical feedback.
* **Multi-Regime & Nozzle Architecture Selectors:** Left control dock now filters propellants dynamically across `SOLID`, `HYBRID`, and `LIQUID_REGEN` with regime-specific inputs (`O/F Ratio`, `L*`, `Coolant Channels`, `Ox Tank Pressure`) and `DE_LAVAL_CONICAL` / `RAO_BELL` / `TOROIDAL_AEROSPIKE` nozzle selection.
* **3D Viewport & Ubuntu 26.04 UX:** Camera pose preservation across tabs/sliders + `Reset View (R)`, 4-peel depth peeling for translucent X-Ray casings without clipping, longitudinal-perpendicular `XZ` / `XY` section slicing, unlocked maximize/restore + `F11` fullscreen, and horizontally scrollable non-elided tab bars.

## Principles

* **Strict SI everywhere** (`Pa`, `K`, `m`, `kg`, `s`, `N`, `W/m^2`). Field names
  carry unit suffixes, types carry machine-readable `Unit` markers, and validators
  reject common unit slips (`MPa` as `Pa`, `mm` as `m`, `g/mol` as `kg/mol`).
* **Immutable shared state.** Solvers are pure functions
  `EngineState -> EngineState`, publishing results via `EngineState.evolve()`.
* **Deterministic data.** The SQLite property store is rebuilt bit-for-bit from
  version-controlled seed tables; no hidden state, no external network calls.
* **Compiled Rust acceleration.** Spatial SDF kernels, Eikonal offsets, dual
  contouring, helical cooling channels, TPMS lattices, DFM audits, CNC/LPBF CAM,
  voxel FEM, SDF revision diffs, and two-phase CHF coolant marching run in native
  parallel Rust (`polecat_core`) exposed via PyO3.
* **Closed-loop learning & PLM vault.** Every design candidate and immutable
  engineering release is archived in `polecat_memory.db` with causal physics
  deltas and static-fire / cold-flow calibration.

## Repository Layout

```text
polecat-works/
├── polecat_core/                  # Rust + PyO3 + Rayon native engineering kernel
│   └── src/
│       ├── geom/                  # Sparse SDF bricks, Eikonal, Dual Contouring, TPMS/Helix, DFM, Diff, ICP Metrology
│       ├── cam/                   # CNC turning/grooving/threading (.ngc) & LPBF slicer
│       ├── fea/                   # Native cut-voxel hexahedral thermal + elastic PCG FEM
│       ├── fluids/                # Two-phase coolant boiling & Tong/Sieder-Tate CHF solver
│       ├── physics/               # Monte Carlo tolerances, MOC water-hammer, acoustics
│       └── daq/                   # Lock-free telemetry ring buffer & real-time redlines
├── polecat/
│   ├── _version.py                # Release version ("1.0.2")
│   ├── config.py                  # Pydantic v2 SI models: DesignRequirements, EngineState, ...
│   ├── database.py                # SQLite schema, seed data, interpolation & query API
│   ├── cli.py                     # Unified Polecat CLI (`polecat design`, `polecat status`)
│   ├── solvers/                   # Ballistics, liquid bipropellant, aerospike, TVC/GNC, cryo chilldown & ignition transients
│   ├── fluids/                    # Propellant feed network graph, NPSH, MOC transients
│   ├── cad/                       # OpenCascade/build123d B-Rep STEP/DXF, hybrid SDF compiler, gimbal CAD
│   ├── cam/                       # Python CNC & LPBF manufacturing pack orchestrator
│   ├── fea/                       # Headless Gmsh C3D10 + CalculiX FEA & BESO topology optimization
│   ├── daq/                       # Cold-flow qualification, C++17 / MicroPython redlines & Stage 36 As-Built Metrology
│   ├── mission/                   # RocketPy 6-DOF closed-loop flight digital twin
│   ├── calibration/               # Static-fire log ingestion & burn-rate calibration
│   ├── memory/                    # SQLite design lineage, warm-start, & Stage 34 immutable revision vault
│   ├── learning/                  # PyTorch surrogate, NSGA-II optimizer & retroactive engine
│   ├── gui/                       # PySide6 Obsidian workstation (v1.0.2 multi-regime, depth-peeling X-Ray, Metrology UI)
│   └── api/                       # FastAPI + WebSocket sidecar for desktop workstation
├── desktop/                       # Tauri v2 + React + Three.js dark desktop workstation (`v1.0.2`)
├── scripts/install_desktop.sh     # Ubuntu 26.04 LTS desktop launcher & full build installer
├── data/                          # materials_propellants.db & polecat_memory.db
└── tests/                         # Comprehensive Stage 30–36 & regression pytest suites
```

## Download & Install Polecat Works v1.0.2 on Linux Ubuntu 26.04 LTS

Follow these steps to download, build, and install **Polecat Works (`v1.0.2`)** on **Ubuntu 26.04 LTS** (Wayland or X11).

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

# Install Rust via rustup (compiles both polecat_core PyO3 kernel and Tauri v2 desktop shell)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y

# Load toolchains into current shell
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
```

### 3. Download / Clone Polecat Works `v1.0.2`
```bash
git clone https://github.com/v7qf6bnt7w-alt/polecat-works.git polecat-works
cd polecat-works
git checkout v1.0.2
```
*(Alternatively, download and extract the `polecat-works-v1.0.2.tar.gz` release archive and `cd` into `polecat-works/`.)*

### 4. Set Up Python Backend, Build `polecat_core` Rust Kernel & Seed Databases
```bash
uv sync
VIRTUAL_ENV="$(pwd)/.venv" PATH="$HOME/.cargo/bin:$PATH" \
  uvx maturin develop --release -m polecat_core/Cargo.toml
uv run polecat-seed-db
```

### 5. Build & Install the Desktop Workstation
You can run everything (Rust PyO3 kernel + database seed + Tauri v2 build + desktop launcher) in one command:
```bash
chmod +x scripts/install_desktop.sh
./scripts/install_desktop.sh --full
```
Or run step-by-step:
```bash
cd desktop
npm install
npm run build

# Compile the native Ubuntu Tauri v2 desktop app and .deb / .AppImage packages
cd src-tauri
cargo build --release
cd ../..

# Install the Ubuntu 26.04 LTS application launcher icon & desktop entry
./scripts/install_desktop.sh
```
*(Optional)* To install the bundled `.deb` package system-wide after `cargo tauri build`:
```bash
sudo apt install ./desktop/src-tauri/target/release/bundle/deb/*.deb
```

### 6. Verify Installation & Launch
```bash
uv run polecat --help
uv run python -c "import polecat, polecat_core; print(polecat.__version__, polecat_core.version())"
uv run pytest polecat/tests/test_config.py polecat/tests/test_database.py -q
uv run polecat-gui
```

## Quick Start

```bash
uv sync                      # create .venv with runtime + dev deps
uv run polecat-seed-db       # build data/materials_propellants.db
uv run pytest                # full test suite
uv run ruff check . && uv run mypy polecat
cargo clippy --manifest-path polecat_core/Cargo.toml -- -D warnings
```

```python
from polecat import DesignRequirements, EngineState, get_material_props, get_propellant_props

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

al = get_material_props("Al_6061_T6", 398.15)  # interpolated, SI
kn = get_propellant_props("KNSO")
print(al.yield_strength_Pa, kn.c_star_delivered_m_s)
```
