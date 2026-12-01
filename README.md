# Polecat Works

A deterministic, self-learning **Computational Engineering Model (CEM)** for solid
rocket motor design, 3D B-Rep CAD generation, headless Gmsh/CalculiX FEA,
static-fire calibration, surrogate modeling, and multi-objective architecture
optimization.

## Principles

* **Strict SI everywhere** (Pa, K, m, kg, s, N). Field names carry unit
  suffixes, types carry machine-readable `Unit` markers, and validators reject
  common unit slips (MPa as Pa, mm as m, g/mol as kg/mol).
* **Immutable shared state.** Solvers are pure functions
  `EngineState -> EngineState`, publishing results via `EngineState.evolve()`.
* **Deterministic data.** The SQLite property store is rebuilt bit-for-bit
  from version-controlled seed tables; no hidden state, no network.
* **Closed-loop learning.** Every converged and failed candidate is recorded in
  `polecat_memory.db` with structured physics diagnostics to warm-start future
  optimizations and retroactively audit designs when test-stand calibrations arrive.

## Layout

```
polecat-works/
├── polecat/
│   ├── config.py        # Pydantic v2 SI models: DesignRequirements, EngineState, ...
│   ├── database.py      # SQLite schema, seed data, interpolation & query API
│   ├── cli.py           # Unified Polecat CLI (`polecat design`, `polecat status`)
│   ├── solvers/         # 1D internal ballistics & BATES ODE solver
│   ├── cad/             # Headless OpenCascade / build123d STEP generator
│   ├── fea/             # Headless Gmsh C3D10 + CalculiX FEA & BESO topology opt
│   ├── calibration/     # Static-fire log ingestion & burn-rate calibration
│   ├── memory/          # SQLite design lineage store & warm-start retrieval
│   ├── learning/        # PyTorch surrogate, NSGA-II optimizer & retroactive engine
│   └── tests/           # End-to-end pytest suite
├── data/                # materials_propellants.db & polecat_memory.db
└── pyproject.toml
```

## Download & Install Polecat Works v0.1.0 on Linux Ubuntu 26.04 LTS

Follow these steps to download, build, and install **Polecat Works — TAS Engineering (`v0.1.0`)** on **Ubuntu 26.04 LTS** (Wayland or X11).

### 1. Install System Dependencies (APT, CalculiX, Gmsh & Tauri GTK/WebKit)
```bash
sudo apt-get update
sudo apt-get install -y \
  git curl build-essential pkg-config libssl-dev \
  libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev \
  calculix-ccx gmsh nodejs npm
```

### 2. Install `uv` (Python Toolchain) and Rust (`cargo` / `rustc`)
```bash
# Install uv for Python 3.12+ / 3.14 virtualenv & lockfile sync
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install Rust via rustup for compiling the Tauri v2 desktop shell
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y

# Load toolchains into current shell
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
```

### 3. Download / Clone Polecat Works `v0.1.0`
```bash
git clone https://github.com/tas-engineering/polecat-works.git polecat-works
cd polecat-works
git checkout v0.1.0
```
*(Alternatively, download and extract the `polecat-works-v0.1.0.tar.gz` release archive and `cd` into `polecat-works/`.)*

### 4. Set Up Python Backend & Seed Material/Propellant Database
```bash
uv sync
uv run polecat-seed-db
```

### 5. Build & Install the Tauri v2 Desktop Workstation
```bash
cd desktop
npm install
npm run build

# Compile the native Ubuntu desktop app and .deb / .AppImage packages
cd src-tauri
cargo build --release
cd ../..

# Install the Ubuntu 26.04 LTS application launcher icon & desktop entry
chmod +x scripts/install_desktop.sh
./scripts/install_desktop.sh
```
*(Optional)* To install the bundled `.deb` package system-wide after `cargo tauri build`:
```bash
sudo apt install ./desktop/src-tauri/target/release/bundle/deb/*.deb
```

### 6. Verify Installation & Launch
```bash
uv run polecat --help
uv run pytest polecat/tests/test_config.py polecat/tests/test_database.py -q
```

## Quick start

```bash
uv sync                      # create .venv with runtime + dev deps
uv run polecat-seed-db       # build data/materials_propellants.db
uv run pytest                # test suite
uv run ruff check . && uv run mypy polecat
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
