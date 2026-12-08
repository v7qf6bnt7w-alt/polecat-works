#!/usr/bin/env bash
set -euo pipefail

# Install Ubuntu 26.04 LTS desktop launcher and build Polecat Works v1.1.0 (4-pillar workspace)
POLECAT_VERSION="1.1.0"
ENABLE_AUTOSTART=0
BUILD_RUST=0
SEED_DB=0
BUILD_TAURI=0

usage() {
  cat <<EOF
Polecat Works v${POLECAT_VERSION} Desktop & ShapeKernel Installer (Ubuntu 26.04 LTS)

Usage: $(basename "$0") [OPTIONS]

Default (no options): installs the polecat-works.desktop launcher into
\${DESKTOP_ENTRY_DIR:-\${HOME}/.local/share/applications}.

Options:
  --autostart      Also link desktop launcher into ~/.config/autostart
  --build-rust     Build and install both polecat_sk and polecat_rt_core PyO3 wheels via maturin
  --seed-db        Run 'uv run polecat-seed-db' to populate local SQLite databases
  --tauri-bundle   Build the polecatworks_app React frontend and Tauri v2 release binary
  --full           Run --build-rust, --seed-db, --tauri-bundle, then install launcher
  -h, --help       Show this help message and exit
EOF
}

for arg in "$@"; do
  case "${arg}" in
    --autostart)
      ENABLE_AUTOSTART=1
      ;;
    --build-rust)
      BUILD_RUST=1
      ;;
    --seed-db)
      SEED_DB=1
      ;;
    --tauri-bundle)
      BUILD_TAURI=1
      ;;
    --full)
      BUILD_RUST=1
      SEED_DB=1
      BUILD_TAURI=1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: ${arg}" >&2
      usage >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
APPS_DIR="${DESKTOP_ENTRY_DIR:-${HOME}/.local/share/applications}"
DESKTOP_FILE="${APPS_DIR}/polecat-works.desktop"

if [[ -d "${REPO_ROOT}/venv" ]]; then
  VENV_DIR="${REPO_ROOT}/venv"
elif [[ -d "${REPO_ROOT}/.venv" ]]; then
  VENV_DIR="${REPO_ROOT}/.venv"
else
  VENV_DIR="${REPO_ROOT}/.venv"
fi

ICON_FILE="${REPO_ROOT}/logo_desktop.png"
if [[ ! -f "${ICON_FILE}" ]]; then
  ICON_FILE="${REPO_ROOT}/polecatworks_app/src-tauri/icons/icon.png"
fi

if [[ "${BUILD_RUST}" -eq 1 ]]; then
  echo "Building polecat_sk (ShapeKernel) & polecat_rt_core (Runtime) PyO3 kernels (v${POLECAT_VERSION})..."
  VIRTUAL_ENV="${VENV_DIR}" PATH="${HOME}/.cargo/bin:${PATH}" \
    uvx maturin develop --release -m "${REPO_ROOT}/polecat_sk/Cargo.toml"
  VIRTUAL_ENV="${VENV_DIR}" PATH="${HOME}/.cargo/bin:${PATH}" \
    uvx maturin develop --release -m "${REPO_ROOT}/polecat_rt/rust_compute/Cargo.toml"
  (cd "${REPO_ROOT}" && uv pip install --no-deps -e .)
fi

if [[ "${SEED_DB}" -eq 1 ]]; then
  echo "Seeding materials & propellants database..."
  (cd "${REPO_ROOT}" && uv run polecat-seed-db)
fi

if [[ "${BUILD_TAURI}" -eq 1 ]]; then
  echo "Building Polecat Works v${POLECAT_VERSION} Tauri v2 desktop app (polecatworks_app)..."
  (cd "${REPO_ROOT}/polecatworks_app" && npm install && npm run build)
  (cd "${REPO_ROOT}/polecatworks_app/src-tauri" && PATH="${HOME}/.cargo/bin:${PATH}" cargo build --release)
fi

TAURI_BIN="${REPO_ROOT}/polecatworks_app/src-tauri/target/release/polecat-works-desktop"
if [[ -x "${TAURI_BIN}" ]]; then
  LAUNCH_EXEC="${TAURI_BIN}"
else
  LAUNCH_EXEC="bash -lc 'cd \"${REPO_ROOT}/polecatworks_app\" && npm run tauri dev'"
fi

mkdir -p "${APPS_DIR}"

cat > "${DESKTOP_FILE}" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Polecat Works
Comment=Polecat Works v${POLECAT_VERSION} — Multi-Regime Propulsion CEM & ShapeKernel Workstation
Path=${REPO_ROOT}
Exec=${LAUNCH_EXEC}
Icon=${ICON_FILE}
Terminal=false
Categories=Science;Engineering;Education;
Keywords=Rocket;Propulsion;ShapeKernel;CAD;FEA;CalculiX;Polecat;TVC;CHF;
StartupWMClass=polecat-works-desktop
X-Polecat-Version=${POLECAT_VERSION}
EOF

chmod +x "${DESKTOP_FILE}"
echo "Installed Ubuntu 26.04 Tauri v2 desktop launcher (v${POLECAT_VERSION}) at: ${DESKTOP_FILE}"

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "${APPS_DIR}" || true
fi

if [[ "${ENABLE_AUTOSTART}" -eq 1 ]]; then
  AUTOSTART_TARGET_DIR="${AUTOSTART_DIR:-${HOME}/.config/autostart}"
  mkdir -p "${AUTOSTART_TARGET_DIR}"
  ln -sf "${DESKTOP_FILE}" "${AUTOSTART_TARGET_DIR}/polecat-works.desktop"
  echo "Linked autostart launcher at: ${AUTOSTART_TARGET_DIR}/polecat-works.desktop"
fi
