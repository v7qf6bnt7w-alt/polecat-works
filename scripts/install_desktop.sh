#!/usr/bin/env bash
set -euo pipefail

# Install Ubuntu 26.04 LTS desktop launcher for Polecat Works
ENABLE_AUTOSTART=0
for arg in "$@"; do
  case "${arg}" in
    --autostart)
      ENABLE_AUTOSTART=1
      ;;
    *)
      echo "Unknown option: ${arg}" >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
APPS_DIR="${DESKTOP_ENTRY_DIR:-${HOME}/.local/share/applications}"
DESKTOP_FILE="${APPS_DIR}/polecat-works.desktop"

if [[ -x "${REPO_ROOT}/venv/bin/python" ]]; then
  PYTHON_BIN="${REPO_ROOT}/venv/bin/python"
else
  PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
fi

ICON_FILE="${REPO_ROOT}/assets/polecat_icon.png"
if [[ ! -f "${ICON_FILE}" ]]; then
  ICON_FILE="${REPO_ROOT}/desktop/src-tauri/icons/icon.png"
fi

mkdir -p "${APPS_DIR}"

cat > "${DESKTOP_FILE}" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Polecat Works
Comment=Autonomous Solid Rocket Motor CEM, 3D CAD, CalculiX FEA & Self-Learning Workstation
Path=${REPO_ROOT}
Exec=env QT_QPA_PLATFORM=wayland;xcb "${PYTHON_BIN}" -m polecat.gui.app
Icon=${ICON_FILE}
Terminal=false
Categories=Science;Engineering;Education;
Keywords=Rocket;Propulsion;CAD;FEA;CalculiX;Polecat;
StartupWMClass=polecat-works
EOF

chmod +x "${DESKTOP_FILE}"
echo "Installed Ubuntu desktop launcher at: ${DESKTOP_FILE}"

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "${APPS_DIR}" || true
fi

if [[ "${ENABLE_AUTOSTART}" -eq 1 ]]; then
  AUTOSTART_TARGET_DIR="${AUTOSTART_DIR:-${HOME}/.config/autostart}"
  mkdir -p "${AUTOSTART_TARGET_DIR}"
  ln -sfn "${DESKTOP_FILE}" "${AUTOSTART_TARGET_DIR}/polecat-works.desktop"
  echo "Linked autostart entry at: ${AUTOSTART_TARGET_DIR}/polecat-works.desktop"
fi
