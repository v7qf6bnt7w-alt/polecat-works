#!/usr/bin/env bash
set -euo pipefail

# Install Ubuntu 26.04 LTS desktop launcher for Polecat Works — TAS Engineering
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
APPS_DIR="${DESKTOP_ENTRY_DIR:-${HOME}/.local/share/applications}"
DESKTOP_FILE="${APPS_DIR}/polecat-works.desktop"

mkdir -p "${APPS_DIR}"

cat > "${DESKTOP_FILE}" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Polecat Works — TAS Engineering
Comment=Autonomous Solid Rocket Motor CEM, 3D CAD, CalculiX FEA & Self-Learning Workstation
Path=${REPO_ROOT}
Exec=env QT_QPA_PLATFORM=wayland;xcb "${REPO_ROOT}/.venv/bin/python" -m polecat.gui.app
Icon=${REPO_ROOT}/desktop/src-tauri/icons/icon.png
Terminal=false
Categories=Science;Engineering;Education;
Keywords=Rocket;Propulsion;CAD;FEA;CalculiX;Polecat;
StartupWMClass=polecat-works
EOF

chmod +x "${DESKTOP_FILE}"
echo "Installed Ubuntu desktop launcher at: ${DESKTOP_FILE}"
