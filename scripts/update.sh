#!/usr/bin/env bash
set -e

pkill -f polecat || true
cd "$(dirname "$0")/.."

git fetch --all --tags
git pull origin main

uv sync
VIRTUAL_ENV="$(pwd)/.venv" PATH="$HOME/.cargo/bin:$PATH" \
  uvx maturin develop --release -m polecat_core/Cargo.toml
uv run polecat-seed-db

cd desktop
npm install
npm run build
npx tauri build
cd ..

./scripts/install_desktop.sh
echo "Update complete:"
uv run python -c "import polecat, polecat_core; print('polecat:', polecat.__version__, '| polecat_core:', polecat_core.version())"
