#!/usr/bin/env bash
# PRO.AGENTE — Observatorio Satelital (lanzador para macOS / Linux)
set -euo pipefail
cd "$(dirname "$0")"

# Evitar el error críptico de "address already in use".
if command -v lsof >/dev/null 2>&1; then
  pid="$(lsof -nP -iTCP:8000 -sTCP:LISTEN -t 2>/dev/null | head -n 1 || true)"
  if [ -n "$pid" ]; then
    echo "El puerto 8000 ya está en uso (PID $pid)." >&2
    echo "Ciérralo con: kill $pid" >&2
    echo "Para verificar: lsof -nP -iTCP:8000 -sTCP:LISTEN" >&2
    exit 1
  fi
fi

if [ -x ".venv_mac/bin/python" ]; then
  echo "Usando entorno virtual: .venv_mac"
  exec ".venv_mac/bin/python" app.py
else
  echo "No se encontró .venv_mac. Créalo con:"
  echo "  python3 -m venv .venv_mac"
  echo "  .venv_mac/bin/python -m pip install -r requirements-web.txt"
  echo "  .venv_mac/bin/python -m pip install 'tensorflow==2.16.2'  # arm64 macOS"
  echo
  exec python3 app.py
fi
