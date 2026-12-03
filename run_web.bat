@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo  PRO.AGENTE - Observatorio Satelital (Edge-Cloud)
echo ============================================================
echo.

if exist ".venv\Scripts\python.exe" (
  echo Usando entorno virtual: .venv
  ".venv\Scripts\python.exe" app.py
) else (
  echo No se encontro .venv, usando el Python del sistema.
  echo Si TensorFlow falla, crea el entorno con:
  echo   python -m venv .venv --system-site-packages
  echo   .venv\Scripts\python.exe -m pip install -r requirements-web.txt
  echo.
  python app.py
)

echo.
echo El servidor se detuvo. Presiona una tecla para cerrar.
pause >nul
