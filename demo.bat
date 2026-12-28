@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set "ROOT=%CD%"
set "PY=%ROOT%\.venv\Scripts\python.exe"
set "POLICY=%ROOT%\policy\snapshot_iteration43100.pt"
set "SHA=57f026fdfffeaa7579d9fed8a3ebdd16df3b9f99215038dd02d248c972c09f68"
title Scaler Mimic Demo
if exist "%ROOT%\.venv\Scripts\pythonw.exe" start "" "%ROOT%\.venv\Scripts\pythonw.exe" "%ROOT%\scripts\splash.py"

if not exist "%POLICY%" goto lfs
for %%A in ("%POLICY%") do if %%~zA LSS 100000000 goto lfs
goto venv

:lfs
echo Fetching policy weights...
git -C "%ROOT%" lfs pull --include="policy/snapshot_iteration43100.pt"
if not exist "%POLICY%" (
  echo Missing policy: %POLICY%
  pause
  exit /b 1
)

:venv
if exist "%PY%" goto launch
echo Creating the Python environment. The first run installs PyTorch and MuJoCo.
where py >nul 2>&1
if errorlevel 1 (
  echo Python launcher "py" was not found.
  pause
  exit /b 1
)
py -3.12 -m venv "%ROOT%\.venv"
if errorlevel 1 py -3 -m venv "%ROOT%\.venv"
if errorlevel 1 goto fail
"%PY%" -m pip install --upgrade pip
if errorlevel 1 goto fail
"%PY%" -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto fail
"%PY%" -m pip install -r "%ROOT%\requirements.txt"
if errorlevel 1 goto fail

:launch
set "PYTHONNOUSERSITE=1"
set "PYTHONUNBUFFERED=1"
set "CUDA_VISIBLE_DEVICES="
set "OMP_NUM_THREADS=4"
set "OPENBLAS_NUM_THREADS=4"
set "PYTHONPATH=%ROOT%"
set "PYTHONHOME="
"%PY%" "%ROOT%\scripts\restore_pack_lf.py"
if errorlevel 1 goto fail
echo Opening the MuJoCo viewer...
start "" powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "%ROOT%\scripts\focus_mujoco.ps1"
"%PY%" -m scaler_supermimic.viewer --pack "%ROOT%\data" --checkpoint "%POLICY%" --checkpoint-sha256 %SHA% --expected-iteration 43100 --visual-urdf "%ROOT%\assets\urdf\scaler.urdf" --loop %*
if errorlevel 1 goto fail
exit /b 0

:fail
echo Demo failed.
pause
exit /b 1
