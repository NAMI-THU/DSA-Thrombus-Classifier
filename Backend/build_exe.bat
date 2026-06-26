@echo off
REM ===================================================================
REM  Builds the backend into a standalone onedir bundle.
REM  Run this from inside the Backend directory.
REM
REM  Usage:   build_exe.bat [cpu|gpu]      (omit to be asked interactively)
REM  Result:  dist\BackendService-cpu\BackendService.exe    (CPU build)
REM           dist\BackendService-cuda\BackendService.exe   (GPU/CUDA build)
REM  The whole dist\BackendService-<variant> folder is what you ship - no
REM  Python, no venv and no pip required on the target machine.
REM ===================================================================

echo === Removing previous build environment ===
if exist build-venv rmdir /s /q build-venv

echo === Creating a clean build environment (Python 3.12) ===
REM The pinned dependencies (scipy, numpy, torch, ...) only ship prebuilt wheels
REM for Python 3.12. A newer interpreter (3.13/3.14) forces a source build of
REM scipy, which needs a Fortran compiler and fails. Pin to 3.12 via the py launcher.
py -3.12 -m venv build-venv
if errorlevel 1 (
    echo.
    echo ERROR: Python 3.12 not found. Install it from
    echo   https://www.python.org/downloads/release/python-31210/
    echo and run this script again.
    pause
    exit /b 1
)
call build-venv\Scripts\activate

echo === Upgrading pip ===
python -m pip install --upgrade pip

echo === Choosing the PyTorch variant ===
REM Optional first argument: "cpu" or "gpu" (alias "cuda"). If omitted, we ask.
set "TORCH_MODE=%~1"
if /i "%TORCH_MODE%"=="cuda" set "TORCH_MODE=gpu"
if /i "%TORCH_MODE%"=="cpu" goto modeset
if /i "%TORCH_MODE%"=="gpu" goto modeset
echo.
echo   GPU (CUDA): faster classification, but the bundle is ~2 GB larger. The end
echo               user needs an NVIDIA GPU and a recent driver (NOT the CUDA
echo               Toolkit - the CUDA runtime is bundled inside the torch wheel).
echo   CPU:        much smaller, runs on any machine. Recommended for distribution.
echo.
set /p "ANSWER=Install the CUDA/GPU build of PyTorch? [y/N]: "
if /i "%ANSWER%"=="y" (set "TORCH_MODE=gpu") else (set "TORCH_MODE=cpu")
:modeset
if /i "%TORCH_MODE%"=="gpu" (set "SUFFIX=cuda") else (set "SUFFIX=cpu")
echo Selected PyTorch variant: %TORCH_MODE%  (output: BackendService-%SUFFIX%)

echo === Installing PyTorch (%TORCH_MODE%) ===
if /i "%TORCH_MODE%"=="cpu" (
    REM CPU wheels from the CPU index. They satisfy the torch~=2.6.0 /
    REM torchvision~=0.21.0 pins, so the later -r step keeps them as-is.
    pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
    if errorlevel 1 goto piperror
) else (
    REM GPU: force the CUDA 12.6 wheels EXPLICITLY via the cu126 index, regardless
    REM of whether the cu126 --extra-index-url line is commented out in
    REM requirements.txt. The +cu126 local version exists only on that index,
    REM so the resolution is unambiguous.
    pip install torch==2.6.0+cu126 torchvision==0.21.0+cu126 --extra-index-url https://download.pytorch.org/whl/cu126
    if errorlevel 1 goto piperror
)

echo === Installing remaining dependencies ===
REM torch/torchvision are already satisfied above and will not be replaced.
pip install -r requirements.txt
if errorlevel 1 goto piperror
pip install pyinstaller
if errorlevel 1 goto piperror

echo === Building (this takes a while) ===
REM Always invoke via `python -m PyInstaller` so it uses THIS venv's packages.
REM A globally installed `pyinstaller` would build against the global site-packages
REM and miss flask/torch/etc., causing ModuleNotFoundError at runtime.
python -m PyInstaller --noconfirm --clean server.spec
if errorlevel 1 goto piperror

echo === Renaming output to BackendService-%SUFFIX% ===
if exist "dist\BackendService-%SUFFIX%" rmdir /s /q "dist\BackendService-%SUFFIX%"
move "dist\BackendService" "dist\BackendService-%SUFFIX%" >nul
if errorlevel 1 goto piperror

call deactivate
echo.
echo === Done (%TORCH_MODE% build). Bundle is in dist\BackendService-%SUFFIX%\ ===
echo Test it with:  dist\BackendService-%SUFFIX%\BackendService.exe
echo.
pause
exit /b 0

:piperror
echo.
echo ERROR: a build step failed (see the output above). The build environment is
echo left intact for inspection. Fix the issue and re-run this script.
call deactivate
echo.
pause
exit /b 1
