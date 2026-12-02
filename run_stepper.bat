@echo off
rem Starts the stepper GUI (Toby's GUI with the Map + Tiling tab) from this folder.
rem The first time on the stepper it copies the machine's settings from machines\stepper2 into this folder
rem (git ignores those copies, so the GUI can save over them) and the latent vision model from Toby's folder.
setlocal
cd /d "%~dp0"
set "TOBY=C:\Users\User\Desktop\stepper-pyside"

if not exist "stepper2.toml" copy "machines\stepper2\stepper2.toml" "stepper2.toml" >nul
if not exist "machine_config.toml" copy "machines\stepper2\machine_config.toml" "machine_config.toml" >nul
if not exist "stage_calibration_reconstructed_2.json" copy "machines\stepper2\stage_calibration_reconstructed_2.json" "stage_calibration_reconstructed_2.json" >nul
if not exist "checkpoints\latent_vision\best_model.pth" if exist "%TOBY%\checkpoints\latent_vision\best_model.pth" (
    echo Copying the latent vision model from %TOBY% ...
    copy "%TOBY%\checkpoints\latent_vision\best_model.pth" "checkpoints\latent_vision\best_model.pth" >nul
)

rem Python: this folder's .venv if it can run the GUI (an old-GUI .venv has no PySide6), else Toby's venv, else uv
set "PY="
if exist ".venv\Scripts\python.exe" ".venv\Scripts\python.exe" -c "import PySide6" >nul 2>&1 && set "PY=.venv\Scripts\python.exe"
if not defined PY if exist "%TOBY%\venv\Scripts\python.exe" set "PY=%TOBY%\venv\Scripts\python.exe"
if defined PY (
    "%PY%" src\gui.py stepper2.toml
) else (
    uv run --all-extras src\gui.py stepper2.toml
)
pause
