@echo off
rem Windows counterpart of specvis.sh.
rem
rem     python\specvis.bat setup        create python\.venv (needs Python 3.11 installed)
rem     python\specvis.bat app          the ReFreM perimetry app
rem     python\specvis.bat perimetry    one eye, simple dialog instead of the app
rem     python\specvis.bat build-table  normal table from the pilot sessions
rem     python\specvis.bat redraw-maps  redraw the maps of saved sessions
rem     python\specvis.bat compare-stimulus <run> <run> ...  compare runs made with different stripes
rem     python\specvis.bat block2       Block 2 quick test (orientation x rate; see run_block2.py)
rem     python\specvis.bat flicker      Block 2 flicker perimetry (4-2 per spot x frequency; see run_flicker.py)
rem     python\specvis.bat test         every check in python\tests
rem     python\specvis.bat calibrate    measure the screen with the ColorCAL
rem     python\specvis.bat uniformity   screen evenness: one grey at 9 places, ring targets
rem     python\specvis.bat flatfield    flat-field maps: import (--median), --list, --check
rem     python\specvis.bat preflight    check screen, ColorCAL, scale, eye tracker
rem     python\specvis.bat tracker-setup   once: python\.venv-tobii (Python 3.10 + tobii-research)
rem     python\specvis.bat tracker-bridge  the eye-tracker bridge on its own (app / perimetry
rem                                        start it themselves when it is not running)
rem     python\specvis.bat tracker-display show / set the tracker's screen geometry
rem
rem Results are saved in python\output\ (never on GitHub).

setlocal
rem Python UTF-8 mode: files are written as UTF-8 (the practice tick mark in trials.csv),
rem not in the old Windows code page, which has no tick and stopped the save (7 Dec 2026).
set "PYTHONUTF8=1"
set "HERE=%~dp0"
set "PY=%HERE%.venv\Scripts\python.exe"

if /I "%~1"=="setup" goto setup
if /I "%~1"=="tracker-setup" goto trackersetup
if /I "%~1"=="tracker-bridge" goto trackerbridge
if not exist "%PY%" (
    echo python\.venv not found. Create it first:  python\specvis.bat setup
    exit /b 1
)
if /I "%~1"=="app"         ( call :startbridge & "%PY%" "%HERE%run_app.py" & call :stopbridge & exit /b )
if /I "%~1"=="app-simple"  ( call :startbridge & "%PY%" "%HERE%run_app.py" --simple & call :stopbridge & exit /b )
if /I "%~1"=="perimetry"   ( call :startbridge & "%PY%" "%HERE%run_perimetry.py" & call :stopbridge & exit /b )
if /I "%~1"=="block2"      ( call :startbridge & "%PY%" "%HERE%run_block2.py" %2 %3 %4 %5 %6 %7 %8 %9 & call :stopbridge & exit /b )
if /I "%~1"=="flicker"     ( call :startbridge & "%PY%" "%HERE%run_flicker.py" %2 %3 %4 %5 %6 %7 %8 %9 & call :stopbridge & exit /b )
if /I "%~1"=="build-table" ( "%PY%" "%HERE%build_prior_table.py" %2 %3 %4 %5 & exit /b )
if /I "%~1"=="redraw-maps" ( "%PY%" "%HERE%redraw_maps.py" %2 %3 %4 %5 & exit /b )
if /I "%~1"=="compare-stimulus" ( "%PY%" "%HERE%tools\compare_stimulus.py" %2 %3 %4 %5 %6 %7 %8 %9 & exit /b )
if /I "%~1"=="compare-flatfield" ( "%PY%" "%HERE%tools\compare_flatfield.py" %2 & exit /b )
if /I "%~1"=="show-points" ( "%PY%" "%HERE%tools\show_points.py" %2 & exit /b )
if /I "%~1"=="test"        ( "%PY%" "%HERE%run_tests.py" & exit /b )
if /I "%~1"=="calibrate"   ( "%PY%" "%HERE%tools\calibrate_photometer.py" %2 %3 %4 %5 %6 %7 %8 %9 & exit /b )
if /I "%~1"=="uniformity"  ( "%PY%" "%HERE%tools\screen_uniformity.py" %* & exit /b )
if /I "%~1"=="flatfield"   ( "%PY%" "%HERE%tools\flatfield.py" %* & exit /b )
if /I "%~1"=="preflight"   ( "%PY%" "%HERE%tools\preflight.py" %2 %3 %4 %5 %6 %7 %8 %9 & exit /b )
if /I "%~1"=="display"     ( "%PY%" "%HERE%tools\measure_display.py" %2 %3 %4 %5 %6 %7 %8 %9 & exit /b )
if /I "%~1"=="tracker-display" ( "%PY%" "%HERE%tools\tracker_display.py" %2 %3 %4 %5 %6 %7 %8 %9 & exit /b )
echo usage: python\specvis.bat {setup^|app^|app-simple^|perimetry^|block2^|flicker^|build-table^|redraw-maps^|compare-stimulus^|test^|display^|calibrate^|uniformity^|flatfield^|preflight^|tracker-setup^|tracker-bridge^|tracker-display}
exit /b 2

:trackersetup
rem The Tobii Pro SDK (tobii-research) is published for Python 3.10 only.
where py >nul 2>nul || ( echo The Python launcher "py" was not found. Install Python 3.10 from python.org. & exit /b 1 )
py -3.10 -m venv "%HERE%.venv-tobii"
if errorlevel 1 (
    echo Could not create python\.venv-tobii. Install Python 3.10 ^(64-bit^) from python.org first.
    exit /b 1
)
"%HERE%.venv-tobii\Scripts\python.exe" -m pip install --upgrade pip
"%HERE%.venv-tobii\Scripts\python.exe" -m pip install tobii-research
echo Done. Before each session:  python\specvis.bat tracker-bridge
exit /b 0

:startbridge
rem Lab report 17 Nov: the app starts the eye-tracker bridge itself, in its own
rem (minimised) window, unless one is already running (it holds UDP 127.0.0.1:5556).
rem No python\.venv-tobii (no tracker on this PC) or SPECVIS_NO_BRIDGE=1: nothing is started.
if defined SPECVIS_NO_BRIDGE exit /b 0
if not exist "%HERE%.venv-tobii\Scripts\python.exe" exit /b 0
netstat -ano -p UDP | findstr /C:"127.0.0.1:5556 " >nul && (
    echo Eye-tracker bridge already running.
    exit /b 0
)
echo Starting the eye-tracker bridge in its own window ^(Tobii bridge, minimised^)...
start "Tobii bridge" /MIN cmd /k ""%HERE%.venv-tobii\Scripts\python.exe" "%HERE%tools\tobii_bridge.py""
set "STARTED_BRIDGE=1"
exit /b 0

:stopbridge
rem Lab report 17 Nov: closing the app also closes the bridge -- only one this script
rem started (a bridge run by hand with tracker-bridge is left alone).
if not defined STARTED_BRIDGE exit /b 0
echo Closing the eye-tracker bridge...
taskkill /FI "WINDOWTITLE eq Tobii bridge*" /T /F >nul 2>nul
set "STARTED_BRIDGE="
exit /b 0

:trackerbridge
if not exist "%HERE%.venv-tobii\Scripts\python.exe" (
    echo python\.venv-tobii not found. Run first:  python\specvis.bat tracker-setup
    exit /b 1
)
"%HERE%.venv-tobii\Scripts\python.exe" "%HERE%tools\tobii_bridge.py" %2 %3 %4
exit /b

:setup
where py >nul 2>nul && (py -3.11 -m venv "%HERE%.venv") || (python -m venv "%HERE%.venv")
if errorlevel 1 (
    echo Could not create the environment. Install Python 3.11 from python.org first.
    exit /b 1
)
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install -r "%HERE%requirements.txt"
echo Done. Try:  python\specvis.bat app
exit /b 0
