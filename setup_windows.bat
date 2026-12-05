@echo off
cd /d "%~dp0"
where python >nul 2>&1 || (echo Install Python 3.11 or 3.12 and add it to PATH.& pause & exit /b 1)
where npm >nul 2>&1 || (echo Install Node.js 22 LTS and reopen this window.& pause & exit /b 1)
if not exist .venv\Scripts\python.exe python -m venv .venv
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto fail
if not exist .env copy .env.example .env >nul
pushd frontend
call npm install
if errorlevel 1 goto fail
call npm run build
if errorlevel 1 goto fail
popd
echo Setup completed. Edit .env to add your Groq key, then run start_windows.bat.
pause
exit /b 0
:fail
echo Setup failed. Copy the error above to ChatGPT.
pause
exit /b 1
