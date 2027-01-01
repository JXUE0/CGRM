@echo off
chcp 65001 >nul
title CGRM: con y sin la mochila
cd /d "%~dp0"
python\python.exe benchmarks\cloud\run.py --lang es %*
echo.
pause
