@echo off
title Box Dimensioning AI - Mobile App Server
cd /d "%~dp0\BoxDimensioning"
echo ======================================================================
echo Starting Box Dimensioning Server for Android Phone & VM...
echo ======================================================================
python run_mobile_app.py
pause
