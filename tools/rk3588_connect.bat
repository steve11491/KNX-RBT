@echo off
set "ADB=D:\project_PLF\Robot\tools\platform-tools\adb.exe"
"%ADB%" connect 10.17.16.254:5555
"%ADB%" devices
echo.
echo === File transfer examples ===
echo push:  "%ADB%" push "C:\path\file.txt" /sdcard/Download/
echo pull:  "%ADB%" pull /sdcard/Download/file.txt "C:\path\"
echo shell: "%ADB%" shell
echo.
cmd /k
