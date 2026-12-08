@echo off
set "ADB=D:\project_PLF\Robot\tools\platform-tools\adb.exe"
"%ADB%" connect 10.17.16.254:5555
cd /d "D:\project_PLF\Robot\tools\scrcpy\scrcpy-win64-v5.0.1"
scrcpy.exe -s 10.17.16.254:5555
