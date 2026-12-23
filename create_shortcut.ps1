$desktopPath = [Environment]::GetFolderPath('Desktop')
$WshShell = New-Object -comObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut("$desktopPath\Voice Fatigue Detector.lnk")
$Shortcut.TargetPath = "pythonw.exe"
$Shortcut.Arguments = "e:\project\desktop_app.py"
$Shortcut.WorkingDirectory = "e:\project"
$Shortcut.WindowStyle = 1
$Shortcut.Save()
Write-Host "Shortcut created successfully on Desktop at $desktopPath\Voice Fatigue Detector.lnk"
