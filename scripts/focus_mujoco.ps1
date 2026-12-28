Add-Type @"
using System;
using System.Runtime.InteropServices;
public static class Fore {
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hWnd);
    [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
    [DllImport("user32.dll")] public static extern bool BringWindowToTop(IntPtr hWnd);
}
"@

$deadline = (Get-Date).AddSeconds(90)
while ((Get-Date) -lt $deadline) {
    $window = Get-Process python -ErrorAction SilentlyContinue |
        Where-Object { $_.MainWindowTitle -like "MuJoCo*" -and $_.MainWindowHandle -ne 0 } |
        Select-Object -First 1
    if ($window) {
        [void][Fore]::ShowWindow($window.MainWindowHandle, 9)
        [void][Fore]::BringWindowToTop($window.MainWindowHandle)
        [void][Fore]::SetForegroundWindow($window.MainWindowHandle)
        exit 0
    }
    Start-Sleep -Milliseconds 400
}
exit 1
