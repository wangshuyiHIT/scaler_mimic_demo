"""Topmost notice while the MuJoCo viewer is loading, then hand it the foreground."""

import ctypes
from ctypes import wintypes

import tkinter as tk

user32 = ctypes.windll.user32
user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.BringWindowToTop.argtypes = [wintypes.HWND]
user32.SetWindowPos.argtypes = [
    wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint,
]

HWND_TOPMOST = wintypes.HWND(-1)
HWND_NOTOPMOST = wintypes.HWND(-2)
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002


def find_mujoco():
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buffer = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buffer, length + 1)
        if buffer.value.startswith("MuJoCo"):
            found.append(hwnd)
            return False
        return True

    user32.EnumWindows(visit, 0)
    return found[0] if found else None


def reveal(hwnd):
    user32.ShowWindow(hwnd, 9)
    user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE)
    user32.BringWindowToTop(hwnd)
    user32.SetForegroundWindow(hwnd)
    user32.SetWindowPos(hwnd, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE)


def main():
    root = tk.Tk()
    root.title("Scaler MuJoCo")
    root.configure(bg="#1e1e1e")
    root.resizable(False, False)
    root.attributes("-topmost", True)
    tk.Label(
        root,
        text="正在打开 Scaler MuJoCo\n加载大约 20 秒，请不要重复点击",
        fg="white",
        bg="#1e1e1e",
        font=("Microsoft YaHei UI", 16),
        justify="center",
    ).pack(expand=True, fill="both", padx=24, pady=24)
    root.update_idletasks()
    width, height = 480, 150
    screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
    root.geometry(f"{width}x{height}+{(screen_w - width) // 2}+{(screen_h - height) // 3}")

    ticks = {"n": 0}

    def poll():
        hwnd = find_mujoco()
        if hwnd:
            root.destroy()
            reveal(hwnd)
            return
        ticks["n"] += 1
        if ticks["n"] > 150:
            root.destroy()
            return
        root.after(400, poll)

    root.after(400, poll)
    root.mainloop()


if __name__ == "__main__":
    main()
