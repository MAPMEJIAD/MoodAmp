"""Give Windows a dedicated executable path for Charlie's GPU preference."""
import filecmp
import os
from pathlib import Path
import shutil
import subprocess
import sys
import winreg


def main():
    source = Path(sys.base_prefix) / "python.exe"
    player = Path(sys.executable).with_name("CharliePlayer.exe")
    if not player.exists() or not filecmp.cmp(source, player, shallow=False):
        shutil.copy2(source, player)
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER,
                          r"Software\Microsoft\DirectX\UserGpuPreferences") as key:
        winreg.SetValueEx(key, str(player), 0, winreg.REG_SZ, "GpuPreference=2;")
    env = os.environ.copy()
    env["PATH"] = str(source.parent) + os.pathsep + env["PATH"]
    return subprocess.call([str(player), "-m", "metal_girl", *sys.argv[1:]], env=env)


if __name__ == "__main__":
    raise SystemExit(main())
