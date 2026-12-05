import os
import re
import shutil
import subprocess
import sys
from glob import glob
from pathlib import Path

SCENE_SCRIPT = Path(__file__).with_name("scene.py")


def _version_key(path):
    return [int(n) for n in re.findall(r"\d+", Path(path).parent.name)]


def find_blender(explicit=None):
    candidates = [explicit, os.environ.get("BLENDER_PATH"), shutil.which("blender")]
    if sys.platform == "win32":
        for root in {os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramFiles(x86)")} - {None}:
            installed = glob(os.path.join(root, "Blender Foundation", "Blender*", "blender.exe"))
            candidates += sorted(installed, key=_version_key, reverse=True)
            candidates.append(os.path.join(root, "Steam", "steamapps", "common", "Blender", "blender.exe"))
    elif sys.platform == "darwin":
        candidates.append("/Applications/Blender.app/Contents/MacOS/Blender")
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    return None


def build_command(blender, cache_path, background, scene_options=()):
    command = [str(blender)]
    if background:
        command.append("--background")
    command += ["--python-exit-code", "1", "--python", str(SCENE_SCRIPT),
                "--", "--cache", str(Path(cache_path).resolve()), *map(str, scene_options)]
    return command


def run(command):
    return subprocess.run(command, check=False).returncode
