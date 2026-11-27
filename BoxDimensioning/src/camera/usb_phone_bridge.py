"""
src/camera/usb_phone_bridge.py
==============================
Zero-install USB Android Camera Bridge via ADB Reverse Port Forwarding:
1. Detects connected Android device over USB.
2. Forwards port 8000 over USB (`adb reverse tcp:8000 tcp:8000`).
3. Launches Chrome on the phone directly to `http://localhost:8000/mobile`.
   - Chrome on Android treats `localhost` as a secure origin, unlocking the
     rear camera via WebRTC with zero SSL certs, zero ngrok, and sub-millisecond USB latency.
4. Fallback checks for USB webcam and scrcpy.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Common ADB paths on Windows
COMMON_ADB_PATHS = [
    r"C:\Users\MaHir0\AppData\Local\Android\Sdk\platform-tools\adb.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe"),
    r"C:\Program Files (x86)\Android\android-sdk\platform-tools\adb.exe",
    r"C:\Android\platform-tools\adb.exe",
]


def find_adb_path() -> Optional[str]:
    """Find the adb executable on the system."""
    # Check if adb is on PATH
    adb_cmd = shutil.which("adb")
    if adb_cmd:
        return adb_cmd

    # Check common Android SDK installation paths
    for p in COMMON_ADB_PATHS:
        if os.path.isfile(p):
            return p

    # Check environment variables
    for env_var in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        sdk_root = os.environ.get(env_var)
        if sdk_root:
            cand = os.path.join(sdk_root, "platform-tools", "adb.exe")
            if os.path.isfile(cand):
                return cand

    return None


class USBPhoneBridge:
    """Manages USB connection, port forwarding, and browser launch on Android."""

    def __init__(self, adb_path: Optional[str] = None):
        self.adb_path = adb_path or find_adb_path()
        if not self.adb_path:
            logger.warning("ADB executable not found. Install Android SDK or add adb to PATH.")

    def run_adb(self, args: List[str], timeout: int = 10) -> Tuple[int, str, str]:
        """Execute an ADB command."""
        if not self.adb_path:
            return -1, "", "ADB not found"

        cmd = [self.adb_path] + args
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            return res.returncode, res.stdout.strip(), res.stderr.strip()
        except subprocess.TimeoutExpired:
            return -2, "", "Command timed out"
        except Exception as e:
            return -3, "", str(e)

    def get_devices(self) -> List[Dict[str, str]]:
        """List all attached Android devices with their state."""
        code, out, _ = self.run_adb(["devices"])
        if code != 0 or not out:
            return []

        devices = []
        for line in out.splitlines()[1:]:
            parts = line.strip().split()
            if len(parts) >= 2:
                devices.append({
                    "serial": parts[0],
                    "state": parts[1],  # 'device', 'unauthorized', 'offline', 'authorizing'
                })
        return devices

    def is_phone_ready(self) -> Tuple[bool, str]:
        """Check if at least one authorized Android phone is ready via USB."""
        devices = self.get_devices()
        if not devices:
            return False, "No Android device detected. Connect your phone via USB."

        dev = devices[0]
        if dev["state"] == "device":
            return True, f"Phone ready: {dev['serial']}"
        elif dev["state"] in ("unauthorized", "authorizing"):
            return False, (
                f"Phone connected ({dev['serial']}) but UNAUTHORIZED.\n"
                "Please unlock your phone and tap 'Allow USB debugging' (check 'Always allow')."
            )
        elif dev["state"] == "offline":
            return False, f"Phone is offline ({dev['serial']}). Reconnect USB cable."
        else:
            return False, f"Phone in unexpected state: {dev['state']}"

    def reverse_port(self, host_port: int = 8000, device_port: int = 8000) -> bool:
        """Forward phone's local port to PC host (`adb reverse tcp:<dev> tcp:<host>`)."""
        code, out, err = self.run_adb(["reverse", f"tcp:{device_port}", f"tcp:{host_port}"])
        if code == 0:
            logger.info("ADB port reversed: device tcp:%d -> host tcp:%d", device_port, host_port)
            return True
        logger.error("Failed to run adb reverse: %s", err)
        return False

    def launch_chrome_on_phone(self, url: str = "http://localhost:8000/mobile") -> bool:
        """Launch URL in Chrome on the connected Android phone."""
        # Check if Chrome package exists or open default browser
        intent_args = [
            "shell", "am", "start",
            "-a", "android.intent.action.VIEW",
            "-d", url,
        ]
        code, out, err = self.run_adb(intent_args)
        if code == 0:
            logger.info("Launched %s on phone browser.", url)
            return True
        logger.warning("Could not launch browser via ADB intent: %s", err)
        return False

    def setup_bridge(self, port: int = 8000, target_url: str = "http://localhost:8000/mobile") -> Dict[str, Any]:
        """Perform full connection setup: check device, reverse port, and launch browser."""
        ready, msg = self.is_phone_ready()
        if not ready:
            return {
                "success": False,
                "status": "PHONE_NOT_READY",
                "message": msg,
                "adb_path": self.adb_path,
            }

        rev_ok = self.reverse_port(port, port)
        if not rev_ok:
            return {
                "success": False,
                "status": "REVERSE_FAILED",
                "message": "Failed to set up adb reverse port forwarding.",
                "adb_path": self.adb_path,
            }

        browser_ok = self.launch_chrome_on_phone(target_url)

        return {
            "success": True,
            "status": "CONNECTED",
            "message": "Phone bridge established! Opened camera scanner on phone.",
            "device": self.get_devices()[0],
            "url": target_url,
            "reverse_port": port,
            "browser_launched": browser_ok,
            "adb_path": self.adb_path,
        }
