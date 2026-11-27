"""
scripts/install_apk.py
======================
One-click installer and launcher for the native BoxDim AI Android APK:
1. Automatically detects any USB connected Android phone or emulator via ADB.
2. Installs or upgrades BoxDim-AI.apk (with -r replace flag).
3. Configures ADB reverse port forwarding (tcp:8000 -> tcp:8000).
4. Launches the full standalone native app (com.boxdim.ai/.MainActivity).
"""

import os
import subprocess
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in [PROJECT_ROOT, os.path.join(PROJECT_ROOT, "BoxDimensioning")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from src.camera.usb_phone_bridge import USBPhoneBridge


def main():
    print("=" * 72)
    print("  📦 BOXDIM AI — ONE-CLICK NATIVE ANDROID APK INSTALLER")
    print("=" * 72)

    apk_path = os.path.join(PROJECT_ROOT, "BoxDim-AI.apk")
    if not os.path.exists(apk_path):
        apk_path = os.path.join(PROJECT_ROOT, "android_native_app", "app", "build", "outputs", "apk", "release", "app-release.apk")

    if not os.path.exists(apk_path):
        print(f"\n❌ Error: APK not found at {apk_path}")
        print("   Please build the APK first using: cd android_native_app && .\\gradlew assembleRelease")
        sys.exit(1)

    apk_size_mb = os.path.getsize(apk_path) / (1024 * 1024)
    print(f"\n[1/4] Found APK: {apk_path} ({apk_size_mb:.2f} MB)")

    bridge = USBPhoneBridge()
    if not bridge.adb_path:
        print("\n❌ Error: ADB binary not found in PATH or Android SDK.")
        sys.exit(1)

    print(f"[2/4] Using ADB binary: {bridge.adb_path}")

    # Check for connected Android phone
    ready, msg = bridge.is_phone_ready()
    print(f"[3/4] Checking connected phone: {msg}")

    if not ready:
        print("\n⚠️  No Android phone detected:")
        print("   1. Connect your Android phone with a USB cable.")
        print("   2. Enable Developer Options -> USB Debugging on your phone.")
        print("   3. On phone screen: tap 'Allow USB debugging'.")
        print("   4. Re-run: python scripts/install_apk.py")
        print("\nAlternatively, download and install directly on your phone:")
        print(f"   • Download link: http://<PC_IP>:8000/download/app.apk")
        sys.exit(1)

    # Install APK via ADB
    print(f"[4/4] Installing {os.path.basename(apk_path)} to device...")
    res = subprocess.run([bridge.adb_path, "install", "-r", apk_path], capture_output=True, text=True)
    if "Success" in res.stdout or res.returncode == 0:
        print("      ✅ Installation SUCCESSFUL!")
    else:
        print(f"      ❌ Installation output: {res.stdout.strip()} {res.stderr.strip()}")
        sys.exit(1)

    # Reverse port 8000
    bridge.reverse_port(8000, 8000)
    print("      ⚡ Port 8000 reverse mapped (tcp:8000 -> tcp:8000)")

    # Launch native activity
    print("🚀 Launching native BoxDim AI app on phone...")
    subprocess.run([bridge.adb_path, "shell", "am", "start", "-n", "com.boxdim.ai/.MainActivity"], capture_output=True)

    print("\n" + "=" * 72)
    print("  ✨ NATIVE ANDROID APP INSTALLED & RUNNING!")
    print("  • Package: com.boxdim.ai")
    print("  • Activity: com.boxdim.ai.MainActivity")
    print("  • Reverse bridge: tcp:8000 -> tcp:8000 (active)")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
