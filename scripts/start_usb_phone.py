"""
scripts/start_usb_phone.py
==========================
One-click CLI runner to configure ADB reverse port forwarding,
verify connected Android device, and launch the real-time rear-camera
3D edge tracking scanner on phone Chrome at http://localhost:8000/mobile.
"""

import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in [PROJECT_ROOT, os.path.join(PROJECT_ROOT, "BoxDimensioning")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from src.camera.usb_phone_bridge import USBPhoneBridge


def main():
    print("=" * 72)
    print("  📱 BOXDIM AI — USB ANDROID CAMERA BRIDGE & REVERSE FORWARDING")
    print("=" * 72)

    bridge = USBPhoneBridge()
    if not bridge.adb_path:
        print("\n❌ Error: ADB executable not found.")
        print("   Please install Android platform-tools or add adb to PATH.")
        sys.exit(1)

    print(f"\n[1/3] Using ADB binary: {bridge.adb_path}")

    # Check device
    ready, msg = bridge.is_phone_ready()
    print(f"[2/3] Checking USB connected Android devices...")
    print(f"      {msg}")

    if not ready:
        print("\n⚠️  Action Required:")
        print("   1. Connect phone via USB cable.")
        print("   2. Enable Developer Options -> USB Debugging.")
        print("   3. On phone screen, tap 'Allow USB debugging' (check Always allow).")
        print("   4. Re-run this script.")
        sys.exit(1)

    # Reverse port 8000
    print(f"[3/3] Setting up USB reverse port forwarding: tcp:8000 -> tcp:8000...")
    if bridge.reverse_port(8000, 8000):
        print("      ✅ Port 8000 reversed successfully!")
    else:
        print("      ❌ Failed to reverse port. Check adb permissions.")
        sys.exit(1)

    mobile_url = "http://localhost:8000/mobile"
    print(f"\n🚀 Launching phone Chrome browser to: {mobile_url}")
    bridge.launch_chrome_on_phone(mobile_url)

    print("\n" + "=" * 72)
    print("  ✨ USB CAMERA BRIDGE READY!")
    print(f"  • Phone Web Scanner:    {mobile_url}")
    print(f"  • PC 3D Model HUD:      http://localhost:8000")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
