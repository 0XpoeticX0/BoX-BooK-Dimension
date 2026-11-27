"""
Box Dimensioning AI — Native Android APK Server
===============================================
Runs the backend API server for the native BoxDim Android app, provides direct
APK download endpoints, and generates scannable QR codes for direct APK download.
"""

import os
import socket
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def get_local_ip() -> str:
    """Find local network IP address for phone connectivity."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"

def print_banner(ip: str, port: int):
    apk_url = f"http://{ip}:{port}/download/app.apk"
    local_apk = Path(__file__).resolve().parent.parent / "BoxDim-AI.apk"
    print("=" * 72)
    print("  📦  BOXDIM AI — NATIVE ANDROID APK SERVER")
    print("=" * 72)
    print(f"\n  📱 Direct APK Download URL:  {apk_url}")
    print(f"  💻 Direct Local APK File:    {local_apk}\n")
    print("  📱 SCAN THIS QR CODE WITH YOUR PHONE CAMERA TO DIRECTLY DOWNLOAD APK:")
    print("-" * 72)
    try:
        import qrcode
        qr = qrcode.QRCode(box_size=1, border=2)
        qr.add_data(apk_url)
        qr.make(fit=True)
        qr.print_ascii(invert=True)
    except Exception as e:
        print(f"  (Could not render ASCII QR code: {e})")
    print("-" * 72)
    print("  NATIVE APK INSTALLATION:")
    print(f"  • Open phone camera and scan QR to download: {apk_url}")
    print(f"  • Or install via ADB: adb install -r BoxDim-AI.apk")
    print("=" * 72 + "\n")

if __name__ == "__main__":
    import uvicorn
    from src.camera.usb_phone_bridge import USBPhoneBridge

    ip = get_local_ip()
    port = 8000
    print_banner(ip, port)

    # Automatically initialize USB Android bridge if phone is connected
    try:
        bridge = USBPhoneBridge()
        ready, msg = bridge.is_phone_ready()
        if ready:
            print(f"  ⚡ USB Android Phone Detected: {msg}")
            bridge.reverse_port(port, port)
            bridge.launch_chrome_on_phone("http://localhost:8000/mobile")
            print(f"  🚀 Real-time Camera Scanner opened on phone: http://localhost:8000/mobile")
        else:
            print(f"  ℹ️  USB Phone status: {msg}")
    except Exception as e:
        print(f"  (USB bridge auto-setup note: {e})")

    print(f"\n  ✨ Server running on http://{ip}:{port} (PC Dashboard: http://localhost:{port})\n")
    uvicorn.run("app.server:app", host="0.0.0.0", port=port, reload=False, log_level="info")
