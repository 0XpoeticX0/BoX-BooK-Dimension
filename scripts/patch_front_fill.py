for path in [
    "android_native_app/app/src/main/assets/www/index.html",
    "BoxDimensioning/ui/mobile.html",
    "BoxDimensioning/app/static/mobile.html"
]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    # Fix the face fill: only fill the 4 primary front corners (pts[0..3]), not all 8 in a zigzag!
    old_fill = '''        // 1. Subtle physical polygon face fill
        ctx.beginPath();
        ctx.moveTo(pts[0].x, pts[0].y);
        for (let i = 1; i < N; i++) ctx.lineTo(pts[i].x, pts[i].y);
        ctx.closePath();
        ctx.fillStyle = "rgba(0, 255, 163, 0.08)";
        ctx.fill();'''

    new_fill = '''        // 1. Subtle physical front face fill
        if (N >= 4) {
          ctx.beginPath();
          ctx.moveTo(pts[0].x, pts[0].y);
          ctx.lineTo(pts[1].x, pts[1].y);
          ctx.lineTo(pts[2].x, pts[2].y);
          ctx.lineTo(pts[3].x, pts[3].y);
          ctx.closePath();
          ctx.fillStyle = "rgba(0, 255, 163, 0.08)";
          ctx.fill();
        }'''

    if old_fill in text:
        text = text.replace(old_fill, new_fill, 1)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Patched face fill in {path}")
    else:
        print(f"Marker not found in {path}")
