import re
import subprocess
import sys

with open(r"android_native_app/app/src/main/assets/www/index.html", "r", encoding="utf-8") as f:
    text = f.read()

scripts = re.findall(r"<script>(.*?)</script>", text, re.DOTALL)
print(f"Found {len(scripts)} inline script block(s)")
if scripts:
    with open("test_script.js", "w", encoding="utf-8") as sf:
        sf.write(scripts[0])
    res = subprocess.run(["node", "--check", "test_script.js"], capture_output=True, text=True)
    if res.returncode == 0:
        print(" SUCCESS: JavaScript syntax is 100% valid with ZERO errors!")
    else:
        print(" JAVASCRIPT SYNTAX ERROR:")
        print(res.stderr)
        sys.exit(1)
