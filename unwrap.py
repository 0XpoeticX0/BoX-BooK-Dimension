with open(r'E:\Compitation\mobile_html_step_5024.html', 'r', encoding='utf-8', errors='ignore') as f:
    text = f.read()

import json
try:
    decoded = json.loads(text)
except:
    decoded = text.encode().decode('unicode_escape')

with open(r'E:\Compitation\mobile_html_step_5024_unwrapped.html', 'w', encoding='utf-8') as f:
    f.write(decoded)

print("Total lines:", len(decoded.splitlines()))
