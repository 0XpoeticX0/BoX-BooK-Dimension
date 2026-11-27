import json

with open(r'E:\Compitation\mobile_html_step_5024.html', 'r', encoding='utf-8', errors='ignore') as f:
    raw = f.read().strip()

# If it's enclosed in quotes, strip them or json load
if raw.startswith('"') and raw.endswith('"'):
    # try unescaping
    import ast
    try:
        content = ast.literal_eval(raw)
    except Exception:
        content = json.loads(raw)
else:
    content = raw

with open(r'E:\Compitation\mobile_html_step_5024_clean.html', 'w', encoding='utf-8') as f:
    f.write(content)

print("Saved clean, lines:", len(content.splitlines()))
