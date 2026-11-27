with open(r'E:\Compitation\mobile_html_step_5024_clean.html', 'r', encoding='utf-8', errors='ignore') as f:
    text = f.read()

# Is it literal \n?
if r'\n' in text:
    print("Found literal backslash n, unescaping...")
    text = text.replace(r'\n', '\n').replace(r'\"', '"').replace(r'\/', '/')

with open(r'E:\Compitation\mobile_html_step_5024_clean.html', 'w', encoding='utf-8') as f:
    f.write(text)

print("Now lines:", len(text.splitlines()))
