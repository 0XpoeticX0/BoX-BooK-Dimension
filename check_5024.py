with open(r'E:\Compitation\mobile_html_step_5024.html', 'r', encoding='utf-8', errors='ignore') as f:
    text = f.read()

import re

# find if there were dist-btn in step 5024
print("Has 45cm in 5024?", "45" in text)
matches = re.findall(r'(\d+cm)', text)
print("cm matches in 5024:", matches)

with open(r'E:\Compitation\ui\mobile.html', 'r', encoding='utf-8', errors='ignore') as f:
    current = f.read()

matches_curr = re.findall(r'(\d+cm)', current)
print("cm matches in current mobile.html:", matches_curr)
