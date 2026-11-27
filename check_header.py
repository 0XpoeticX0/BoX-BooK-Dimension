with open(r'E:\Compitation\mobile_html_step_5024.html', 'r', encoding='utf-8', errors='ignore') as f:
    text = f.read()

import re
header_match = re.search(r'(<header.*?</header>)', text, re.DOTALL)
if header_match:
    print("Header in 5024:")
    print(header_match.group(1))
else:
    # search for header without re.DOTALL if escaped
    idx = text.find('<header')
    if idx != -1:
        print(text[idx:idx+1500])
