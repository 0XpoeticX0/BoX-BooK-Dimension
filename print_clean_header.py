with open(r'E:\Compitation\mobile_html_step_5024.html', 'r', encoding='utf-8', errors='ignore') as f:
    text = f.read()

idx1 = text.find('header')
print("idx1:", idx1)
if idx1 != -1:
    snippet = text[idx1-1:idx1+1000]
    print(snippet.replace(r'\n', '\n').replace(r'\"', '"'))
