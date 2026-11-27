import json

with open(r'C:\Users\MaHir0\.gemini\antigravity\brain\6d5fb9e8-d606-4d3b-b4af-cbc0fcd805d6\.system_generated\logs\transcript.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        data = json.loads(line)
        idx = data.get('step_index', 0)
        content = data.get('content', '')
        if 5200 <= idx <= 5230 and 'header' in content.lower():
            print(f"--- Step {idx} ---")
            print(content[:1000])
