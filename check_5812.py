import json

with open(r'C:\Users\MaHir0\.gemini\antigravity\brain\6d5fb9e8-d606-4d3b-b4af-cbc0fcd805d6\.system_generated\logs\transcript.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        data = json.loads(line)
        if data.get('step_index') == 5812:
            print("Tool calls at 5812:")
            for tc in data.get('tool_calls', []):
                print(tc.get('name'), tc.get('args'))
