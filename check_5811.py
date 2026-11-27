import json

with open(r'C:\Users\MaHir0\.gemini\antigravity\brain\6d5fb9e8-d606-4d3b-b4af-cbc0fcd805d6\.system_generated\logs\transcript.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        data = json.loads(line)
        idx = data.get('step_index', 0)
        if idx == 5811:
            print("Step 5811 tool calls:")
            for tc in data.get('tool_calls', []):
                print(tc.get('name'))
                print("Target:", tc.get('args', {}).get('Target'))
                print("Replacement:", tc.get('args', {}).get('Replacement'))
