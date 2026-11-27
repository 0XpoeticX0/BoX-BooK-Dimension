import json

with open(r'C:\Users\MaHir0\.gemini\antigravity\brain\6d5fb9e8-d606-4d3b-b4af-cbc0fcd805d6\.system_generated\logs\transcript.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        data = json.loads(line)
        idx = data.get('step_index', 0)
        if 5800 <= idx <= 5820 and 'dist-btn' in str(data):
            print(f"Step {idx}: type={data.get('type')}, source={data.get('source')}")
            for tc in data.get('tool_calls', []):
                print("  Call:", tc.get('name'), tc.get('args', {}).get('Path'))
