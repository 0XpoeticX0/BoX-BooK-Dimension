import json

with open(r'C:\Users\MaHir0\.gemini\antigravity\brain\6d5fb9e8-d606-4d3b-b4af-cbc0fcd805d6\.system_generated\logs\transcript.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        data = json.loads(line)
        idx = data.get('step_index', 0)
        for tc in data.get('tool_calls', []):
            if 'dist-btn' in str(tc):
                print(f"Step {idx}: {tc.get('name')}")
                if tc.get('name') in ('edit_file', 'write_file'):
                    print("Path:", tc.get('args', {}).get('Path'))
