import json

with open('BoxDimensioning/outputs/benchmark_20_evaluation.json') as f:
    d = json.load(f)

print('CRITERIA SUMMARY:')
for k, v in d['criteria_verification'].items():
    meas = v.get('measured', v.get('p95_ms'))
    print(f"  {k}: target={v['target']}, measured={meas}, passed={v['passed']}")

print('\nSAMPLE SUMMARY TABLE:')
print(f"{'ID':2s} | {'Type':5s} | {'Title':30s} | {'Predicted Object':30s} | {'Meas (LxWxH)':16s} | {'GT (LxWxH)':16s} | {'MAE':5s} | {'VolErr':6s} | {'Guess':5s}")
print('-'*135)
for s in d['per_sample_results']:
    meas = f"{s['measured']['L_cm']}x{s['measured']['W_cm']}x{s['measured']['H_cm']}"
    gt = f"{s['ground_truth']['L_cm']}x{s['ground_truth']['W_cm']}x{s['ground_truth']['H_cm']}"
    guess = 'PASS' if s['ai_classification']['is_correct_guess'] else 'FAIL'
    t = s['title'][:30]
    p = s['ai_classification']['predicted_name'][:30]
    print(f"{s['sample_id']:02d} | {s['type']:5s} | {t:30s} | {p:30s} | {meas:16s} | {gt:16s} | {s['dimension_mae_cm']:4.2f} | {s['volumetric_weight_error_pct']:5.1f}% | {guess:5s}")
