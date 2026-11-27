# Objectron 5-Session Continuous Training & Final Evaluation Report

> Generated: 2026-11-27T18:23:19Z

## Training Budget Notice
GEMINI.md Rule 3 specifies <= 1 GPU-hour total training; user authorized 5 x 1h = 5h curriculum. Session 1 checkpoint remains preserved separately as <=1h compliant baseline.

## Fixed Validation Progression (Sessions 1 -> 5)
| Session | Train Videos | New | Replay | Val 8-Corner Err | Overall MAE (cm) | 3D IoU | VolWt +-15% | Inference (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S2 | 564 | 500 | 64 | 0.10487 | 4.76 | 0.32 | 22.9% | 9.32 |
| S3 | 689 | 500 | 189 | 0.08233 | 4.32 | 0.367 | 24.2% | 10.12 |
| S4 | 1628 | 1251 | 377 | 0.07257 | 4.07 | 0.409 | 27.1% | 8.58 |
| S5 | 2176 | 0 | 2176 | 0.06926 | 3.96 | 0.413 | 27.7% | 8.35 |

## Untouched Test Set (400 Videos)
- **Evaluated / Rejected:** 386 / 14
- **F2 Learned 8-Corner Error (norm):** 0.06893
- **F2 Classical CV Baseline Error (norm):** 0.54583
- **F3 Method A MAE (L, W, H cm):** [5.69, 4.71, 2.66] (mean: 4.35 cm)
- **Method A Mean 3D IoU:** 0.411
- **Method A VolWt +-15% Accuracy:** 29.5%
- **Method A Mean Geometry Time:** 0.0007 s
- **F4 Method B MAE (L, W, H cm):** [10.66, 5.3, 1.97]
- **F5 A6 Truncated Rejection Rate:** 16.4% (False Rejection: 0.0%)