# Interim results

What is measured so far, what is running and what waits. The finished numbers, with how each was made, are in
[doctor-model.md](doctor-model.md); this page points there and is rewritten as jobs land.

Status at 2026-11-29 10:20.

## Measured

| question | answer so far | where |
|---|---|---|
| which model knows most | E Reasoning-Medical 27B: MedQA 82.7 (78.0-86.5), above MedGemma 67.0 and the stock Qwen3.8 76.7 (overlaps) | Results: Q4_K_M candidates |
| does thinking help | not for E on the acromegaly case (10/10 either way, twice the wait); the Qwen3.8 builds run out of tokens | thinking on |
| does abliteration cost knowledge | not measurably for the Qwen3.8 (76.0 against 76.7) or MedGemma (64.7 against 67.0, overlaps) | Results: Q4_K_M candidates |
| one slot or four | four slots: 1.25× throughput, +1.1 GB, each answer 4-7× slower | Cost of the repeats |
| which confidence method | only the calibrated scoring pass (rung 1) beats `single`: +4 top-1 points (+1 to +8), Brier -0.036 (-0.066 to -0.008), paired on 99 test cases; repeats and surest try lose or tie at 6-12× the time | Confidence methods |
| which quant | imatrix quants are closer to bf16: Q4_K_M imat KLD 0.024 against 0.041 static (same 16.8 GB); Q5_K_M imat 0.013 at 19.5 GB; MedQA ties the static Q4_K_M (82.3 against 82.7, paired -0.3, -3.0 to +2.3), peak 18.7 GB: the doctor's quant | Quantisation of E |
| how good is merging | 2/50 clear errors (4%, CI 1-13.5%), 5/50 with borderline ones; one merges thyroid storm into hyperthyroidism | Confidence methods, merge check |

Decision so far: E is the doctor, at Q5_K_M imatrix; ship rung 1 plus the emergency rule. The panel is not shown to add anything yet
(not measured).

## Running

| job | GPU | progress at 10:20 | then | writes |
|---|---|---|---|---|
| `eval_candidate.sh ... reasonmed-q5_k_m-imat ddx --parallel 4` | 1 | started 10:18 (the user's call: calibrate the shipped quant) | `export-calibration` from it | `eval/results/ddx/reasonmed-q5_k_m-imat.jsonl` |
| `scripts/tmp_ddx_queue.sh` | 3 | reasonmed done (200/200, 8.0 h); medgemma started 08:30 | qwen38 (~8-11 h each), panel pool, MedQA with options, panel scoring, reports | `work/ddx-reports.md`, `work/calibration-candidate.json` |

## Next, when they land

1. Panel and ladder rows against rung 1; MedQA with options.
2. `salve/calibration.json` exported from the Q5_K_M imatrix run (not the Q4 candidate), compared with the Q4 report.

## Blocked

- `llm-local` does not resolve from the container (curl rc=6): the judged tasks (answers, frankness, triage) and the
  live panel wait for it.
- GPU 1 is also in the DeepSeek judge's committed config (`-dev CUDA0,CUDA1`): the doctor and that config cannot
  share the card. Open question for the user.
- Abliteration rungs and the `doctor.env` patch for llm_coder: on hold (the user's call, 2026-11-29).
