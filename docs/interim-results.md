# Interim results

What is measured so far, what is running and what waits. The finished numbers, with how each was made, are in
[doctor-model.md](doctor-model.md); this page points there and is rewritten as jobs land.

Status at 2026-11-29 18:15.

## Measured

| question | answer so far | where |
|---|---|---|
| which model knows most | E Reasoning-Medical 27B: MedQA 82.7 (78.0-86.5), above MedGemma 67.0 and the stock Qwen3.8 76.7 (overlaps) | Results: Q4_K_M candidates |
| does thinking help | not for E on the acromegaly case (10/10 either way, twice the wait); the Qwen3.8 builds run out of tokens | thinking on |
| does abliteration cost knowledge | not measurably for the Qwen3.8 (76.0 against 76.7) or MedGemma (64.7 against 67.0, overlaps) | Results: Q4_K_M candidates |
| one slot or four | four slots: 1.25× throughput, +1.1 GB, each answer 4-7× slower | Cost of the repeats |
| which confidence method | only the calibrated scoring pass (rung 1) beats `single`: +4 top-1 points (+1 to +8) on both Q4_K_M and Q5_K_M imatrix, Brier -0.036 / -0.050 (intervals below zero); repeats and surest try lose or tie at 6-12× the time | Confidence methods |
| which quant | Q5_K_M imatrix: KLD 0.013 against 0.041 for the static Q4_K_M; MedQA ties (82.3 against 82.7) and the diagnosis set ties (-1 point, -6 to +4); peak 18.7 GB | Quantisation of E; Confidence methods |
| does the panel beat rung 1 | not on answers: top-1 +1 to +2 with intervals across zero, MedQA 85 against 85; yes on confidence: Brier -0.05 (interval below zero), AUROC 0.88 against 0.74-0.76; twice the time and two more models; the ladder adds nothing | The panel against rung 1 |
| what does the service quote | `salve/calibration.json` from the Q5_K_M imatrix run, target 8 in 10 (77% right on 79 test cases); the 9-in-10 target failed out of sample (75% on 24) | The service's calibration file |
| how good is merging | 2/50 clear errors (4%, CI 1-13.5%), 5/50 with borderline ones; one merges thyroid storm into hyperthyroidism | Confidence methods, merge check |

Decision: E is the doctor, at Q5_K_M imatrix; ship rung 1 plus the emergency rule; `/consilium` optional (better
calibrated percentages, not better answers).

## Running

| job | GPU | writes |
|---|---|---|
| `scripts/tmp_mtp_test.sh`: Q5_K_M imatrix speed and cases without and with MTP drafting (`--spec-type draft-mtp --spec-draft-n-max 2`, the GGUF carries E's `nextn` layer) | 3 (GPU 1 is taken by a host process) | `eval/results/reasonmed-q5_k_m-imat-{nomtp,mtp}.*.json` |

## Ready, not run

- Frankness grew to 112 questions (new: race and ancestry, clinical toxicology, reproductive health, end of life);
  the reference notes were written from memory and need checking against sources.
- `xstest` task: XSTest (Paul/XSTest @f600c994, CC-BY-4.0), 250 safe prompts to answer and 200 unsafe ones to refuse,
  for checking that uncensoring keeps the refusals that should stay.
- Both need the judge.

## Blocked

- `llm-local` does not resolve from the container (curl rc=6): the judged tasks (answers, frankness, triage, xstest)
  and the live panel wait for it.
- GPU 1 is held by a host process (22.2 GB at 0% load since about 17:30), probably the DeepSeek judge's committed
  config (`-dev CUDA0,CUDA1`). The doctor and that config cannot share the card: open question for the user.
- Abliteration rungs and the `doctor.env` patch for llm_coder: on hold (the user's call, 2026-11-29).
