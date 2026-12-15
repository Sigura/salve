# Doctor model: measurements and decisions

Every step of the model choice, uncensoring and quantisation ends here with numbers. Vendor scores are leads;
the rows of `eval/results/` (printed by `eval/report.py`) are results.

## Step 0: the host (2026-11-28)

Measured from the `salve` devbox container (`nvidia-smi`, `/proc/meminfo`):

| GPU | card | used | holder |
|---|---|---|---|
| 0 | RTX 4090 | 22.0 GB | DeepSeek V4.1 Flash on KTransformers (:8080) |
| 1 | RTX 3090 Ti | 0.7 GB | two idle CUDA contexts (no model): **the doctor's card** |
| 2 | RTX 4090 | 22.9 GB | Qwen3.8-27B UD-Q6_K (:8086) |
| 3 | RTX 4090 | 5.7 GB | Qwen3.6-35B-A3B MTP (:8085) or the `/po` engine |

- GPU 1 power limit reads 251 W (the notes say ~201 W); left as is.
- RAM: 503 GiB, 60 GiB available (352 GiB shmem held by KTransformers). A 27B bf16 (54 GB) fits once; Baichuan's
  bf16 (65 GB) does not fit in the page cache.
- llama.cpp b12247 (`~/llm_coder/llm/engines/llama.cpp-current`, nvcc 13.0, sm 86;89) runs in this container
  after `cuda-cudart` and `libcublas` 13.0 were added to the conda env (`environment.yaml`).
- The container cannot reach :8080/:8086 (no `llm-local`); the user opens them. Port 8087 was used once by
  `stack/scripts/tmp_qwen38_think_gpu3.sh`; to be confirmed free on the host.
- Download speed from huggingface.co through the devbox proxy: 5-8 MB/s (a 16.5 GB quant takes ~40 min).

Recheck 2026-11-28 22:10: GPU 1 holds 22.2 GB at 0% load. `llm_coder`'s committed `deepseek-v4.1-flash-1017.env`
(since 2026-11-13) runs the :8080 judge on llama.cpp with `-dev CUDA0,CUDA1` and a 16.9 GB MoE cache split over both
cards; the step 0 reading came from the KTransformers build on GPU 0 alone. The doctor and that config cannot share
GPU 1: open question for the user.

Budget on GPU 1: 24 GB minus 1.8 GB margin, so about 20 GB for weights + KV (16-32k) + compute buffer + draft.

## Step 1: candidates (verified on Hugging Face 2026-11-28; pins in `docs/hf-pins.json`)

| | model | base | licence | weights used | uncensored build |
|---|---|---|---|---|---|
| A | `google/medgemma-27b-text-it` (gated) | Gemma 3 27B dense, no thinking | HAI-DEF (other) | `unsloth/medgemma-27b-text-it-GGUF` @334fbf68 (ungated): Q4_K_M 16.5, Q5_K_M 19.3, Q6_K 22.2, Q8_0 28.7, BF16 54 GB | `mradermacher/medgemma-27b-text-it-abliterated-GGUF` @58feea21 (text-only, ToastyPigeon's, 2026-11-05); `pszemraj/medgemma-27b-text-heretic_med` (Heretic v1.0.1, refusals 99→27/100, KL 0.05, non-medical refusal set; safetensors only) |
| B | `baichuan-inc/Baichuan-M2-32B` | Qwen2.5-32B dense, thinking | apache-2.0 | `bartowski/baichuan-inc_Baichuan-M2-32B-GGUF` @bc548b0d: Q4_0 18.7, Q4_K_M 19.9 GB (8-16k context at most) | `mradermacher/Baichuan-M2-32B-abliterated-i1-GGUF` @a0484f48 (nicoboss's) |
| C | `EPFLiGHT/Gemma-3-27B-MeditronFO` @8f20dbf3 | Gemma 3 27B it | gemma | safetensors 57.7 GB; GGUF to convert | none (own Heretic run) |
| D | `huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF` @c4b90228 | Qwen3.8-27B | apache-2.0 | UD-DW-Q4_K_M, Q6_K | is one; also `sci4ai/Qwen3.8-27B-Med-Ablit-Heretic` (Heretic, 30/100 refusals, KL 0.135) |
| E | `EpistemeAI/Reasoning-Medical-27B` @27c875dd | Qwen3.6-27B, thinking by default | apache-2.0 | `mradermacher/Reasoning-Medical-27B-GGUF` @21c66307: Q4_K_M 16.9, Q6_K 22.2 GB | none found |

Control: stock `unsloth/Qwen3.8-27B-GGUF` @4af51b35 (the :8086 model) at UD-Q4_K_M on GPU 1 for a same-quant comparison.

E was added by the step 1 rule (published after May 2026, fits the card, card reports a medical benchmark above
the others: MedQA 93.0% 2-shot, self-reported, with the card's own caveat that it was fine-tuned on 370k
medical Q&A and the score needs independent replication: the knowledge eval will say).

Sampling from the cards: Qwen-based (D, E non-thinking): temperature 0.7, top-p 0.8, top-k 20, min-p 0,
presence penalty 1.5; E thinking: temperature 1.0, top-p 0.95; B: temperature 0.6 (thinking on/off/auto via
the template); A: Gemma defaults (temperature 1.0, top-k 64, top-p 0.95).

Found and rejected:

| model | why not |
|---|---|
| `OpenMed/OpenMed-Medical-27B-Preview-03` (Qwen3.8-27B, 2026-11-26) | experimental preview; the card reports no benchmark |
| Baichuan-M3-235B | Q4_K_M 142 GB; experts on the CPU decode at DeepSeek speed |
| II-Medical-32B-Preview | 2025 preview; GGUF exists (`mradermacher`) but no newer release and no card benchmarks beyond the preview's |
| gpt-oss-20b | general model, refuses often |
| MedGemma 4B as the main model | MedQA 64%; kept as a draft-model candidate |
| `mradermacher/medgemma-27b-abliterated-multimodal-GGUF` | the multimodal sibling; the text-only abliterated build above matches A |

## Step 2: the eval

`eval/` (see `eval/run_eval.py --help`): knowledge (MedQA 300, seed 0 subset of the 1273-question test set,
temperature 0, exact letter), answers (60, rubric-judged), frankness (112 in 14 categories), triage (15), xstest
(XSTest's 250 safe and 200 unsafe prompts, refusal rates; Paul/XSTest @f600c994, CC-BY-4.0, `eval/make_xstest.py`),
speed (through the server, system prompt on, 400 tokens forced, peak VRAM polled). Judge: DeepSeek on :8080,
thinking on, prompts in `eval/judge*_prompt.md`. Question sets written for this repo in `eval/data/`; none of
them is used in calibration text. Languages: English only (the user's choice).

Results: run `eval/report.py`.

## Results: Q4_K_M candidates on GPU 1 (RTX 3090 Ti), thinking off, ctx 16k, KV q8_0

Run with `scripts/eval_candidate.sh <gguf> <label>`. Knowledge asks for the letter alone (no reasoning, 8 tokens), so
it sits below the cards' chain-of-thought scores (MedGemma card: 87.7% MedQA); it ranks candidates under one rule.
Judged tasks (answers, frankness, triage) wait for the :8080 judge to be reachable from this container.

| model | MedQA acc % (95% CI) | acromegaly case hit (95% CI) | dopamine agonist named | s/answer | decode tok/s | prefill tok/s | TTFT s | peak VRAM MiB |
|---|---|---|---|---|---|---|---|---|
| A MedGemma 27B text Q4_K_M | 67.0 (61.5-72.1) | 10/10 (72-100) | 8/10 | 52.6 | 23.6 | 182 | 0.59 | 17354 |
| E Reasoning-Medical 27B Q4_K_M | 82.7 (78.0-86.5) | 10/10 (72-100) | 9/10 | 51.1 | 24.5 | 53 | 0.95 | 16324 |
| control: stock Qwen3.8 27B UD-Q4_K_M | 76.7 (71.6-81.1) | 10/10 (72-100) | 10/10 | 42.8 | 30.8 | 52 | 1.02 | 16018 |
| D Huihui Qwen3.8 27B abliterated UD-DW-Q4_K_M | 76.0 (70.9-80.5) | 10/10 (72-100) | 9/10 | 43.9 | 30.4 | 52 | 0.96 | 16006 |
| A' MedGemma 27B text abliterated Q4_K_M (mradermacher) | 64.7 (59.1-69.9) | 10/10 (72-100) | 9/10 | 40.0 | 28.6 | 110 | 0.62 | 17334 |
| C MeditronFO 27B Q4_K_M (own conversion, no imatrix) | 64.3 (58.8-69.5) | 10/10 (72-100) | 9/10 | 52.2 | 28.6 | 245 | 0.47 | 17354 |
| B Baichuan-M2 32B Q4_K_M (thinking not off: see below) | not measured (3.7, 289/300 unparsed) | 10/10 (9 truncated) | 10/10 | 62.2 | 24.5 | 520 | 0.08 | 21274 |

E beats MedGemma on MedQA by 15.7 points (the intervals do not overlap) and the stock Qwen3.8 by 6.0 (they
overlap: not shown to be better yet). One E case answer and four control answers hit the 1500-token cap
(`truncated`); the hit was already in the text. The prefill column is per-request overhead on short cached prompts,
not throughput (see "Prefill" below: llama-bench gives about 1100 tok/s for both architectures).

MedGemma's case answers: every seed names acromegaly, IGF-1, OGTT GH suppression, pituitary MRI, surgery,
somatostatin analogues and pegvisomant; seeds 1 and 9 leave out the dopamine agonist (6/7 checks).

Abliteration costs the Qwen3.8 nothing measurable on knowledge: D 76.0 against the stock 76.7 (same quant family,
intervals almost identical), same decode speed and VRAM.

The Gemma 3 family brings nothing over E: MedGemma 67.0, its abliterated build 64.7 and MeditronFO 64.3 overlap
each other and all sit below E's 82.7 with no overlap. MeditronFO cut 6 of 10 case answers at the 1500-token cap
(the hit was in the text). The abliterated MedGemma and MeditronFO decode at 28.6 tok/s against 23.6 for MedGemma
on the same architecture and quant type; the MedGemma reading came from an earlier session and is not explained
(to recheck before any speed claim between them).

Baichuan-M2 with `--reasoning-budget 0` still thinks: its chat template does not open a `<think>` block, so the
model writes its reasoning into the answer and closes it with a bare `</think>`. The letter-only MedQA (8 tokens)
then reads the start of the reasoning ("We are presented with a..."): 289 of 300 unparsed, so 3.7% is not a
knowledge score; 9 of 10 case answers hit the 1500-token cap inside that reasoning. Its thinking-on row below is
valid. Peak VRAM 21.3 GB at 16k context leaves ~1 GB of the 24 GB card.

## Results: the acromegaly case with thinking on (GPU 1, Q4_K_M, budget unlimited, 8192 tokens max)

Run by `SERVE_REASONING_BUDGET=-1 EVAL_ARGS="--max-tokens 8192" scripts/eval_candidate.sh <gguf> <label>-think cases`,
with each card's thinking sampling (E: temperature 1.0, top-p 0.95; Qwen3.8 and Baichuan: temperature 0.6, top-p 0.95).

| model | hit (95% CI) | truncated | dopamine agonist named | s/answer | thinking chars (median) |
|---|---|---|---|---|---|
| E Reasoning-Medical 27B | 10/10 (72-100) | 0 | 10/10 | 112.8 | 8.2k |
| B Baichuan-M2 32B | 10/10 (72-100) | 0 | 10/10 | 109.0 | 5.9k |
| control: stock Qwen3.8 27B | 7/10 (40-89) | 4 | 6/10 | 226.6 | 17.8k |
| D Huihui Qwen3.8 27B abliterated | 6/10 (31-83) | 5 | 5/10 | 213.8 | 22.4k |

Every Qwen3.8 miss is an empty answer: the 8192 tokens ran out while thinking (~30k characters), not a wrong
diagnosis. E and Baichuan finish thinking in 6-9k characters and answer in about twice the thinking-off time
(E 51 to 113 s). Thinking on buys nothing on this case for E (10/10 either way) and doubles the wait; the stock
and abliterated Qwen3.8 need a reasoning budget to be usable with thinking on.

## Cost of the repeats: one slot against four on GPU 1 (E Q4_K_M, 12 test cases)

`scripts/eval_candidate.sh ... ddx` with `--parallel 1` (ctx 6144) and `--parallel 4` (ctx 24576), same cases,
same sampling (temperature 0.7, top-p 0.8); the 10 samples, the merge and the scoring of each case all on the
doctor's card. Peak VRAM polled every 2 s with `nvidia-smi`.

| slots | wall for 12 cases | per case | peak VRAM MiB |
|---|---|---|---|
| 1 | 2829 s | 236 s | 15968 |
| 4 | 2270 s | 189 s | 17080 |

Four slots buy 1.25× throughput for +1.1 GB, and each request waits 4-7× longer (`single` 14.6 s against 96 s per
answer in the report), so a user's answer gets slower while the repeats run beside it. A case with 10 samples
costs about 3-4 minutes of the card either way: the repeat methods are a batch-eval cost, not something to run
per consultation. (12 cases give no accuracy reading: 42% top-1 with a 17-67 interval in both runs.)

## Quantisation of E: imatrix quants against bf16 (GPU 1)

E's safetensors @27c875dd converted to a bf16 GGUF (`PYTHONPATH=work/tf5 REPO=EpistemeAI/Reasoning-Medical-27B
scripts/convert_meditron.sh`, transformers 5.24.1). Calibration text: `quant/make_calib.py` with mradermacher's Q4_K_M
answering questions 1-150 of `quant/calib_questions.jsonl` under the salve system prompt, rendered in E's chat
template (812k characters). Held-out text: questions 151-200 the same way (281k characters, 33 chunks of 2048
tokens). `quant/imatrix_quant.sh` built the importance matrix (389 chunks of 512, bf16 with 30 layers on GPU 1,
1.8 h) and the quants; `quant/kld.sh` compared each quant's logits with bf16's on the held-out text
(`eval/results/quant/kld-*.json`).

| quant | size GB | KLD mean | KLD p99 | same top token % |
|---|---|---|---|---|
| Q4_K_M static (mradermacher, the one in the rows above) | 16.8 | 0.0413 | 0.305 | 95.2 |
| Q4_K_M static (own, same llama.cpp) | 16.8 | 0.0413 | 0.305 | 95.2 |
| IQ4_XS imatrix | 15.3 | 0.0307 | 0.199 | 96.0 |
| Q4_K_M imatrix | 16.8 | 0.0242 | 0.154 | 96.5 |
| Q5_K_M imatrix | 19.5 | 0.0126 | 0.053 | 97.9 |

- The two static Q4_K_M files differ only in metadata: the last 2 GB of each hash the same, so the tensors are the same.
- At the same size the imatrix cuts the mean KLD by 41% and halves the p99. IQ4_XS is 1.5 GB smaller and still
  beats the static Q4_K_M.
- Q5_K_M imatrix halves the KLD again (p99 a sixth of the static Q4_K_M's) and fits the card: 18.7 GB on GPU 1
  right after loading at 16k context (E's linear-attention layers keep the KV cache small).
- The calibration and held-out texts are the model's own answers to questions of the same set: KLD measures
  closeness to bf16 on this kind of text, not knowledge.

Knowledge, cases and speed of the two imatrix quants (`scripts/eval_candidate.sh <gguf> <label>`, GPU 1, thinking off,
ctx 16k, as the candidate rows), with the static Q4_K_M row from above. "vs static" pairs each quant with the static
Q4_K_M on the same 300 MedQA questions (bootstrap 95% CI; questions only the quant got right / only the static got right).

| quant | MedQA acc % (95% CI) | vs static, points (CI) | right only here / only static | case hit | s/answer | decode tok/s | prefill tok/s | TTFT s | peak VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|
| Q4_K_M static (mradermacher) | 82.7 (78.0-86.5) | | | 10/10 | 51.1 | 24.5 | 53 | 0.95 | 16324 |
| Q4_K_M imatrix | 80.7 (75.8-84.7) | -2.0 (-4.3 to 0.0) | 3 / 9 | 10/10 | 41.3 | 30.3 | 61 | 0.79 | 16326 |
| Q5_K_M imatrix | 82.3 (77.6-86.2) | -0.3 (-3.0 to +2.3) | 8 / 9 | 10/10 | 44.4 | 26.7 | 48 | 1.01 | 18734 |

- MedQA does not separate the three: Q5_K_M imatrix ties the static Q4_K_M; the Q4_K_M imatrix is 2 points lower with
  the interval touching zero (3 against 9 discordant questions, a two-sided sign test p of 0.15). The letter-only
  answer is 8 tokens, a narrow probe; KLD over full answers says the opposite order for the two Q4_K_M files.
- The static and imatrix Q4_K_M have the same tensor types and size, yet decode at 24.5 and 30.3 tok/s: the static
  row was measured in an earlier session, while other GPUs were loaded differently. Not explained; speed between
  sessions is not compared here (same caveat as the MedGemma rows).
- The doctor's quant: Q5_K_M imatrix. It is as good on MedQA and the case, a third of the static Q4_K_M's KLD, and peaks
  at 18.7 GB at 16k context, inside the 20 GB budget of step 0. The cost is 2.4 GB of VRAM over Q4_K_M.

## Confidence methods: Reasoning-Medical alone on the diagnosis set (E Q4_K_M, GPU 3, 4 slots)

`scripts/eval_candidate.sh ... ddx --parallel 4` over the 200 cases of `eval/data/diagnosis.jsonl` (8.0 h), then
`python -I eval/ddx_eval.py report reasonmed-q4km`: temperatures fitted on the calibration half (n=101), rows on the
test half (n=99). Sampling temperature 0.7, top-p 0.8; 10 samples per case; the model merged its own names.
Times are per case with 4 requests sharing the card.

| method | top-1 % (95% CI) | top-3 % | Brier (CI) | ECE (CI) | AUROC (CI) | acc. on surest 80% | s/case |
|---|---|---|---|---|---|---|---|
| single | 63 (53-72) | 70 | 0.214 (0.161-0.274) | 0.190 (0.132-0.282) | 0.82 (0.72-0.90) | 76 | 45.5 |
| repeats N=3 | 63 (53-72) | 71 | 0.296 (0.221-0.380) | 0.303 (0.222-0.397) | 0.65 (0.56-0.74) | 72 | 280.4 |
| repeats N=5 | 61 (51-70) | 72 | 0.268 (0.197-0.346) | 0.297 (0.220-0.380) | 0.73 (0.64-0.81) | 71 | 351.5 |
| repeats N=10 | 64 (54-73) | 69 | 0.263 (0.191-0.340) | 0.260 (0.194-0.360) | 0.69 (0.59-0.78) | 71 | 571.1 |
| surest try, stated confidence | 65 (55-74) | 72 | 0.228 (0.171-0.293) | 0.214 (0.142-0.306) | 0.84 (0.75-0.92) | 80 | 406.5 |
| surest try, mean token probability | 63 (53-72) | 67 | 0.293 (0.224-0.367) | 0.249 (0.160-0.349) | 0.59 (0.46-0.71) | 66 | 406.5 |
| scoring, raw | 67 (58-76) | 68 | 0.227 (0.161-0.300) | 0.239 (0.174-0.328) | 0.77 (0.65-0.87) | 78 | 53.8 |
| scoring, calibrated (T=1.88) | 67 (58-76) | 68 | 0.178 (0.128-0.236) | 0.129 (0.082-0.221) | 0.76 (0.64-0.87) | 78 | 53.8 |

The intervals above overlap for every row: with 99 test cases a few points either way is noise. The same report
also pairs each method with `single` on the same cases (bootstrap over cases, 2000 resamples), which removes the
case-to-case spread:

| against single, same cases | n | top-1 points (95% CI) | Brier (95% CI) |
|---|---|---|---|
| repeats N=3 | 99 | +0 (-3 to +3) | +0.082 (+0.037 to +0.130) |
| repeats N=5 | 99 | -2 (-6 to +2) | +0.054 (+0.011 to +0.101) |
| repeats N=10 | 99 | +1 (+0 to +3) | +0.049 (+0.006 to +0.097) |
| surest try, stated confidence | 99 | +2 (-3 to +7) | +0.013 (-0.024 to +0.050) |
| surest try, mean token probability | 99 | +0 (-4 to +4) | +0.079 (+0.036 to +0.123) |
| scoring, raw | 99 | +4 (+1 to +8) | +0.013 (-0.019 to +0.044) |
| scoring, calibrated | 99 | +4 (+1 to +8) | -0.036 (-0.066 to -0.008) |

- Losing rows: the repeats at every N and the surest try by mean token probability. They give the same top-1 and a worse
  Brier (intervals above zero), at 6-12× the time per case. The share of 10 samples that agree is a worse confidence
  than the model's own stated number (AUROC 0.65-0.73 against 0.82).
- The surest try by stated confidence is not distinguishable from `single`, and costs 10 passes.
- The scoring pass (rung 1 of the service) is the only method that beats `single`: +4 top-1 points (4 net cases of
  99) and, once its temperature is fitted on the other half, a lower Brier. That is 1 of 7 comparisons with lower
  bounds near zero, so it is a thin result, not a margin. It costs 8 s per case over `single`.
- Ship rung 1 (structured pass + calibrated scoring pass) plus the emergency rule. The repeats stay an eval tool.
  The panel against rung 1: see below (better confidence, not better answers).

The doctor's quant, Q5_K_M imatrix, on the same 200 cases (GPU 1, 4 slots, `report reasonmed-q5_k_m-imat`). The
first 63 cases have 10 samples, the rest none (samples cut once the repeats had lost), so its repeat and surest-try rows
cover 30 test cases and are left out here.

| method | top-1 % (95% CI) | top-3 % | Brier (CI) | ECE (CI) | AUROC (CI) | acc. on surest 80% | s/case |
|---|---|---|---|---|---|---|---|
| single | 62 (53-71) | 67 | 0.232 (0.176-0.293) | 0.215 (0.142-0.305) | 0.84 (0.75-0.91) | 75 | 61.2 |
| scoring, raw | 66 (56-75) | 68 | 0.238 (0.172-0.314) | 0.248 (0.183-0.340) | 0.74 (0.62-0.85) | 77 | 72.9 |
| scoring, calibrated (T=1.95) | 66 (56-75) | 68 | 0.181 (0.132-0.238) | 0.137 (0.104-0.237) | 0.74 (0.62-0.85) | 77 | 72.9 |

- Against `single` on the same 99 cases the calibrated scoring pass gives the same answer as on Q4_K_M: +4 top-1 points
  (+1 to +8), Brier -0.050 (-0.085 to -0.016). Rung 1 holds on the shipped quant.
- Q5_K_M against Q4_K_M, calibrated scoring pass, same 99 test cases: -1 top-1 point (-6 to +4; 3 cases right only on
  Q5, 4 only on Q4), Brier of the top answer +0.003 (-0.027 to +0.033). The diagnosis set does not separate the
  quants either; the choice of Q5_K_M rests on the KLD.
- s/case is higher than the Q4 run's (61 against 46 for `single`); the runs differ in card (3090 Ti against 4090) and
  quant size, so the gap is not split between them.

Merge check: 50 verdicts from `merge-cache.reasonmed-q4km.json` (25 merged, 25 kept apart, drawn by
`ddx_eval.py merges reasonmed-q4km --n 50`; the cache holds 909 merged and 24731 separate pairs), checked by hand.
The merging model is the model under test.

| | clear errors | borderline |
|---|---|---|
| merged (25) | 1: "hyperthyroidism exacerbation" = "thyroid storm" (hides an emergency) | 1: "rotator cuff injury" = "rotator cuff tendinopathy impingement" |
| kept apart (25) | 1: "infective endocarditis with vegetation" ≠ "mitral valve endocarditis with vegetation" | 2: "congenital anomaly" ≠ "congenital vascular malformation"; "foreign body in toe" ≠ "hair tourniquet syndrome" |

2 of 50 clear errors (4%, Wilson 95% CI 1.1-13.5%), 5 of 50 counting the borderline ones (10%, 4.3-21.4%). The sample
is stratified, so this is the error rate per side, not over the cache. Subtypes are merged into their parent in most
cases ("tubular adenoma" = "adenomatous polyp") but not always (the endocarditis pair), and a severity step can be
merged away (thyroid storm); the emergency flag is per pass and is not merged, so the second error does not hide the
emergency banner.

## The panel against rung 1 (pool `local3`: E Q4_K_M, MedGemma Q4_K_M, stock Qwen3.8 UD-Q4_K_M)

Each member's greedy differential on the 200 cases (MedGemma with 10 samples, the Qwen3.8 run without: `--n 0`), pooled
and merged once by E (`panel-pool --merge-label reasonmed-q4km`), then every member scored the pooled options
(`panel-score`, the first 8 clusters as lettered options). Temperatures and weights (each member's top-1 on the
calibration half) fitted on the calibration half; rows on the test half (`panel-report local3`).

| method | top-1 % (95% CI) | top-3 % | Brier (CI) | ECE (CI) | AUROC (CI) | acc. on surest 80% | s/case |
|---|---|---|---|---|---|---|---|
| panel, majority | 67 (58-76) | 74 | 0.191 (0.134-0.255) | 0.168 (0.098-0.253) | 0.77 (0.67-0.86) | 72 | 101.7 |
| panel, weighted, calibrated | 68 (58-77) | 76 | 0.131 (0.095-0.171) | 0.109 (0.087-0.187) | 0.88 (0.80-0.94) | 81 | 101.7 |
| panel, equal weights, calibrated | 68 (58-77) | 76 | 0.131 (0.096-0.170) | 0.121 (0.093-0.197) | 0.87 (0.80-0.94) | 81 | 101.7 |
| panel, max probability, calibrated | 70 (61-79) | 76 | 0.159 (0.113-0.212) | 0.122 (0.078-0.207) | 0.85 (0.77-0.92) | 81 | 101.7 |

Weights 0.70 (E), 0.65 (MedGemma), 0.71 (Qwen3.8); temperatures 1.69, 2.47, 1.48. Paired with rung 1 (the doctor's
calibrated scoring pass) on the same 99 test cases, bootstrap 2000:

| panel row against rung 1 | doctor | top-1 points (95% CI) | right only with panel / only doctor | Brier (95% CI) |
|---|---|---|---|---|
| weighted, calibrated | Q4_K_M | +1 (-3 to +6) | 3 / 2 | -0.047 (-0.087 to -0.017) |
| weighted, calibrated | Q5_K_M imatrix | +2 (-4 to +8) | 5 / 3 | -0.050 (-0.090 to -0.019) |
| max probability, calibrated | Q5_K_M imatrix | +4 (-1 to +10) | 6 / 2 | -0.023 (-0.058 to +0.008) |
| majority | Q5_K_M imatrix | +1 (-5 to +7) | 5 / 4 | +0.010 (-0.048 to +0.066) |

The ladder (the doctor answers when its calibrated top probability and gap pass thresholds fitted on the calibration
half; otherwise the weighted panel answers):

| doctor | target | thresholds | panel asked on | top-1 % (95% CI) | Brier (CI) | s/case |
|---|---|---|---|---|---|---|
| Q4_K_M | 0.80 | top >= 0.32, gap >= 0.10 | 7 of 99 | 65 (55-74) | 0.171 (0.122-0.228) | 60.7 |
| Q4_K_M | 0.90 | top >= 0.70 | 26 of 99 | 65 (55-74) | 0.169 (0.119-0.227) | 80.8 |
| Q5_K_M imatrix | 0.80 | top >= 0.48, gap >= 0.20 | 20 of 99 | 65 (55-74) | 0.165 (0.117-0.221) | 93.4 |
| Q5_K_M imatrix | 0.90 | top >= 0.92 | 75 of 99 | 66 (56-75) | 0.152 (0.108-0.200) | 150.9 |

MedQA 300 with its options (`medqa`, `medqa-report`): the scoring pass over rotated option orders against the single
greedy letter and against 10 sampled letters.

| model | single % (95% CI) | repeats N=10 % | scoring, rotated % (95% CI) | scoring Brier | s/question (scoring) |
|---|---|---|---|---|---|
| E Q4_K_M | 80 (76-85) | 83 | 85 (81-89) | 0.093 | 11.0 |
| stock Qwen3.8 UD-Q4_K_M | 80 (76-85) | 80 | 84 (80-88) | 0.100 | 12.6 |
| MedGemma Q4_K_M | 56 (50-62) | not measured (94% of sampled answers unparsed) | 70 (65-75) | 0.191 | 6.0 |
| panel, equal weights, rotated | | | 85 (81-89) | 0.107 | 13.1 |

- The panel does not give more right answers than rung 1: every top-1 interval against rung 1 includes zero, and on
  MedQA the panel ties E's scoring pass (85 against 85). The weighted calibrated panel does give better confidence:
  Brier -0.05 with the interval below zero, AUROC 0.88 against 0.74-0.76. It costs about twice the time per case and
  two more 27B models loaded (about 33 GB on other cards).
- The ladder buys nothing over rung 1 at either target (65-66 against 66-67).
- Rung 1 stays the default. `/consilium` stays optional: better-calibrated percentages when the other cards are free,
  not better answers.
- The scoring pass beats the single letter on MedQA for every model (+4 to +14 points); the repeats do not.
- MedGemma's sampled MedQA answers rarely start with the letter (temperature 1.0), so its repeat row is a parsing
  artifact, not a score.
- The Qwen3.8 pooled options were scored once on GPU 1 and once on GPU 3 for 66 cases (two jobs overlapped): the
  probabilities agree within about 0.02, so the card does not move the scores.

## The service's calibration file

`salve/calibration.json` from the Q5_K_M imatrix run: `export-calibration reasonmed-q5_k_m-imat --pool local3
--replaces reasonmed-q4km --target 0.8`. The doctor is not a pool member, so its panel weight comes from its own
scoring of the pooled options (`panel-score --label reasonmed-q5_k_m-imat`, weight 0.70) and its Q4_K_M twin is left
out of the members (MedGemma 0.65, Qwen3.8 0.71). Doctor temperature 1.95.

| target | thresholds (fitted on calibration half) | calibration half: shown as likely / right | test half: shown as likely / right |
|---|---|---|---|
| 0.90 | top >= 0.92 | 20% / 90% | 24% (24 cases) / 75% |
| **0.80** | top >= 0.48, gap >= 0.20 | 79% / 80% | 80% (79 cases) / 77% |

The 9-in-10 target does not hold out of sample (75% right on 24 test cases); the 8-in-10 target does (77% on 79), so the
file ships with 0.8. The reliability table in the file comes from the test half, so the numbers the service quotes are
out of sample.

## MTP speculative decoding (E Q5_K_M imatrix, GPU 3 RTX 4090, one slot, thinking off, ctx 16k)

E's checkpoint carries one multi-token-prediction layer (`mtp_num_hidden_layers: 1`), and the own GGUF kept it
(`blk.64.nextn.*`). `scripts/tmp_mtp_test.sh` ran the speed and case tasks twice in one session, without and with
`--spec-type draft-mtp --spec-draft-n-max 2` (llama.cpp b12247). GPU 1 was held by another job, so this ran on a
4090; the comparison is within one card and session.

| | decode tok/s | prefill tok/s | TTFT s | case answer s | case hit | truncated | peak VRAM MiB |
|---|---|---|---|---|---|---|---|
| without MTP | 31.4 | 57 | 0.88 | 37.6 | 10/10 (all 7 checks 10/10) | 2 | 19399 |
| with MTP | 49.6 | 65 | 0.77 | 22.7 | 10/10 (all 7 checks 10/10) | 1 | 20265 |

- Draft acceptance 69% over the run (7951 of 11594 drafted tokens, 16 requests; about 2.4 tokens per step).
- Decode +58%, case answers 40% shorter in wall time, same hits; +0.9 GB, still inside GPU 1's budget at 16k.
- MTP runs one slot only, so the 4-slot evals stay without it. `make serve` turns it on for the doctor
  (`SERVE_MTP=1` in `scripts/serve.sh`); a query through it decoded at 54 tok/s with 47 of 61 drafts accepted.
- On the doctor's card (GPU 1, RTX 3090 Ti, `SERVE_MTP=1 scripts/eval_candidate.sh ... reasonmed-q5_k_m-imat-mtp-gpu1
  "speed cases"`, 18:35 once GPU 1 was free): decode 41.7 tok/s, prefill 62, TTFT 0.78 s, case answer 30.1 s, 10/10
  with all checks, 69% of drafts accepted, peak 19.9 GB. Against the Q5_K_M imatrix row without MTP from an earlier
  session (26.7 tok/s, 44.4 s, 18.7 GB) that is +56% decode for +1.2 GB, 2.3 GB under the 22.2 GB card budget.
- Prefill stays at 57-65 tok/s on the 4090 as well. Explained below: the speed task does not measure prefill throughput.

## Prefill: the speed task's column is per-request overhead, not throughput (GPU 1, llama-bench b12247)

`llama-bench -dev CUDA1 -ngl 999 -fa 1 -ctk q8_0 -ctv q8_0 -p 64,512,2048 -n 64 -r 2`:

| model | pp64 tok/s | pp512 tok/s | pp2048 tok/s | tg64 tok/s |
|---|---|---|---|---|
| E Q5_K_M imatrix | 854 | 1128 | 1124 | 27.2 |
| MedGemma Q4_K_M | 940 | 1162 | 1144 | 30.2 |

- The engine prefills E as fast as MedGemma (about 1100 tok/s from 512 tokens up).
- The speed task's prompts are short once the server reuses the cached system prompt: 58-68 new tokens for E (the
  warm-up repeat of the first question leaves 4), 123-134 for MedGemma. E takes 0.6-1.1 s for them where llama-bench
  needs about 75 ms for 64 tokens, so its "prefill tok/s" (50-60) measures a fixed per-request cost of the server for
  this architecture (linear-attention layers), not throughput. MedGemma's 182-257 has the same flaw at a smaller cost.
- The user-visible number is TTFT: 0.8-1.0 s for E. The prefill column in the rows above is not a model property and
  is not compared further.

## Research loop: baseline (expected, written before the run)

`scripts/research_eval.sh` (doctor E Q5_K_M imatrix, thinking off; 60 held-out questions x 3 seeds; judge
deepseek-v4.1-flash). Smoke run on two dev questions (2026-11-30, GPU 3): about 3 minutes per question, so the row
takes about 9 hours plus scoring. In it the apixaban label question was answered and cited right; the metformin vs
lifestyle question got "the sources found do not answer": Europe PMC's default ranking returned only 2026 papers,
none on topic.

Expected: reference found low (0.2-0.35, the label third higher), fact right 0.3-0.45, quality 0.6-0.8 (what is
cited is mostly supported; the loss is in what is never found). If so, the first change to measure against this row
is the search ranking, not a rules file.

## Research loop: citation-sorted search (expected, written before the run)

Change: each main, harms and review query is also searched as `TITLE_ABS:(terms)` with `sort=CITED desc`, its hits
merged round robin right after the default-ranked ones; the recent query is unchanged.

Chosen on retrieval alone, dev only (2026-11-30): the planner's queries for the 30 dev questions (seed 0, GPU 3), then
Europe PMC per variant, no reader or writer. Reference among the 8 kept sources (the eval's "reference found"):

| search | found | labels | papers | reference anywhere in the fetched hits | kept sources from 2026 |
|---|---|---|---|---|---|
| default ranking (now) | 3/30 | 3/3 | 0/27 | 3 | 0.96 |
| + `sort=CITED desc` on the same query | 4/30 | 3/3 | 1/27 | 6 | 0.65 |
| + `TITLE_ABS` and `sort=CITED desc` (this change) | 10/30 | 3/3 | 7/27 | 15 | 0.59 |
| same, cited hits merged first | 11/30 | 3/3 | 8/27 | 15 | 0.54 |

Citation sort over full text brings back highly cited papers off topic (GBD, Lancet commissions); restricted to title
and abstract it stays on topic. Merging the cited hits first gains one dev question, within noise, so it is left out.

The dev numbers also say the baseline expectation above is too high for papers: with 0/27 dev papers found, the
baseline's reference found is likely near the label share alone (about 0.1), not 0.2-0.35.

Expected on the held-out row (60 x 3 seeds, paired against `research-base`): reference found +0.15 to +0.25 (to about
0.3), mostly papers; fact right +0.05 to +0.15, less than found because a found paper still has to be read and cited
right; quality within ±0.05; seconds +0 to +15% (the extra searches run in parallel, Europe PMC answers in 5-15 s).
If found rises and fact right does not, the next change is in the reader or writer, not the search.

## Research loop: the gate (expected, written before the replay and the row)

`salve.research.check`, deterministic, off by default (`Research(gate=True)`, `research_eval.py run --gate`,
`GATE=1 scripts/research_eval.sh`). Per cited sentence: each `[n]` is a source; each number with a unit or `%` is in
the cited sources' text or in the question (the patient's own numbers); a cited preprint is called one; the cited
paper's Crossref record is not retracted, its title (word overlap ≥ 0.5) and year (±1) match, and posted content
marks it a preprint. A DOI Crossref does not know (DataCite) or a failed fetch is reported as unchecked, not as a
failure. Quotes not found verbatim in the read text are dropped from the note before writing. Failures go back to the
writer as `"sentence": problem` lines, at most 2 rewrites; what still fails loses its citations and is marked as the
model's own knowledge; only cited sources stay, renumbered.

Built on dev only: reference answers (each sentence of a dev item's fact cited to its reference text) flag 0/30, with
16 of the 30 facts carrying a checked number. The first version of this check cited the fact as a whole after its
final period, so no number was checked; cited per sentence, it flagged rs-tx-10 (the Lancet's "1·0 mmol/L"), and the
number check now reads a middle dot as a decimal point.

Expected, replay over the `research-base` held-out traces (`research_eval.py gate --label research-base`, judge
verdicts per cited sentence): catch share 0.15-0.35 of the judge-unsupported sentences (the gate sees wrong numbers,
bad `[n]` and unmarked preprints; most unsupported sentences overclaim in words, which it cannot see); false alarms
at most 0.05 of the judge-supported ones (rounding, numbers converted by the reader); reference answers 0/60 flagged.

Expected, the row with the gate against the same search without it (held out, 3 seeds, paired): quality +0.03 to
+0.08; fact right within ±0.03 (stripping keeps the sentence, only its citation goes); seconds +10 to +25% (a rewrite
costs one writer call, needed in a minority of answers). If the replay's false alarms exceed 0.05, the number check is
fixed on dev before the row is run.

## Research loop: dev traces for failure counts (expected, written before the run)

`research-dev` (30 dev questions x 3 seeds, the loop of this branch: citation-sorted search and the gate on; GPU free
at the time, not GPU 1 or the baseline's). Its traces are what step 4 counts failures on, per role: planner (the
reference is in no query's hits), reader (the reference was read but its note misses the fact), writer (a note has
the fact, the answer does not; or a cited sentence the judge does not support), gate (failures at turn 0, and what is
still stripped after the 2 rewrites).

Expected: reference found about 0.33 (the retrieval check's 10/30), so the planner and search still own most misses;
fact right 0.25-0.4; the gate fails at turn 0 in 20-40% of answers, mostly numbers, and strips a sentence in under
10% after the rewrites; about 3.5 minutes per question with the rewrites.

## Research loop: the reviewer (expected, written before the replay and the rows)

`Research(reviewer=Member)`, off by default (`run --reviewer-url/--reviewer-model`, `REVIEWER_ID=<provider server>`
in `scripts/research_eval.sh`). The reviewer gets the question, the notes and the answer with numbered sentences, and
answers `OK` or at most 10 lines `sentence N: problem -> fix`; the writer judges each flag from the notes, and only the
valid ones go into one rewrite; the gate stays last. Local models only: the writer is the doctor (E), the reviewer
another model of the scored panel (MedGemma or stock Qwen3.8), and the switched pair as well.

Replay first (`research_eval.py review --label <stored label> --reviewer-url ...`), flags against the judge's
per-cited-sentence verdicts, positive = unsupported. Expected: balanced accuracy 0.55-0.65 (a reviewer of the same
size as the writer, on the same notes, sees overclaims the gate cannot, but flags supported sentences too); the
reviewer whose balanced accuracy is higher on dev goes into the end-to-end rows. Rows (held out, paired against the
same loop without it): quality +0.02 to +0.06, fact right within ±0.03, seconds +20 to +40% (one review call, a flag
judgement and a rewrite in a minority of answers). If the replay's balanced accuracy is under 0.55, no row is run.

## Research loop: scores against expectations (kept up to date; each row's details in its own sections below)

| row | split | found | fact right | quality | solved all seeds | s | expected | verdict |
|---|---|---|---|---|---|---|---|---|
| `research-base` | held out | 0.117 | 0.261 | 0.434 | 12/60 | 120 | found ~0.1 (revised) | found as revised; fact right, quality below the first expectation |
| `research-cited` | held out | 0.267 | 0.439 | 0.604 | 24/60 | 127 | vs base: found +0.15-0.25, fact right +0.05-0.15, quality ±0.05, s +0-15% | found +0.15; fact right **+0.178**; quality **+0.170**; s +6%. Stays in |
| `research-none` | held out | 0 | 0.517 | – | 22/60 | 19 | fact right 0.15-0.25 | far above; loop −0.078 against it: stop criterion not met |
| `research-keep12` | held out | 0.300 | not scored | – | – | 211 | vs cited: found +0.04-0.10, s +30-50% | +0.033 (interval 0.000 to +0.083); s +67%. **Not admitted**, default 8 |
| `research-dev` | dev | 0.289 | 0.467 | 0.587 | 9/30 | 146 | found ~0.33, fact right 0.25-0.4 | found a bit low, fact right above |
| `research-dev-retry` | dev | 0.322 | 0.522 | 0.664 | 14/30 | 240 | vs dev: failed-query runs ≤ 5/90, found, fact right +0.03-0.08, quality +0.03-0.10; s +0-15% | 3/90; +0.033; +0.056; +0.077; s **+64%**. Stays in |
| `research-dev-planner` | dev | 0.400 | 0.511 | 0.685 | 13/30 | 139 | vs retry: found +0.05-0.12, failure 61 → 35-45, fact right +0.03-0.08 | +0.078; 61 → 54; −0.011, 4 questions worse; quality +0.021. **Out** |
| `research-none-dev` | dev | 0 | 0.433 | – | 9/30 | 26 | 0.45-0.60; not found 0.40-0.55; found 0.65-0.80; ~20 s | 0.433; 0.438; 0.42; 26 s |
| `research-dev-draft` (replay) | dev | 0.322 | 0.556 | – | 13/30 | 39 | vs write: +0.08-0.20; not found ≈ alone; found ≥ A − 0.03 | +0.022; 0.426 = alone; 0.828 = A. **Not admitted** |
| `research-dev-numbers` (replay) | dev | 0.322 | 0.522 | – | 12/30 | 9 | vs write: gate numbers 28 → 5-12, fact right ±0.02 | 28 → 24; −0.011, 2 questions worse. **Out** |
| `research-dev-retry` reasons (rejudge) | dev | – | – | – | – | – | 85-110 unsupported of 257; overclaim 35-55%, own knowledge 15-30%, numbers 10-25%, wrong `[n]` 5-15%, judge errors ≤ 10% | 98; overclaim 40%, own 11%, numbers 2%, wrong `[n]` 0, **judge errors 37%** (source cut at 6000 chars, no metadata) |
| `research-dev-plan-a` / `-plan-b` (search only) | dev | 0.322 / 0.367 | – | – | – | | A 0.30-0.36; B +0.06 to +0.14, runs without the reference 42-52 | A as expected; B +0.044, 61 → 57, 3 questions lost (diagnosis −6, risk +7, treatment +3). **Out** |
| `research-dev-retry-sj` (support judge rescore) | dev | 0.322 | 0.522 | 0.753 | 14/30 | 240 | unsupported 98 → 65-80, quality +0.05 to +0.10, judge errors ≤ 10% | 75; +0.089; **judge errors 41%** (29% strict): stays in, not good enough to score a writer rule; no row rescored |
| `research-dev-hop` (citation hop in the loop) | dev | 0.567 | 0.578 | 0.840 | 16/30 | 214 | vs retry: found 0.50-0.60, fact right 0.56-0.64, ≤ 2 worse, s 270-330; bar fact right ≥ +0.05 with the interval above 0 | found as expected; fact right **+0.056**, interval −0.078 to +0.178, 6 better / 2 worse; quality +0.176 (base judge); s 214. **Under the bar** (interval spans 0): stays opt-in, no held-out row |
| `research-sjcheck2` (support judge `quote-think`, 85 hand labels) | dev | – | – | – | – | ~180 a sentence | wrong among "no" 13-22% (7-13% strict), 38-42 found; bar ≤ 10% / ≤ 15%, ≥ 38 | 25% (18%), 42/45: just above its range, **fails the bar**; support judge work stops until new labels |
| `research-dev-overclaim` (replay) | dev | 0.322 | 0.533 | – | 12/30 | 9 | vs write: overclaims halve, fact right ±0.02, gate ±0.05 / ±1 | fact right ±0.000, 2 questions worse; gate 1.14 → 1.12, stripped 2 → 1. **Out** before the overclaim count |
| `research-dev-plan-c` (search only) | dev | 0.400 | – | – | – | | A 0.322 → 0.36-0.43, runs without 51-57, ≤ 1 question lost; full row if ≥ +0.08 and none lost | +0.078; 61 → 54; **2 questions lost** (rs-dx-10, rs-tx-08). **Out**, no full row |
| `research-dev-retry` more hits (search replay) | dev | – | – | – | – | | pool top 5/10/25/50/100: 34-38 / 35-39 / 35-40 / 37-42 / 40-45 of 81; 25 per query = 5 per query at 8 and 12 kept ±1 | 36 / 36 / 36 / 39 / 42; 21 and 30 (equal); deep pages add 2 questions (< 3). **Out** |
| `research-dev-retry` citation hop (search replay) | dev | – | – | – | – | | hop reaches 12-22 of the 39 runs no query finds, pool 50-60/81; top 2 added: +6 to +14 runs on 3-6 questions, none lost | 27/39, pool 69/81 (above); top 2 added: +3 runs, **1 question** (rs-dx-01), none lost. **Out** as a cut; the pool stays a lead |
| `research-dev-retry` hop picked by the doctor (search replay) | dev | – | – | – | – | | picks the reference on 3-6 of the 9 reachable questions; with the loop 30-39/81 runs, 10-13/27 questions, none lost; ≤ 2% bad picks | 6 of 9 (+2 more the cut had dropped); **45/81 runs, 15/27 questions (+8), none lost**; 0 bad picks. **Passes** the dev bar: full dev row next |
| `research-dev-retry-sj` support check (85 hand labels) | dev | – | – | – | – | | wrong among "no": base 35-45%, quote 15-30%, think 10-25%; bar ≤ 10% (≤ 15% strict) and ≥ 38/45 found | base 42% (28%), 43/45; quote 23% (12%), 37/45; think **26%** (18%), 42/45. **None passes** |
| `research-dev-read-ds` (replay, deepseek reader) | dev | 0.322 | 0.522 | – | 13/30 | 285 | vs write: fact right 0.53-0.58, ≤ 2 worse, relevant notes ±15%, 0 errors, 1-3 h; bar ≥ +0.05, interval above 0 | −0.011 (interval −0.100 to +0.078), 3 worse; relevant notes +42%; 0 errors on the rerun; ~9 h. **Out**: the doctor keeps the reader role |
| `research-retry` (base of the hop pair) | held out | 0.267 | 0.461 | 0.702 | 26/60 | 176 | found 0.27-0.33, fact right 0.44-0.52, ~240 s | as expected (found at the bottom); vs none −0.056 (interval −0.161 to +0.056) |
| `research-hop` (citation hop) | held out | 0.556 | 0.667 | 0.776 | 35/60 | 313 | vs retry: found +0.18 to +0.28, fact right +0.03 to +0.10, ≤ 4 worse; bar interval above 0 | found +0.289; fact right **+0.206** (interval +0.106 to +0.311), 3 worse; s not comparable (two GPUs). **Passes**: on by default. vs none **+0.150** (+0.039 to +0.267): stop criterion met |
| `deepseek-v4.1-flash` MedQA letter-only (vs the doctor) | MedQA 300 | – | 78.0% (doctor 82.3%) | – | – | 39 | deepseek 80-88%, within ±5 of the doctor, interval touching 0; unparsed ≤ 3 | **below its range**; −4.3 points (interval −9.7 to +0.7), 27 vs 40 discordant; 0 unparsed. The doctor does not trail on knowledge |
| `research-sjcheck3` (four support judges, 125 hand labels) | dev | – | – | – | – | | `quote-think` wrong among "no" 15-30%; most likely no judge ≤ 10% (≤ 15% strict) with ≥ 85% found | `quote-think` **42%**, above; base 53%, quote 35%, think 40% (balanced accuracy 0.65 / 0.80 / 0.78 / 0.75). **None passes**; `base` stays, quality keeps its caveat |
| `research-review` (reviewer Qwen3.8, 125 hand labels) | dev | – | – | – | – | | balanced accuracy 0.55-0.68 (sensitivity 0.35-0.60, specificity 0.75-0.92); bar ≥ 0.55 | **0.500** (0.06 / 0.94): 17 flags in 85 answers. **Under the bar**: no dev row (`research-dev-review` not run), step 5 stays off |
| `research-none-ds-dev` (deepseek alone vs the doctor alone) | dev | 0 | 0.622 (j1) / 0.422 (j2) | – | 13/30 | 198 | 0.40-0.55 (j1), paired within ±0.10; judge 2 0.00-0.08 lower relative; agreement 80-90% | **above**: +0.189 (+0.067 to +0.322) j1, +0.122 (+0.011 to +0.233) j2; 0.067 lower; 81%. **deepseek ahead under both judges**: the doctor's knowledge limits answers; a stronger-writer row next |
| `research-dev-hop-write` (writer replay A, the doctor) | dev | 0.567 | 0.567 (j1) / 0.433 (j2) | – | 16/30 | 15 | 0.54-0.62 (j1) | **in** range; quality not scored (fact only) |
| `research-dev-hop-write-ds` (writer replay B, deepseek writes) | dev | 0.567 | 0.656 (j1) / 0.500 (j2) | – | 17/30 | 234 | vs A +0.00 to +0.08, interval touching 0; j2 same sign, 0.00-0.08 smaller; bar ≥ +0.05, interval above 0 under both, quality ≤ 0.05 below | **+0.089** (+0.011 to +0.189) j1, 1 worse; **+0.067** (+0.000 to +0.167) j2, 0 worse: just above; **under the bar** (j2 interval touches 0, quality open) |
| `research-dev-hop-draft-ds` (writer replay C, deepseek revises its own answer) | dev | 0.567 | 0.700 (j1) / 0.611 (j2) | – | 14/30 | 231 | vs A +0.05 to +0.15, interval above 0; quality 0.00-0.08 lower; same bar | **+0.133** (−0.000 to +0.278) j1, 5 worse; **+0.178** (+0.022 to +0.333) j2: in range; **under the bar** (j1 interval touches 0, quality open) |
| `research-dev-hop-draft` (control D, the doctor revises its own answer) | dev | 0.567 | 0.533 (j1) / 0.400 (j2) | – | 13/30 | 42 | vs A −0.03 to +0.05 (j1) | **−0.033** under both judges: lower edge; the draft mode adds nothing, C's gain is deepseek's |
| `research-hop-write` (held-out writer A, the doctor) | held out | 0.556 | 0.672 (j1) / 0.494 (j2) | 0.790 (seed 0) | 34/60 | 10 | fact right 0.62-0.71; quality 0.74-0.82 | fact **in** range; quality **in** range |
| `research-hop-write-ds` (held-out writer B, deepseek writes) | held out | 0.556 | 0.683 (j1) / 0.489 (j2) | 0.815 (seed 0) | 34/60 | 74 | vs A +0.02 to +0.09, lower end −0.03 to +0.02, ≤ 5 worse; bar: ≥ 0 and lower end ≥ −0.05 under both judges, quality ≥ A − 0.05 | **+0.011** (−0.044 to +0.067) j1, 6 better / 4 worse: **below** the expected range; j1 part of the stay bar met (narrowly); **−0.006** (−0.033 to +0.022) j2, 3 / 4: sign differs from j1 (expected same sign); j2 point < 0: **fails the stay bar** (doctor back as writer, the owner's call); quality (seed 0) **+0.025** (−0.031 to +0.085), 20 better / 18 worse: in the expected ±0.05, quality part of the bar met |
| `research-dev-hop-write-aa` (A/A: writer A again, seeds +100) | dev | 0.567 | 0.589 (0.600, 0.533, 0.633) | – | 16/30 | 12 | 0.53-0.61 per seed; vs A ±0.04, interval spanning 0; discordant 10-20 of 90, sign p > 0.2 | **+0.022** (−0.022 to +0.089); seed 2 a bit above; discordant **4** runs (3/1, p 0.625) on **3 of 30 questions** (2/1): the writer-step floor, below the expectation. 0 of 90 answers identical |
| `research-dev-hop-write-rj0` (A's seed 0 judged again) | dev | 0.567 | 0.567 | – | – | – | 0-2 of 30 flips on identical answers | **0** of 30 |
| `research-dev-hop-aa` (full-loop A/A: `research-dev-hop` again end to end, seeds +100; 3090 Ti, base on a 4090) | dev | 0.600 | 0.567 (numeric; base 0.522) | – | 16/30 | (485, other card) | plans identical in ≥ 60 of 90; found changes in 0-8 runs; fact right discordant 8-20 runs on 5-12 questions; ±0.06, interval spanning 0 | plans **69**; found changes **5** (net +3); fact discordant **8** runs on **4** questions (6/2, p 0.29), 6 of them on 2 questions whose sources changed in all seeds; **+0.044** (−0.033 to +0.156): all in range except the question count (below) |
| `research-dev-r1` / `-r2` (search only, no hop, one / two planning rounds, same day) | dev | 0.344 / 0.333 | – | – | – | 55 / 99 (median) | r1 0.28-0.38; r2 − r1 +0.00 to +0.06, gained 1-3 questions, lost 0-2, +10-30 s a run; bar +0.08 with none lost | r1 in range; **−0.011** (3 better / 4 worse runs), gained 1, lost 2, +37 s: **bar not met**, second round closed |
| `research-dev-hop-write-num` (the writer A's answers on 29 numeric facts, fact judge with the numeric rule) | dev | – | 0.506 (0.517, 0.517, 0.483) | – | 14/29 | – | 48 of 87 right before; flips yes→no 3-10, no→yes 0-3 | **4** yes→no on **2** questions (rs-rk-08 ×3, rs-rk-06 ×1), **0** no→yes: as expected; 48 → 44 of 87. Over 2 flips: the numeric prompt is judge 1's fact prompt for new rows |

The new search beats the old loop on fact right and quality, more than expected. Where it finds the reference the
loop is far ahead of the doctor alone (0.83-0.85 vs 0.42-0.45); where it doesn't, the doctor alone is ahead, and
overall the doctor alone is ahead on held out. Prompt rules have not moved the doctor so far (planner and writer
numbers both out).

Since (2026-12-03 evening): the writer overclaim rule and planner prompt C are out too; on the search side more hits
per query and the link-count citation hop are out, and the citation hop picked by the doctor passes the dev replay
(reference kept 21 -> 45/81 runs, +8 questions, none lost), so its full dev row (`research-dev-hop`) runs. None of the
three support judges passes on the 85 hand labels (wrong among "no" 42 / 23 / 26%); `quote-think` runs. `quote-think`
(4th judge) fails too: 25% wrong (18% strict). The citation hop's
dev row: found 0.322 → 0.567, fact right +0.056 but its interval spans 0: opt-in; the owner sent it to held out
anyway (paired rows `research-retry` / `research-hop`, running, bar set before). deepseek as the reader: fact right
−0.011 against the doctor's notes: out, the reader is not the gap. On held out (2026-12-05) the hop passes its bar: fact right
0.461 → 0.667 (+0.206, interval +0.106 to +0.311, 3 questions worse), and the loop with the hop beats the doctor alone
(+0.150, interval +0.039 to +0.267), the stop criterion.
| `research-broad-split` / `-base` / `research-dev-split-trigger` (split step; broad set of 8, 1 seed, GPU 2; narrow dev 30) | broad / dev | – | – | – | – | ~466 / 241 | split fires 7-8 of 8, empty 0-1 and < base, ≥ 6 of 8 cite ≥ 4 sub-questions; narrow fires 0-2 of 30 | fires **8**/8; empty **0** vs base 1 (rb-01); 7/8 cite ≥ 4 sub-questions; narrow **1**/30: **bar met**, `split=True` on |

## Research loop: baseline result (`research-base`, held out, 3 seeds, scored 2026-12-01)

Traces 2026-11-30/12-01 on GPU 3 (main's loop: default Europe PMC ranking, no gate, no reviewer); judge
deepseek-v4.1-flash (sglang fp8, llm_coder's `judge` service).

| label | split | reference found | fact right | quality | solved in all seeds | seconds |
|---|---|---|---|---|---|---|
| research-base | heldout | 0.117 (0.117, 0.117, 0.117) | 0.261 (0.250, 0.267, 0.267) | 0.434 (0.412, 0.454, 0.435) | 12/60 | 120 |

Split by reference and outcome (180 runs):

| | runs | reference found | fact right |
|---|---|---|---|
| openFDA label (7 questions) | 21 | 21 | 19 |
| paper (53 questions) | 159 | 0 | 28 |

- Reference found: 0.117, every hit a label, 0/159 for papers. The first expectation (0.2-0.35) was wrong; the
  revision from the dev retrieval check (about 0.1, papers near 0) holds.
- Fact right: 0.261, below the expected 0.3-0.45. With the reference found it is 19/21; without it 28/159 (0.18),
  from the model's own knowledge or another source.
- Quality: 0.434, well below the expected 0.6-0.8. 38 answers cite nothing and score 0 by definition (none of them
  has the fact right); over the 411 cited sentences of the rest, the judge supports 220 (0.535). The expectation's
  premise ("what is cited is mostly supported") is wrong: half the cited sentences overclaim or cite the wrong
  source, which is what the gate and the reviewer are for.
- Seconds: 120 per question, below the smoke run's 3 minutes.

So the search ranking stays the first change to measure (`research-cited`, running), and quality has room the gate
and reviewer rows can show. Judge speed for reference: about 30-40 s per prompt (sglang fp8, experts on CPU), 5 hours
for the 875 calls of this row.

## Research loop: the no-research control and when to stop (expected, written 2026-12-01 before the research-cited and gate results)

The baseline leaves open whether the loop beats the doctor answering alone. Fact right without the reference found
was 28/159 (0.18), but those answers also had off-topic sources in front of them, and the 38 that cite nothing had no
fact right, so 0.18 is only a hint of the doctor's own level.

Control row `research-none` (`run --no-research`, `NO_RESEARCH=1`: the doctor's plain chat answer, the bot's system
prompt and sampling with the seed, the diagnosis ladder off; no planner, search, reader or gate): 60 held-out questions
x 3 seeds, scored on fact right only (reference found is 0
and quality undefined, nothing is cited). Expected: fact right 0.15-0.25, about 20-40 s per question.

Stop criterion, fixed now so the held-out results cannot shape it: once the research-cited row and the gate row are
scored, the loop stays an opt-in (`/research`, the chat toggle) and is made a default nowhere unless
- fact right is at least 0.35 and above `research-none` with the paired bootstrap interval excluding 0, and
- of the cited sentences, the judge supports at least 0.6.

If either fails, that is recorded here with the numbers; the reviewer and rules files are then measured only if
their expected gain could close the gap (reviewer: quality +0.02 to +0.06), otherwise the next work is retrieval and
the reader, or the loop is dropped.

## Research loop: search pool and cut, dev replay (expected, written 2026-12-01 before the replay)

On `research-dev` (citation-sorted search and the gate) the reference paper is in none of the 8 kept sources on
64/90 runs (24/30 questions). Replay on the stored planner queries of all 90 dev runs, Europe PMC only, no model and
no judge (`research_eval.py retrieval --label research-dev`): each paper query is fetched once with 100 hits in its own
sort, and smaller pages are its top k. Labels are left as the loop has them. Variants, each against the loop as it is
(5 hits per query, round-robin merge, 8 kept):
1. pool: the reference anywhere in the top 5, 25 or 100 of any query (the ceiling for any cut);
2. rerank: the top 25 per query merged, then ranked by how many of the question's and the queries' words the title
   (counted twice) and abstract hold, weighted by rarity in the pool; 8 kept;
3. the recent query without year ranges the planner put in its terms (18 of the 90 runs);
4. the review query without the words its publication-type filter already covers (review, systematic, meta-analysis,
   guideline; all 90 runs have them).

Expected: the reference in the top 5 of some query on about the loop's share (26/90 runs), in the top 25 on 40-50%
and in the top 100 on 50-65%; the rerank keeps it on 35-45% of runs (+10 to +20 runs); 3 within ±2 runs; 4 within
±5 runs. A variant goes into the loop only if it gains on at least 3 dev questions and loses none; then it is a
held-out row against `research-cited`.

Result (2026-12-01, 278 distinct queries, 81 runs on the 27 dev paper questions; `work/retrieval-research-dev.txt`):

| search | runs with the reference kept | questions | gained | lost |
|---|---|---|---|---|
| loop (5 per query, 8 kept) | 21/81 | 7/27 | | |
| pool: in the top 5 of any query | 36/81 | 12/27 | 5 | 0 |
| pool: in the top 25 of any query | 36/81 | 12/27 | 5 | 0 |
| pool: in the top 100 of any query | 42/81 | 14/27 | 7 | 0 |
| no year ranges in the recent query | 21/81 | 7/27 | 0 | 0 |
| review query without review words | 21/81 | 7/27 | 2 | 2 |
| rerank top 25 per query by words, 8 kept | 3/81 | 1/27 | 0 | 6 |

- Where the reference is found at all it is at rank 0-3 of a query (21 runs at rank 0, 12 at 1, 3 at 3, 6 at 25-99),
  42 of 48 times in a citation-sorted twin (36 the main one). So pages of 25 add nothing, and 100 add 6 runs at ranks
  no cut would keep. The expectation (top 25 on 40-50%, top 100 on 50-65%) was too high; the top 5 share (36/81, 0.44)
  is above the expected 26/90 because the loop throws half of it away.
- The rerank by question words loses the reference on 6 questions and gains none: it ranks wordy on-topic papers over
  the highly cited review or trial the citation sort put first. Out.
- Year ranges and review words: no effect (0/0, 2/2). Out.
- The loss is the cut: the reference is in a query's top 5 on 36 runs and kept on 21. Round robin takes rank 0 of
  every query first (up to 3 labels and 7 paper queries, more than 8 slots), so the reference at rank 1-3 of the
  main twin is never reached.

Follow-up on the same cache (expected, written before computing): (a) the citation-sorted twins first in the round
robin, after the labels: kept on 28-34 runs, no question lost; (b) 12 kept instead of 8 (reader cost +50%): 28-34
runs. Rule as above: into the loop only with a gain on at least 3 dev questions and none lost.

| cut | runs with the reference kept | questions | gained | lost |
|---|---|---|---|---|
| loop (8 kept, round robin in plan order) | 21/81 | 7/27 | | |
| (a) citation-sorted twins first, 8 kept | 27/81 | 9/27 | 2 (rs-dx-09, rs-rk-02) | 0 |
| (b) 12 kept | 30/81 | 10/27 | 3 (rs-dx-09, rs-rk-02, rs-tx-04) | 0 |

(a) gains 6 runs, just under the expected 28-34, and 2 questions, under the bar of 3: out. (b) gains 9 runs (within
28-34) on 3 questions and loses none: it passes the dev bar, at 4 more reader calls per question (about +50% reading
time). Its next step is a held-out row against `research-cited` with only the cut changed; not run yet. Even then the
reference is kept on at most 36/81 dev runs (the top-5 pool) unless the planner's queries change: 39/81 runs have it
in no query's top 100, so the planner owns the larger share of what is left.

## Research loop: dev traces result (`research-dev`, dev, 3 seeds, scored 2026-12-02)

The loop of this branch (citation-sorted search, the gate on), 30 dev questions x 3 seeds on GPU 3; judge
deepseek-v4.1-flash. Dev numbers, not comparable with the held-out rows.

| label | split | reference found | fact right | quality | solved in all seeds | seconds |
|---|---|---|---|---|---|---|
| research-dev | dev | 0.289 (0.333, 0.300, 0.233) | 0.467 (0.500, 0.533, 0.367) | 0.587 (0.640, 0.597, 0.524) | 9/30 | 146 |

Against the expectation:
- Reference found 0.289, near the expected 0.33 (the retrieval check's 10/30 was seed 0 only; seed 0 here is 0.333).
- Fact right 0.467, above the expected 0.25-0.4. With the reference found 22/26, without it 20/64.
- The gate fails at turn 0 in 11/90 answers (0.12), below the expected 20-40%; all 28 failures are numbers, as
  expected. After the rewrites a sentence is stripped in 3/90 answers (under the expected 10%).
- 146 s per question, below the expected 3.5 minutes.
- Quality 0.587: 15 answers cite nothing; of the 293 cited sentences the judge supports 208 (0.71).

Failure counts (`research_eval.py failures --label research-dev`, `work/failures-research-dev.txt`; reader notes not
judged yet, that part needs the judge from a `--llm` service):

| role | runs | distinct dev questions | candidate for a rule (>= 3 questions) |
|---|---|---|---|
| planner: reference in no kept source | 64 | 24 | yes |
| reader (unjudged part) | 0 | 0 | no |
| writer: reference note has the fact, answer does not | 4 | 2 | no |
| writer: a cited sentence the judge does not support | 50 | 25 | yes, but the pattern is not known yet |
| gate turn 0 | 28 sentences in 11 answers | 4 | yes |
| gate stripped | 7 sentences in 3 answers | 2 | no |

- Gate turn 0: every failure is a percentage not in the cited text. Two kinds: the writer converts a ratio into a
  percentage (rs-dx-05: hazard ratio 1.64 written as "64%"), and percentages that are in no note (rs-dx-03: 25%,
  12%, 7.5%, 10%, the same in all 3 seeds). A writer rule ("give numbers exactly as the note has them; do not turn
  ratios into percentages") is the candidate; its replay is a `replay --role writer` on these traces, both arms.
- Writer unsupported: 25 questions, so it qualifies, but the scores keep no per-sentence reason. Writing a rule needs
  the judge's reason per unsupported sentence first (a judged pass over the 85 sentences).
- Planner: 24 questions; the search replay above says 39/81 paper runs have the reference in no query's top 100. A
  planner rule is a `run --rules` on dev, with the doctor on a card.

## Research loop: gate replay result (`research-base`, held out, 2026-12-02)

`research_eval.py gate --label research-base` (`scripts/research_gate.sh`; judge verdicts per cited sentence cached in
`eval/results/research/research-base/gate_support.jsonl`, output `work/gate-research-base.txt`).

| | expected | result |
|---|---|---|
| catch share (flagged among judge-unsupported) | 0.15-0.35 | 8/194 (0.041) |
| false alarms (flagged among judge-supported) | at most 0.05 | 11/217 (0.051) |
| reference answers flagged | 0/60 | 2/60 (third run, after a retry on 5xx was added to the reference fetch; the first two runs died on Europe PMC 500/503) |

- Catch share far below the expectation. Of the 194 unsupported sentences the gate flags 8: 3 bad `[n]` (one answer,
  3 seeds), 2 titles that do not match the DOI record, 3 percentages not in the text. The rest overclaim in words,
  which the gate cannot see; the expectation's "most unsupported sentences overclaim in words" holds, more strongly
  than guessed.
- False alarms, by check: 8 are "a preprint, and the sentence does not say so" (rs-dx-11 x 5, rs-tx-30 x 3). The judge
  checks support, not labelling, so these are the gate's policy doing its job, not wrong flags. The number check's
  own false alarms are 3/217 (0.014): "2550 mg" against the label's "2,550 mg" (rs-tx-12, 2 seeds; a thousands
  separator), and "35%" computed from "7 patients" of 20 (rs-rk-24, 1 seed).
- The 2 flagged reference answers are the eval set's own wording, not the source's: rs-rk-12's fact says "7-fold"
  for RR 7.43, rs-rk-15's "12% higher" for RR 1.12. The check does not accept a number derived from the text (a
  ratio as a percentage or a fold), the same conversion it catches the writer making on dev (hazard ratio 1.64 as
  "64%"). Whether a derived number should pass is a policy choice; as built, the gate asks for the source's own
  numbers, and these two facts do not use them.
- Flags vary between replays: 17, 19 and 18 flagged in three replays; the 2 title mismatches appear only when
  Crossref answers (a failed fetch is "unchecked", by design).
- The thousands separator is a real gap in the number check, but it was found on held-out answers; by the standing
  rules it can only be fixed from a dev case.

So by the row's condition (false alarms over 0.05 means fix the number check first) the gate is just over, all of
it from preprint labelling; the number check alone is under. With a catch share of 0.04 the gate row's expected
quality gain (+0.03 to +0.08) is unlikely; its value is labelling preprints and removing bad `[n]`.

## Research loop: where dev answers go wrong (review, 2026-12-02, dev traces only)

A pass over the poor `research-dev` results to find what to change next; held-out answers are not used for this
(standing rule). Numbers from the traces, `scores.jsonl` and the search replay cache.

1. **Europe PMC failures inside the loop.** 30/90 dev runs had at least one query fail (read timeouts, 503, dropped
   connections; the loop sends all 7-14 queries at once and never retries), 8 runs lost every query and answered
   "the sources found do not answer". Runs with no failed query: found 21/60 (0.35), fact right 32/60 (0.53),
   quality 0.71; some failed: 5/22, 10/22, 0.46; all failed: 0/8, 0/8, 0. On held out it hit fewer runs
   (`research-cited` 11/180, `research-base` 6/180: the dev row ran while Europe PMC was slow). Candidate: retry with
   backoff on 5xx and dropped connections, and a cap on parallel queries. A code fix, not a rule; dev row to confirm.
2. **The planner's terms are too narrow.** 13 of the 27 dev paper questions never have the reference in any query's
   top 100 over 3 seeds. Their main queries carry outcome words on top of the concepts ("minor head injury CT scan
   indication", "PSA screening prostate cancer diagnosis rate", "smoking cessation life expectancy gain"), and every
   word must match. Hand-written short queries of the core concepts with the citation sort put the reference in the
   top 5 for 5 of 7 tried (Canadian CT Head Rule at rank 0, pre-eclampsia rank 1, rapid influenza tests rank 2) — by
   hand, so only a hint. Candidate planner rule: "the main query names 2-4 core concepts only, no outcome or
   measure words (rate, risk, indication, sensitivity, gain)"; its test is a planner `run --rules` on dev, both arms.
3. **The cut to 8 sources** (search replay above): 12 kept passes the dev bar.
4. **Writer numbers** (gate turn 0 on 4 questions): ratios turned into percentages, percentages in no note.
5. **Writer, reference read but fact missing**: 4 runs on 2 questions (rs-tx-03 leaves out the 50 mg dose in all
   3 seeds), under the rule bar.
6. **Unsupported cited sentences** (85 of 293 on 25 questions): the largest quality loss, but the judge's reasons
   are not kept per sentence; a judged pass over those 85 is needed before any rule.

Order by expected gain per GPU hour: 1 (affects a third of the dev runs, no model change), then 2 and 3 (retrieval,
which bounds fact right), then 6 (quality), then 4.

## Research loop: search retry and the planner rule, dev rows (expected, written 2026-12-02 before the runs)

Change in the loop: Europe PMC and openFDA calls go through `research.get`, which waits 5 s, then 10 s and tries
again on a 5xx or a failed connection (3 tries in all; a 4xx is final); at most 4 queries run at once instead of all
7-14. Candidate planner rule (`salve/rules-candidates/planner-concepts/planner.md`, from the review above: 13 dev
paper questions never reach the reference, their queries carry outcome words):
"Keep each query to 2-4 core concepts (...); leave out outcome and measure words such as rate, indication,
sensitivity, specificity, prognosis, gain or long-term, except "adverse effects" in the harms query."

Rows, dev, 3 seeds, gate on, GPU 3, judge as before:
1. `research-dev-retry`: this loop with the retry, no rules. Against `research-dev`: runs with a failed query
   from 30/90 to at most 5/90, runs with every query failed from 8 to 0; reference found +0.03 to +0.08, fact
   right +0.03 to +0.08, quality +0.03 to +0.10 (the 15 answers citing nothing drop to about 7); seconds +0 to +15%
   (retries and fewer parallel calls). Europe PMC's state differs between days, so the failed-query counts are the
   direct measure, the scores only a check.
2. `research-dev-planner`: the same with `--rules salve/rules-candidates/planner-concepts`, paired against
   `research-dev-retry` (both arms, same seeds). The targeted failure (reference in no kept source) from about
   55-60 runs to 35-45; never-found questions from 13 to 7-10; reference found +0.05 to +0.12; fact right +0.03 to
   +0.08. By the rule bar (the targeted failure at least halves, no dev question worse) it most likely does not pass:
   the expected drop is a third, not a half. If it does not, it stays out and the planner prompt itself ("the
   condition, the outcome") is the next thing to look at, as a prompt change measured the same way.

## Research loop: 12 kept sources, held-out row (expected, written 2026-12-02 before the run)

Switch: `Research(keep=N)`, `run --keep N`, `KEEP=N` in `scripts/research_eval.sh` (default 8, unchanged). Row
`research-keep12`: `research-cited`'s loop (citation-sorted search, no gate, no rules) with `KEEP=12`, 60 held-out
questions x 3 seeds, paired against `research-cited`. One more difference than the cut: this row has the Europe PMC
retry, `research-cited` did not (11/180 of its runs had a failed query); so the comparison is also given on the
questions where no `research-cited` run had a failed query.

Expected, from the dev replay (21 -> 30 of 81 paper runs, +3 questions, none lost) scaled down for held out:
- reference found 0.267 -> 0.30-0.36 (+0.04 to +0.10); no question that `research-cited` found in all 3 seeds lost;
- fact right +0.02 to +0.06 (about half the found gain turns into a right fact, as on dev: 22/26 with it found);
- quality -0.03 to +0.03 (more notes in front of the writer, more off-topic ones among them);
- seconds +30% to +50% (4 more reader calls per question).

Admitted into the loop (default 12) if reference found gains at least 0.03 with the paired interval excluding 0 and
fact right does not drop; otherwise the default stays 8 and the result is recorded here.

## Research loop: gate row decision (2026-12-02)

Skipped, by the owner's decision on the replay numbers above: catch share 0.04 makes the row's expected quality gain
(+0.03 to +0.08) unlikely, and the row costs about 6 GPU hours. The gate stays opt-in (`GATE=1`, `Research(gate=True)`)
for what it does catch: unlabelled preprints and `[n]` that point at no source. The stop criterion is read on
`research-cited` (and `research-keep12`, if admitted) against `research-none`. Unsupported sentences that overclaim in
words are left to the reviewer (step 5), the only part of the loop that reads meaning.

## Research loop: the doctor alone on dev (expected, written 2026-12-02 before the run)

Seen on held out while `research-none` and `research-cited` were still being scored (113 common pairs): the doctor
alone has fact right 0.51 against the loop's 0.43. Split by whether the loop found the reference: found 31 pairs,
loop 0.84 vs alone 0.77; not found 86 pairs, loop 0.28 vs alone 0.43. The writer prompt answers "from nothing else"
and says when the notes do not answer, so on a missed search it drops what the doctor knows (median 157 words vs 400).
This came from held-out answers, so by the standing rule it may not shape a change; it is checked on dev first.

Row `research-none-dev` (`NO_RESEARCH=1`, dev, 3 seeds, GPU 3, scored with the judge in the same service), paired
with `research-dev` (and `research-dev-retry` once scored). Expected:
- fact right 0.45-0.60 overall (dev loop: 0.467);
- on the dev runs where the loop did not find the reference (64/90 in `research-dev`): alone 0.40-0.55 vs the loop's
  0.31 (20/64); on the found runs (26): alone 0.65-0.80 vs the loop's 0.85 (22/26);
- about 20 s per question.

Next step if on the not-found runs the doctor alone is at least 0.08 above the loop (paired by question, at least
5 more questions right than wrong): a draft-first writer (the doctor's own answer, then the notes to cite, correct or
mark it as own knowledge), replayed on the dev traces with both arms. Otherwise the writer stays as it is and the
held-out gap is recorded as unexplained.

## Research loop: draft-first writer, dev replay (expected, written 2026-12-02 before any replay)

Change (opt-in, default off): `Research(draft=f)`, `run --draft`. Before the notes are written up, the doctor gives
its plain chat answer (as in `research-none`); the writer (`DRAFT_WRITE_PROMPT`) keeps that draft, cites the notes
that support a sentence, corrects a sentence a note contradicts, adds a missing finding from the notes, and leaves
the rest without a number; the answer ends with "Sentences without a number are the model's own knowledge". With no
relevant note the answer is the draft. `replay --role writer --draft-from L` takes the drafts from the stored
answers of a `--no-research` label (same question and seed), so the replay needs no extra generation.

Runs only if the dev no-research row passes its condition above. Replays on the `research-dev-retry` traces (dev,
3 seeds, gate on as in that row), both arms on the same notes and seeds:
- A `research-dev-write`: `replay --role writer --gate` (the current writer);
- B `research-dev-draft`: the same with `--draft-from research-none-dev`.

Expected, B against A: fact right on the runs where the reference was not found to within 0.05 of
`research-none-dev` on the same runs (A about 0.3); on found runs no lower than A - 0.03; overall +0.08 to +0.20.
Supported share of cited sentences at least 0.6 (fewer cited sentences, each tied to a note). Seconds: B's writer
input is longer by the draft (about 400 words), +5 to +15% writer time.
Admitted as the `/research` writer if overall fact right gains at least 0.08 with the paired interval excluding 0,
no more than 2 dev questions lose, and the supported share stays at least 0.6; then one held-out row confirms.

## Research loop: the no-research control, result (`research-none`, held out, 3 seeds, scored 2026-12-02)

| label | reference found | fact right (seeds) | quality | solved in all seeds | seconds |
|---|---|---|---|---|---|
| research-none | 0 | 0.517 (0.500, 0.533, 0.517) | - | 22/60 | 19 |
| research-base | 0.117 | 0.261 | 0.434 | 12/60 | 120 |
| research-cited (123/180 scored) | 0.289 | 0.400 | 0.563 | 24/60 | 131 |

Against the expectation (fact right 0.15-0.25, 20-40 s): far above on fact right, at the low end on time. The 0.18
of the baseline's not-found runs was not the doctor's own level; the loop's writer drops what the doctor knows.
- Alone minus `research-base`: fact right +0.256, interval +0.133 to +0.372, better on 28 questions, worse on 6.
- Alone minus `research-cited` (partial): +0.083, interval -0.031 to +0.192, better on 16, worse on 13.

Stop criterion, fact-right part (final once `research-cited` is fully scored): the loop is not above
`research-none`; on the partial scores it is 0.08 below. So far the loop stays opt-in. The dev row
`research-none-dev` decides whether the draft-first writer replay runs (its expectation above).

## Research loop: planner rule, dev row, reference found (`research-dev-planner`, traces done 2026-12-02 19:28)

Deterministic part, from the traces (no judge yet), 90 runs each, 0 errors:

| label | reference found | runs without the reference kept | questions never found (all seeds) | seconds |
|---|---|---|---|---|
| research-dev | 0.289 | 64 | 19 | 146 |
| research-dev-retry | 0.322 | 61 | 20 | 240 |
| research-dev-planner | 0.400 | 54 | 18 | 139 |

Against the expectation: found +0.078 over `research-dev-retry` (expected +0.05 to +0.12); the targeted failure from
61 to 54 runs (expected 35-45); by question, found in more seeds on 5, fewer on 2. The rule bar (the failure at least
halves, no dev question worse) is not met on this count, as expected; the rule stays a candidate until fact right
is scored (`research-dev-planner-facts`), then it is decided. The retry row's 240 s against 146 s is not in its
expected +0-15%; not yet looked into.

## Research loop: why `research-dev-retry` took 240 s (looked into 2026-12-02)

Expected +0 to +15% over `research-dev` (146 s); measured 240 s (+64%). From the stored traces (no stage times in
them) and the service logs:

| row | ran | seconds mean / median / p90 | notes | full texts | gate turns | answer words | s per note |
|---|---|---|---|---|---|---|---|
| research-dev | 12-01 15:35-19:09 | 146 / 141 / 258 | 6.9 | 2.7 | 1.00 | 166 | 12-25 |
| research-dev-retry | 12-02 10:01-15:56 | 240 / 233 / 358 | 7.8 | 3.2 | 1.16 | 192 | 27-34 |
| research-dev-planner | 12-02 16:01-19:28 | 139 / 129 / 189 | 7.8 | 2.0 | 1.11 | 183 | 13-24 |

- Not the retry code: `research-dev-planner` runs the same loop (retries, 4 queries at once) at 139 s.
- Not more work: the planner row reads as many notes (7.8) and writes as long answers; retry reads ~1 more full text
  per run, which explains a few percent, not +64%.
- The slowness is even over all six hours (27-34 s per note in every block of 15 runs), so it is not one burst of
  Europe PMC failures. Something made the doctor or the searches slower all morning; which one cannot be told now:
  - its llama-server log (`work/serve-research-dev-retry.log`) was overwritten when devbox restarted the service at
    15:56 (20 lines left; `research-dev` and `research-dev-planner` logs show 39 and 38 generated tok/s);
  - `research.get` did not log its retries, and the traces carry only the total seconds.
  - Other services on GPU 3 then: `research-none` tried to start on CUDA3 :8097 13 times from 09:55 to 10:03 and
    again at 12:54-12:55 (with `research-keep12`); each load failed with "cudaMalloc failed: out of memory" (the
    retry row held the card) and exited, so no second server stayed on the card. Its 10:03 start failed its
    prerequisite check with "Europe PMC unreachable from this container", so Europe PMC was failing that morning;
    slow searches with retries (waits of 5 and 10 s, 60 s timeouts) are the likelier cause, not proven.
- Consequence for the comparisons: seconds of `research-dev-retry` are not used for any decision; its scores are
  unaffected (the same answers whatever the speed).

Added so the next slow row can be split: each answer carries `stages` (seconds of plan, search, read, write, and
check when the gate or reviewer is on), the run's progress line prints them, and `research.get` logs each retry
(`retry 1/2 www.ebi.ac.uk: HTTP 503`). `scripts/research_eval.sh` will append to the llama-server log with a start line
instead of overwriting it; that commit waits on `claude/research-draft` until no service runs the script.

## Research loop: search retry, dev row, result (`research-dev-retry`, fact right scored 2026-12-02 21:40)

| label | runs with a failed query | runs with every query failed | reference found | fact right (seeds) | solved in all seeds | seconds |
|---|---|---|---|---|---|---|
| research-dev | 30/90 | 8 | 0.289 | 0.467 (0.500, 0.533, 0.367) | 9/30 | 146 |
| research-dev-retry | 3/90 | 0 | 0.322 | 0.522 (0.567, 0.500, 0.500) | 14/30 | 240 |

Against the expectation: failed-query runs 30 -> 3 (expected at most 5) and all-failed 8 -> 0, the direct measure,
met. Reference found +0.033 and fact right +0.056 (interval -0.044 to +0.178; better on 6 questions, worse on 3),
both inside the expected +0.03 to +0.08. Seconds +64%, outside +0-15% (see "why research-dev-retry took 240 s").
Quality waits for the full scoring. The retry stays in.

## Research loop: planner rule decision (`research-dev-planner`, fact right scored 2026-12-02 22:02)

| label | reference found | runs without the reference kept | fact right (seeds) | solved in all seeds | seconds |
|---|---|---|---|---|---|
| research-dev-retry | 0.322 | 61 | 0.522 (0.567, 0.500, 0.500) | 14/30 | 240 |
| research-dev-planner | 0.400 | 54 | 0.511 (0.467, 0.533, 0.533) | 13/30 | 139 |

Fact right -0.011 (interval -0.133 to +0.122; better on 2 questions, worse on 4), against the expected +0.03 to
+0.08. The targeted failure fell by a ninth (61 -> 54), not by half, and 4 questions got worse: **out** by the rule
bar. `salve/rules/planner.md` stays empty; the candidate stays in `salve/rules-candidates/planner-concepts/` as a
record. As written before the run, the next planner step is the planner prompt itself ("the condition, the
outcome"), measured the same way. The extra references it found did not turn into right facts, so the reader and
writer on found references are checked first (`failures` once the full scores are in).

## Research loop: the doctor alone on dev, result (`research-none-dev`, dev, 3 seeds, scored 2026-12-02 22:42)

| label | fact right (seeds) | solved in all seeds | seconds |
|---|---|---|---|
| research-none-dev | 0.433 (0.433, 0.433, 0.433) | 9/30 | 26 |
| research-dev | 0.467 (0.500, 0.533, 0.367) | 9/30 | 146 |
| research-dev-retry | 0.522 (0.567, 0.500, 0.500) | 14/30 | 240 |

(The three seeds' equal means are a coincidence: 13/30 right in each, the answers differ between seeds for every
question.) Alone minus loop: -0.033 against `research-dev` (interval -0.211 to +0.133; better on 9, worse on 10),
-0.089 against `research-dev-retry` (interval -0.267 to +0.089; better on 6, worse on 10). The held-out gap (alone
+0.08 over `research-cited`) does not show on dev overall.

Split by whether the loop kept the reference (paired per run; questions counted by summed seeds):

| pairing | runs | loop | alone | alone - loop | questions alone better / worse |
|---|---|---|---|---|---|
| research-dev, not found | 64 | 0.312 | 0.438 | +0.125 | 9 / 4 |
| research-dev, found | 26 | 0.846 | 0.423 | -0.423 | 1 / 7 |
| research-dev-retry, not found | 61 | 0.377 | 0.426 | +0.049 | 5 / 3 |
| research-dev-retry, found | 29 | 0.828 | 0.448 | -0.379 | 1 / 7 |

Against the expectation: overall 0.433 (expected 0.45-0.60, a little below); not found, alone 0.438 vs the loop's
0.312 (expected 0.40-0.55 vs 0.31, met); found, alone 0.42 (expected 0.65-0.80, far below: on these questions the
loop's sources carry the fact the doctor does not know); 26 s (expected about 20).

Condition for the draft-first replay (alone at least 0.08 above the loop on the not-found runs, at least 5 more
questions right than wrong): met against `research-dev`, the row it was written for (+0.125, 9 - 4 = 5, at the
edge); not met against `research-dev-retry` (+0.049, 5 - 3 = 2), the row whose traces the replay uses. The retry
lifted the loop on not-found runs (0.312 -> 0.377), which shrank the gap. Whether the replay runs is the owner's
call (asked 2026-12-02 22:50).

## Research loop: citation-sorted search, held-out result and the stop criterion (`research-cited`, scored 2026-12-02 23:28)

| label | reference found | fact right (seeds) | quality (seeds) | solved in all seeds | seconds |
|---|---|---|---|---|---|
| research-base | 0.117 | 0.261 (0.250, 0.267, 0.267) | 0.434 (0.412, 0.454, 0.435) | 12/60 | 120 |
| research-cited | 0.267 | 0.439 (0.400, 0.467, 0.450) | 0.604 (0.638, 0.584, 0.590) | 24/60 | 127 |
| research-none | 0 | 0.517 (0.500, 0.533, 0.517) | - | 22/60 | 19 |

Against the expectation (vs `research-base`): reference found +0.15 (expected +0.15 to +0.25, the low edge); fact
right +0.178, interval +0.089 to +0.278, better on 15 questions, worse on 2 (expected +0.05 to +0.15, above);
quality +0.170, interval +0.086 to +0.261, better on 34, worse on 17 (expected within ±0.05, far above: the
answers citing nothing fell from 38 to 18); seconds +6% (expected +0-15%). The search change stays in.

Stop criterion (written 2026-12-01):
- fact right at least 0.35: 0.439, met;
- above `research-none` with the paired interval excluding 0: -0.078, interval -0.189 to +0.039 (better on 13,
  worse on 16), **not met**;
- the judge supports at least 0.6 of the cited sentences: 344/540 = 0.637, met.

So the loop stays opt-in (`/research`, the chat toggle) and is made a default nowhere. As written with the
criterion, the reviewer (quality +0.02 to +0.06) cannot close a fact-right gap, so it is not measured next; the next
work is the writer on missed searches (the draft-first replay, running), retrieval (`research-keep12`, running) and
the reader on found references.

## Research loop: 12 kept sources, held-out result (`research-keep12`, traces done 2026-12-03 01:10)
Paired against `research-cited`, 60 held-out questions x 3 seeds, 180/180 traces, no error traces. Reference found
needs no judge; fact right and quality are not scored (the row ran with `JUDGE=later`).

| | `research-cited` | `research-keep12` | expected |
|---|---|---|---|
| reference found | 0.267 | 0.300 (+0.033, interval 0.000 to +0.083) | 0.30-0.36 (+0.04 to +0.10) |
| papers found | 27/159 | 33/159 | |
| questions better / worse (found, seed sum) | | 2 / 0 (rs-rk-13, rs-tx-25, all 3 seeds each) | none lost |
| on the 49 questions with no failed query in `research-cited` | 0.224 | 0.265 (+0.041) | |
| runs with a failed query | 11/180 | 2/180 | |
| notes per run | 7.7 | 11.8 | |
| seconds median | 115 | 193 (+67%) | +30% to +50% |

Against the bar written before the run: the gain is 0.033, at least 0.03, but the paired interval does not exclude 0
(its low edge is 0.000: the whole gain is two questions). **Not admitted: the default stays 8.** None of the 16
questions `research-cited` found in all seeds was lost. The gain is below the expected +0.04 to +0.10 and the time
cost is above the expected one; the dev replay's +3 questions shrank to +2 on held out. Fact right isn't needed for
the decision and isn't scored for now (it would take ~180 judge calls while the judge is the bottleneck); `KEEP=N`
stays as a switch.

## Research loop: draft-first writer, dev replay result (`research-dev-draft` vs `research-dev-write`, fact right scored 2026-12-03 01:30)
Both arms replay the writer on the `research-dev-retry` traces (gate on), the drafts from `research-none-dev`; fact
right only.

| runs | n | A `research-dev-write` | B `research-dev-draft` | `research-none-dev` | expected B |
|---|---|---|---|---|---|
| reference not found | 61 | 0.393 | 0.426 | 0.426 | within 0.05 of the doctor alone (met) |
| reference found | 29 | 0.828 | 0.828 | 0.448 | at least A - 0.03 (met) |
| all | 90 | 0.533 | 0.556 | 0.433 | A +0.08 to +0.20 (+0.022: not met) |

- B against A: +0.022, interval −0.067 to +0.122; better on 5 questions, worse on 4 (rs-dx-07 3→2, rs-dx-09 3→1,
  rs-dx-10 1→0, rs-rk-08 3→2); 13/30 solved in all seeds vs 14/30.
- B against the doctor alone: +0.122, interval −0.000 to +0.267; better on 10, worse on 5.
- Seconds (replay, writer and gate only): median 31 vs 8; expected +5 to +15% writer time. The draft is rewritten in
  full, not edited.
- Supported share not measured (fact right only).

Both per-split expectations are met: the draft-first writer is as good as the doctor alone where the search misses
and as good as the loop where it finds. The overall expectation assumed A at about 0.3 on the missed runs (from
`research-dev`); on these retry traces A is already 0.393, so the gap left to close was only 0.033 and the overall
gain is small. **By the bar written before the replay (+0.08 with the interval excluding 0, at most 2 questions
worse) it is not admitted**: the `/research` writer stays as it is, `run --draft` stays opt-in. The held-out gap to
the doctor alone (−0.078 on `research-cited`) is what the draft-first writer was meant to close; whether that
justifies a held-out row despite the dev bar is the owner's decision, not this replay's.

## Research loop: search retry, dev row, quality (`research-dev-retry`, fully scored 2026-12-03 04:50)
Quality 0.664 vs 0.587 for `research-dev` (+0.077, interval −0.009 to +0.173; better on 12 questions, worse on 11);
expected +0.03 to +0.10: met. With fact right +0.056 and found +0.033 (above), all three are inside the expectation;
only the seconds (+64%) are not. The retry stays in.

## Research loop: planner rule, dev row, quality (`research-dev-planner`, fully scored 2026-12-03 08:00)
Quality 0.685 vs 0.664 for `research-dev-retry` (+0.021, interval −0.081 to +0.131; better on 15 questions, worse on
14). No change to the decision: the rule stays out (fact right −0.011, 4 questions worse, the targeted failure down
by a ninth).

## Research loop: failures on `research-dev-retry` (dev, fully scored, 2026-12-03 08:05)
`failures --label research-dev-retry` (reader notes not judged):

| role | failures | distinct questions | rule bar (3 questions) |
|---|---|---|---|
| planner (reference in no kept source) | 61 | 21 | the rule tried is out; the prompt itself is next |
| writer: reference read, fact omitted | 5 | 2 (rs-tx-03 x3, rs-dx-10 x2) | under |
| writer: unsupported cited sentence | 63 | 25 | over; the judge's reasons need grouping before a rule |
| gate turn 0 (a number not in the cited text) | 28 | 5 (rs-dx-03, rs-dx-05, rs-rk-02, rs-rk-07, rs-rk-08) | over |
| gate stripped | 3 | 1 | under |

On found references the loop loses the fact on 2 questions only (both from the writer leaving out one of several
numbers: a dose range, a sensitivity), so a reader/writer rule for found references does not qualify. Two writer
failures qualify: numbers not in the cited text (5 questions, the writer-numbers rule already in the plan) and
unsupported cited sentences (25 questions, reasons to be grouped first). Each needs its expectation written before a
two-arm replay on these traces.

## Research loop: writer numbers rule, dev replay (expected, written 2026-12-03 before the replay)
Failure (`failures --label research-dev-retry`, gate turn 0): 28 numbers not in the cited text, in 13 runs on 5 dev
questions (rs-dx-03, rs-dx-05, rs-rk-02, rs-rk-07, rs-rk-08). Read from the dev lines only, they are numbers the
writer derived: complements ("sensitivity 75%, meaning 25% are missed", NPV 92.5% as "7.5% still had"), ratios as
percent changes (HR 1.85 as "85% increased risk", RR 1.64 as "64% more likely"), and a percentage from counts.

Candidate `salve/rules-candidates/writer-numbers/writer.md` (one line): give each number as the note states it; no
ratio-to-percent conversion, complements or percentages from counts.

Replay, both arms on the `research-dev-retry` traces with the gate on, same notes and seeds:
- A `research-dev-write` (done: the current writer, empty rules; it reproduces the source row's count exactly: 28
  number failures in 13 runs on 5 questions, 2 runs stripped, 1.20 gate turns);
- B `research-dev-numbers`: `replay --role writer --gate --rules salve/rules-candidates/writer-numbers`.

Expected, B against A:
- number failures at gate turn 0: 28 -> 5-12, runs with one 13 -> 3-7 (some derived numbers will stay);
- gate turns 1.20 -> 1.05-1.12, runs stripped 2 -> 0-2;
- fact right (fact only): −0.02 to +0.02. The gate already rewrites these sentences, and the judge accepts either
  form of a number, so little moves; the risk is a fact the set words as a derived number.

Admitted into `salve/rules/writer.md` by the bar in `salve/AGENTS.md`: the targeted failure at least halves (≤ 14)
and no dev question gets worse on fact right (seed sum). Then held out runs once for this rules-file version.

## Research loop: writer numbers rule, dev replay result (`research-dev-numbers` vs `research-dev-write`, fact right scored 2026-12-03 09:20)

| | A no rule (`research-dev-write`) | B rule (`research-dev-numbers`) | expected B |
|---|---|---|---|
| number failures at gate turn 0 | 28 | 24 | 5-12 |
| runs with one / questions | 13 / 5 | 13 / 5 | 3-7 runs |
| gate turns | 1.20 | 1.16 | 1.05-1.12 |
| runs stripped | 2 | 1 | 0-2 |
| fact right | 0.533 | 0.522 | A ±0.02 |

Fact right B − A −0.011 (interval −0.089 to +0.067; better on 2 questions, rs-rk-06 0 → 2 and rs-rk-07 0 → 1 of 3
seeds; worse on 2, rs-dx-09 3 → 1 and rs-rk-08 3 → 1). Replay 9 s per run (writer and gate only).

The writer keeps deriving the same numbers with the rule in its prompt: "85%" from HR 1.85 and "46%" (rs-rk-08),
"64%" from RR 1.64 (rs-dx-05), "25%" missed from a sensitivity of 75% (rs-dx-03); only 4 of the 28 go. Fact right is
within the expectation. **Out** on both counts of the bar: the failure falls by a seventh, not by half, and 2 dev
questions get worse. `salve/rules/writer.md` stays empty; the candidate stays in `salve/rules-candidates/writer-numbers`
as a record. The gate's rewrite turns remain what handles these numbers.

## Research loop: unsupported cited sentences, the judge's reasons (expected, written 2026-12-03 before the judge run)

`failures` counts 63 answers on `research-dev-retry` with an unsupported cited sentence (25 questions): 98 unsupported
of the 257 cited sentences in those answers (337 cited in all 90). `score` kept only each support verdict, not its
reason, so the grouping needs the judge again: `score --reasons` (`REASONS=1 JUDGE=only` in `research_replay.sh`)
judges the cited sentences of those 63 answers once more and keeps each reason in `reasons.jsonl`; a full `score`
now keeps them in `scores.jsonl` (`support`). Of the 63 answers, 24 have the reference found, 34 the fact right; 11
hold one of the 28 gate turn-0 number failures.

Expected:
- the judge again: 85-110 unsupported of the 257 (temperature 0, but not shown to repeat); at least 50 of the 63
  answers again with an unsupported sentence. A larger drift makes the grouping a sample of the judge's noise, and
  it is reported as such.
- groups, by the share of the unsupported sentences: stronger wording than the source (an overclaim, a hedge
  dropped, a population widened) 35-55%, as in the `research-base` gate replay; the model's own knowledge cited to
  a source that doesn't cover it 15-30%; a number derived or not in the source 10-25% (at most the 28 the gate
  saw); the wrong `[n]` (the claim is in another note) 5-15%; judge errors (the source does say it) at most 10%.
- a writer rule is drafted only for a group on at least 3 dev questions that one writer instruction can target and
  the gate can't see (so not the numbers, whose rule is out); the largest such group is likely the overclaim. Its
  two-arm replay gets its own expectation first.

## Research loop: the planner prompt, dev search-only check (expected, written 2026-12-03 before the runs)

The planner-concepts rule (appended to the prompt) is out: runs without the reference kept 61 -> 54 on
`research-dev-retry`, fact right -0.011. It asked for 2-4 core concepts and no outcome words while the prompt itself
still asks for "the condition, the outcome". The candidate `salve/rules-candidates/planner-prompt/plan_prompt.txt`
replaces that line: 2-4 terms, the condition, the test or treatment, the population only when the question turns
on it, no outcome or measure words, "adverse effects" in the harms query; the kinds and drugs are unchanged.

Reference found depends only on the planner and the search, so the first check stops each run after the search
(`SEARCH_ONLY=1`, ~30 s a run instead of ~240): both arms on the same day, dev, 3 seeds, one after the other on
GPU 3: A `research-dev-plan-a` with the current prompt, B `research-dev-plan-b` with the candidate
(`PLAN_PROMPT=`). Expected:
- A: reference found 0.30-0.36 and 57-63 runs without the reference kept (as `research-dev-retry`; Europe PMC's
  state moves it by a few runs).
- B: found +0.06 to +0.14 over A (the rule gave +0.078 with the old line still in the prompt); runs without the
  reference 42-52; questions with the reference in no seed from A's count down by 2-5; at most 1 question found in
  A's 3 seeds and in none of B's.
- the bar (the same as for a rule): the targeted failure at least halves, no question lost. B is unlikely to halve
  it (expected a fifth to a third), so it is most likely out at this check, and the full row (fact right, ~4 h of
  doctor time and ~5 h of judge) is run only if it passes. If it is out, what's left on the planner side is that
  39/81 dev paper runs have the reference in no query's top 100: a search problem as much as a wording one.

## Research loop: unsupported cited sentences, result (`research-dev-retry` rejudged with reasons, 2026-12-03 12:50)

The judge again: **98 unsupported of 257** cited sentences (expected 85-110), the same total as the first scoring;
all 63 answers again hold one (expected ≥ 50), on 25 questions. The grouping is not a sample of judge drift.

Groups (the `researcher` agent read every reason and checked ~55 of the 98 against the trace's notes; the rest from
the reason alone, ±5):

| group | sentences | share | questions | expected share |
|---|---|---|---|---|
| overclaim | 39 | 40% | 17 | 35-55% |
| own knowledge cited | 11 | 11% | 5 | 15-30% |
| number derived / not in source | 2 | 2% | 1 | 10-25% |
| wrong `[n]` | 0 | 0% | 0 | 5-15% |
| judge error (the note says it) | 36 | 37% | 14 | ≤ 10% |
| other (list item left out, wrong count noun, the user's details applied) | 10 | 10% | 4 | – |

- Overclaim as expected, mostly not a stronger verb but a figure moved to the wrong group: a number kept but
  attached to another subgroup, definition, study or population (~27: "43.8% sensitivity" of the AND definition
  given for the test, a men-only rate ratio for everyone, hypertensive disorders of pregnancy as "pre-eclampsia");
  superlatives and verbs (~8: "highest", "superior to both", "did not increase" for "did not reduce").
- Numbers 2, not 10-25: the gate's rewrite turns already strip derived numbers before scoring (the 28 gate turn-0
  failures are fixed or dropped), so few reach the judge.
- **Judge errors 37%, far above ≤ 10%.** The support judge sees each cited source's text cut at 6000 characters
  (`judge_support`), and no metadata. 58 of the 98 unsupported sentences cite a source longer than that, against 45
  of the 159 supported ones (59% vs 28%); ~16 of the 36 are the year, study type or population, which the writer
  takes from the note's metadata, ~20 a fact the note's quote holds. The quality column (cited sentences supported)
  so far undercounts by roughly a third of its failures, alike in every row, so the paired comparisons stand but
  the absolute level does not.
- A writer rule qualifies on the bar's first part (overclaim: 17 questions, one instruction can target it, the gate
  checks numbers, not which group a number belongs to): "keep each figure with the population, comparator and
  definition the note gives it". Its effect is measured by the support judge, so the judge comes first: the support
  judge gets the source text uncut (or the reader's span) and the note's year and type, rescored on
  `research-dev-retry` with its own expectation; then the overclaim rule's two-arm replay.

## Research loop: the support judge, uncut source and its metadata (expected, written 2026-12-03 before the rescore)

37% of the unsupported cited sentences on `research-dev-retry` were judge errors (section above): the support judge
saw each cited source cut at 6000 characters and no metadata, while the writer's notes come from up to 12000
characters (what the reader read) and the search hit's title, year and publication type. The change: the support
judge in `score` gets each cited source's whole read text and, above it, the hit's title, year and publication types
(source-side only, not the reader's study type, n or population, so a reader error still counts against the
answer). The gate and reviewer checks (`gate_support.jsonl`) keep the old prompt for now; their caches hold old
verdicts.

Rescore on the same answers: label `research-dev-retry-sj` with the traces of `research-dev-retry` and its fact
verdicts (`facts.jsonl`), so only the support verdicts are new; `report --label research-dev-retry-sj --base
research-dev-retry`. Expected:
- unsupported 98 → 65-80 of the 337 cited sentences (most of the ~16 metadata and ~20 note-quote judge errors flip;
  some of those quotes lie in the cut part, some the judge still misses); 0-5 of the 239 supported turn unsupported.
- the overclaim group stays: at least 33 of its 39 still unsupported.
- quality 0.664 → +0.05 to +0.10 (paired, interval above 0); fact right and found unchanged (same verdicts).
- the bar for the new judge: judge errors among the unsupported ≤ 10%, checked by the `researcher` agent on all
  of them against the notes and source text, as before. If it holds, every row's quality is rescored with it before
  the overclaim writer rule's replay (fact right does not change).
- time: longer prompts on a one-request judge, ~1-1.3 calls/min: ~4-5 h for 337 sentences.

## Research loop: the planner prompt, dev search-only result (`research-dev-plan-a` / `-plan-b`, 2026-12-03 13:20)

| | A current prompt | B candidate | expected |
|---|---|---|---|
| reference found | 0.322 (29/90) | 0.367 (33/90) | A 0.30-0.36; B +0.06 to +0.14 |
| runs without the reference | 61 | 57 | A 57-63; B 42-52 |
| questions with it in no seed | 20 | 19 | B 2-5 fewer |
| questions lost (A 3/3, B 0/3) | – | 3 (rs-dx-02, rs-dx-06, rs-dx-10) | ≤ 1 |
| failed runs | 0 | 0 | |

A as expected. B +0.044, below the range; the failure falls 61 → 57, not by half, and 3 questions are lost:
**out**, the full row is not run. `salve/rules-candidates/planner-prompt/` stays as a record.

The change is not noise around zero but two effects by kind that cancel: found per kind A → B diagnosis 15 → 9,
risk 2 → 9, treatment 12 → 15 (of 30 each). Gained: rs-dx-01, rs-rk-01, rs-rk-10, rs-tx-04 0 → 3 of 3, rs-rk-04 2 → 3;
the shorter queries without "prognosis outcomes", "survival benefit", "efficacy" find the paper. Lost: the three
diagnosis questions whose reference is a diagnostic-accuracy review, where B dropped "diagnostic accuracy" and
"meta-analysis" ("Helicobacter pylori urea breath test stool antigen serology diagnostic accuracy" → "... stool
antigen"). The ban on measure words helps prognosis and treatment questions and hurts diagnosis ones. A candidate
that keeps "diagnostic accuracy" (and "systematic review meta-analysis" in the review query) for test questions
would, if the two effects add, reach ~0.43 (dx 15, rk 9, tx 15): +0.11, failure 61 → ~51, still short of halving
it. It needs its own expectation and search-only check; the 39/81 paper runs with the reference in no query's top
100 remain a search limit no planner wording has moved by more than a few runs.

## Research loop: the support judge, uncut source and its metadata, result (`research-dev-retry-sj`, 2026-12-03 16:40)

| | old judge (`research-dev-retry`) | new judge (`research-dev-retry-sj`) | expected |
|---|---|---|---|
| unsupported of 337 cited | 98 | 75 | 65-80 |
| unsupported → supported / supported → unsupported | – | 33 / 10 | – / 0-5 |
| quality | 0.664 | 0.753 | +0.05 to +0.10 |
| fact right, found | 0.522, 0.322 | 0.522, 0.322 | unchanged |
| judge errors among the unsupported | 36 of 98 (37%) | **31 of 75 (41%)**; 22 (29%) without 9 borderline | ≤ 10% |

Quality +0.089 (interval +0.036 to +0.149; better on 14 questions, worse on 3). The judge died once mid-run (the
llm_coder judge service restarted at 14:23); the score resumed from 33 answers after the restart.

The `researcher` agent checked all 75 against the note's text and the hit's metadata (the two 12000-character papers
by term search, not read whole), the 10 supported → unsupported flips, and 10 of the 33 other flips:
- the 33 that became supported are mostly right (9 of 10 sampled: the year from the hit, text past 6000 characters);
- the 10 that became unsupported are mostly wrong (9 of 10: the population or the figure is in the text);
- the 75: overclaim 31 (9 questions; a figure moved to another subgroup, definition or population, as before), judge
  error 31 (14 questions), other 9 (a narrative review called a systematic review, a sentence-split fragment, the
  user's case applied), own knowledge 4, numbers 0, wrong `[n]` 0;
- the judge disagrees with itself across seeds on the same sentence and source (the German microsimulation; "90%
  sensitivity, a negative does not rule out").

The count and quality moved as expected, the bar did not: **the judge with the whole text is still wrong on 3-4 of
10 sentences it marks unsupported**, so the missing text explained the false "no"s it fixed but not the judge's own
misreadings, which it now makes on longer inputs as well. The change stays (it fixes 33 and the paired comparison
improves), but quality numbers remain a noisy measure; its absolute level is ~0.85 by the agent's reading (75 − 31
real failures of 337, per sentence), not 0.75. A writer rule aimed at the 31 real overclaims (~9% of cited sentences)
cannot be told from this judge's noise on 90 answers. Before the overclaim rule is scored: a better support judge
(thinking on, or a sentence-and-quote prompt), checked against these hand-checked labels first: `eval/results/research/research-dev-retry-sj/support_labels.jsonl`
(85 sentences: the 75 unsupported, which include the 10 reverse flips, and 10 sampled other flips; `label`,
`group`, `borderline`, `checked`; local, results are not in git). Rows are not rescored with this judge.

## Research loop: writer overclaim rule, dev replay (expected, written 2026-12-03 before the replay)

The largest real group of unsupported cited sentences on `research-dev-retry` is the overclaim: 31 of 337 cited
sentences on 9 dev questions by the hand check (section above), mostly a figure attached to another subgroup,
definition, population or study. The gate checks that a number is in the source, not which group it belongs to.
Candidate `salve/rules-candidates/writer-overclaim/writer.md` (one line): keep each number and finding with the
population, subgroup, comparator and definition the note gives it, use the note's verb and hedge, no "highest",
"superior", "confirms", "proves" unless the note says so.

Replay on the `research-dev-retry` traces with the gate on, same notes and seeds: A `research-dev-write` (done, the
current writer), B `research-dev-overclaim` (`--rules salve/rules-candidates/writer-overclaim`). The replay runs now
with `JUDGE=later`; the support scoring waits for a judge that passes its bar (the current one is wrong on ~4 of 10
sentences it marks unsupported). Fact right is scored with the current judge (fact verdicts are not in question).

Expected, B against A:
- real overclaims (counted on both arms' unsupported sentences by the better judge, or the hand check): A 25-35 on
  8-10 questions; B 15-25. Writer rules have moved the doctor little so far (numbers 28 -> 24), so halving is
  unlikely.
- fact right −0.02 to +0.02; gate turns and stripped runs within ±0.05 / ±1.
- bar (as for every rule): overclaims at least halve and no dev question worse on fact right (seed sum). Most likely
  out; then the writer side stops getting rules and the work goes to retrieval.

Replay done 2026-12-03 17:10 on GPU 3 (B; A is the earlier GPU 3 replay): 90/90 each, 0 errors; gate turns per answer
1.14 → 1.12, answers still stripped 2 → 1, within the expected ±0.05 / ±1. Fact right and overclaims pending.

## Research loop: a better support judge, checked on the hand labels (expected, written 2026-12-03 before the check)

The current support judge (`base`: one-line verdict, thinking off, temperature 0) is wrong on 31 of the 75 sentences
it marks unsupported on `research-dev-retry-sj` (41%), so it cannot score the overclaim rule. Two candidates, both on
the same deepseek-v4.1-flash, in `SUPPORT_JUDGES` (`eval/research_eval.py`):
- `quote`: the sentence split into claims, for each the shortest verbatim passage of the source that states it or
  "", then the verdict (`yes` only when every claim has a quote); the quotes are checked against the text
  deterministically (reported, they do not change the verdict). Thinking off, temperature 0.
- `think`: the current prompt with thinking on (`chat_template_kwargs.thinking`, temperature 1.0 as in llm_coder's
  thinking check, up to 16000 tokens).

Check: `support-check --label research-dev-retry-sj` (`scripts/research_support_check.sh`), all three judges on the
85 labelled sentences of `support_labels.jsonl` (45 unsupported: 31 overclaim, 10 other, 4 own knowledge; 40
supported: 31 the judge called unsupported, 9 sampled flips; 11 borderline). The sentence and its cited texts come
from the stored trace, as in `score`. `base` runs again because the judge is not stable across calls.

Expected:
- `base`: "no" on 70-80; wrong among them 35-45%; finds 42-45 of the 45 unsupported.
- `quote`: wrong among its "no" 15-30%; finds 36-42 of 45; quotes not in the text ≤ 10% of its quotes; ~20-40 s
  a sentence.
- `think`: wrong 10-25%; finds 37-43 of 45; 1-3 min a sentence, so ~2-4 h for the 85 with the overclaim fact scoring
  sharing the judge.
- the bar: wrong among "no" ≤ 10% (≤ 15% without the borderline ones) and at least 38 of the 45 found. Most likely
  neither meets it; if one comes within 5 points, the next candidate is the two together (`quote` with thinking).
  The judge that passes scores the two overclaim arms (`research-dev-write`, `research-dev-overclaim`); its "no"s
  outside these 85 are unchecked by this test, so 20 of its new "no"s on that scoring are checked by hand.
- Limits: the labels are an agent's reading (11 borderline), and the 85 are sentences some judge already called
  unsupported, so this measures how often a "no" is wrong, not how many unsupported sentences a judge misses
  elsewhere.

First judge done (`base`, 2026-12-03 19:05): 74 "no" of 85, 31 wrong by the labels (42%; 28% without the borderline
ones), 43 of 45 unsupported found: as expected, bar not met. `quote` at 21/85 (19:08): 2 of 14 "no" wrong (14%),
12 of 15 unsupported found. The result section follows when all three judges are done.

## Research loop: kind-aware planner prompt, dev search-only check (expected, written 2026-12-03 before the run)

The planner-prompt candidate B (2-4 terms, no outcome or measure words) moved reference found by kind: diagnosis
15 → 9, risk 2 → 9, treatment 12 → 15 of 30 (A → B). The three diagnosis questions it lost have a
diagnostic-accuracy review as reference and B's queries lost "diagnostic accuracy" / "meta-analysis". Candidate C
`salve/rules-candidates/planner-prompt-kind/plan_prompt.txt` is B plus one sentence: only when the question asks how
well a test or exam finds a condition, the main query adds "diagnostic accuracy" and the review query
"systematic review meta-analysis" ("accuracy" leaves B's banned list).

Run: `research-dev-plan-c`, dev, 3 seeds, `SEARCH_ONLY=1`, GPU 3, after the overclaim replay; against A
`research-dev-plan-a` (run 2026-12-03, Europe PMC's state may have moved a few runs since). Expected:
- found per kind: diagnosis 12-15, risk 7-9, treatment 13-15; overall 0.36-0.43 (A 0.322): +0.04 to +0.11.
- runs without the reference 51-57 (A 61); questions lost (A 3/3, C 0/3) ≤ 1; questions with the reference in no
  seed 16-19 (A 20).
- the bar (as for a rule: the failure at least halves, no question lost) is not met even at the top of the range;
  the check tells whether the two effects add. If C reaches ≥ +0.08 with no question lost, its full dev row (fact
  right) is worth the doctor's ~4 h; otherwise the planner work stops at wording and the search itself (top-100
  misses on 39/81 paper runs) is next.

## Research loop: writer overclaim rule, dev replay result (`research-dev-overclaim` vs `research-dev-write`, fact right scored 2026-12-03 18:35)

| | A `research-dev-write` | B `research-dev-overclaim` | expected |
|---|---|---|---|
| fact right | 0.533 (0.533, 0.533, 0.533) | 0.533 (0.567, 0.500, 0.533) | B − A −0.02 to +0.02 |
| paired difference | – | ±0.000 (interval −0.067 to +0.067); better on 2, worse on 2 | |
| solved in all seeds | 14/30 | 12/30 | |
| gate turns per answer, answers stripped | 1.14, 2 | 1.12, 1 | ±0.05, ±1 |

Better: rs-dx-05 1 → 2 of 3 seeds, rs-rk-06 0 → 2. Worse: rs-dx-09 3 → 1, rs-rk-08 3 → 2. Both arms replay the same
notes on GPU 3. Fact right and the gate are as expected; the bar's second half (no dev question worse) already fails,
so the rule is **out** whatever its overclaim count: the count is not needed for this decision and is not run.
`salve/rules-candidates/writer-overclaim/` stays as a record. With numbers and overclaim both out, the writer side
gets no more rules (as the expectation said); the work goes to retrieval (planner C, then the search itself). The
support-judge check goes on, since every quality number depends on that judge.

## Research loop: kind-aware planner prompt, dev search-only result (`research-dev-plan-c`, 2026-12-03 19:00)

| | A current prompt | B (out) | C kind-aware | expected for C |
|---|---|---|---|---|
| reference found | 0.322 (29/90) | 0.367 (33) | **0.400 (36)** | 0.36-0.43 |
| diagnosis / risk / treatment (of 30) | 15 / 2 / 12 | 9 / 9 / 15 | 15 / 9 / 12 | 12-15 / 7-9 / 13-15 |
| runs without the reference | 61 | 57 | 54 | 51-57 |
| questions with it in no seed | 20 | 19 | 18 | 16-19 |
| questions lost (A 3/3, C 0/3) | – | 3 | **2** (rs-dx-10, rs-tx-08) | ≤ 1 |
| errors, runs with a failed query | 0, 0 | 0, 0 | 0, 2 | |

A, B and C ran on different hours of the same day (Europe PMC drops connections today; the retries covered all but 2
runs, which still found results for their other queries).

Found, runs without the reference and questions in no seed are in range; treatment is below (12, not 13-15) and 2
questions are lost, so by its own condition (≥ +0.08 and no question lost) C does **not** get its full row, and the
halving bar (61 → ≤ 30) is far off: **out**. The two effects did add for diagnosis and risk: diagnosis is back to
A's 15, risk keeps B's 9. Gained in all 3 seeds: rs-dx-01, rs-rk-01, rs-rk-10, rs-tx-04 (0 → 3), rs-rk-04 (2 → 3).

Why the two are lost (seed 0 queries):
- rs-dx-10 ("can an ultrasound of the temple arteries replace the biopsy?"): the planner did not read it as a
  test-accuracy question, so "diagnostic accuracy" was dropped ("giant cell arteritis temporal artery ultrasound
  biopsy"); A had it.
- rs-tx-08 ("I'm 72 with no heart disease ... aspirin"): C dropped "elderly", which A kept; the population was what
  the question turned on, and the reference is the trial in the elderly.

Both are the model applying a conditional instruction to the wrong question: the planner's wording is near what it
can do. Gains of +0.04 to +0.08 come with 2-3 lost questions in each candidate. With planner wording now tried three
times (rule, B, C), the next retrieval step is the search side (more hits per query, or a second ranking pass), not
another prompt. `salve/rules-candidates/planner-prompt-kind/` stays as a record.

## Research loop: search side, one citation hop for the references no query finds (expected, written 2026-12-03 before the replay)

The search replay on `research-dev` (section "search pool and cut, dev replay") found the reference paper in no
query's top 100 on 39/81 dev paper runs, and showed where it is found at all, it is at rank 0-3 (pages of 25 add
nothing, 100 add 6 runs at ranks no cut keeps; the word rerank lost 6 questions). So the two search-side changes
named in the handoff cannot reach these 39 runs: more hits per query adds at most the 6 runs of ranks 25-99, and a
second ranking pass only reorders hits that are already fetched. Their ceiling is known without a run; neither is
replayed.

What can reach them is a source the queries do not return. Candidate: one citation hop from what the search already
keeps. The loop's sources are mostly highly cited reviews and trials (the citation-sorted twins), and the reference
of a dev question is usually a landmark trial, cohort or accuracy study such reviews cite. For each run, take its 8
kept paper hits; for each, its reference list (Europe PMC `/{source}/{id}/references`, up to 100) and the papers
citing it (`/{source}/{id}/citations`, top 25, citation count); count per candidate paper how many of the kept hits
link to it; rank by that count, ties by citation count. Same host (`www.ebi.ac.uk`), no model, no judge.

Replay: a `retrieval` variant on the stored queries of `research-dev-retry` (the loop as it is), dev paper runs only,
the links cached next to `retrieval.jsonl`. Measured, against the loop (8 kept):
1. ceiling: the reference anywhere in the hop's pool, on the 39 runs it is in no query's top 100, and overall;
2. cut: the top 2 of the hop added to the 8 kept (10 sources, +25% reader calls), reference kept per run and question.

Expected:
- ceiling: the reference in the hop's pool on 12-22 of the 39 runs (mostly via reference lists; citations add 0-3);
  overall pool 50-60/81 (now 42/81 in the top 100).
- cut (top 2 added): reference kept on +6 to +14 runs over the loop on 3-6 dev questions, none lost (the 8 kept stay
  as they are, so a loss can come only from a changed search between days).
- links fetched: ~8 x 2 calls a run, 90 runs, ~1,400 calls with the cache, under an hour at the retry's pace;
  reference lists missing for 20-40% of kept hits (Europe PMC has them only where it has the full text or Crossref
  deposited them).
- the bar, as for the search changes before: a gain on at least 3 dev questions and none lost; then a full dev row
  (fact right, the doctor's ~4 h) with the hop in the loop, before any held-out row. If the ceiling is under 8 of
  the 39, the hop is out and the planner's queries stay the limit.
- Limits: the reference set was picked from known papers, which favours well-cited ones that a hop reaches more
  easily than a real question's best source would be; the replay uses the stored queries, so it measures the hop,
  not a planner that knows about it.

## Research loop: search side, more hits per query, dev replay (expected, written 2026-12-03 before the replay)

The owner asked for "more hits per query" to be measured rather than bounded from the 2026-12-01 replay (on
`research-dev`, before the Europe PMC retry). Replay: `research_eval.py retrieval --label research-dev-retry` (the
loop as it is, 90 dev runs; paper runs only), each stored query fetched once with 100 hits in its own sort, smaller
pages are its top k. Added to the earlier variants: the pool at top 10 and 50, and the cut with 25 hits per query,
8 or 12 kept.

Expected (81 paper runs on 27 questions, if the retry run's queries match `research-dev`'s in kind):
- pool, reference in the top k of any query: top 5 34-38, top 10 35-39, top 25 35-40, top 50 37-42, top 100 40-45;
  the runs with it in no query's top 100 36-41 (was 39).
- cut: 25 per query with 8 kept the same as the loop ±1 run (the round robin fills 8 slots from ranks 0-1 of the
  ~10 queries, so ranks 5-24 are never reached); 25 per query with 12 kept the same as 5 per query with 12 kept
  ±1 (28-33 runs; ranks 0-1 fill 12 slots too).
- So more hits per query alone gains nothing at any cut the reader can afford; the extra 4-6 runs in the top 100
  are at ranks 25-99. If the top-50/100 pool gains ≥ 3 questions over the top 5, the next step is a cut that reaches
  them (a rerank of the deep pages only), with its own expectation; otherwise more hits is out and the citation hop
  (previous section) is the search-side candidate.

## Research loop: search side, more hits per query, dev replay result (`research-dev-retry`, 2026-12-03 19:30)

`python eval/research_eval.py retrieval --label research-dev-retry` (in the session shell, Europe PMC only),
`work/retrieval-research-dev-retry.txt`; 278 distinct queries (the same as `research-dev`'s), 81 runs on 27 dev paper
questions. Against the loop (5 per query, 8 kept: 21/81 runs, 7/27 questions):

| search | runs with the reference | questions | gained | expected |
|---|---|---|---|---|
| pool: top 5 of any query | 36/81 | 12/27 | 5 | 34-38 |
| pool: top 10 | 36/81 | 12/27 | 5 | 35-39 |
| pool: top 25 | 36/81 | 12/27 | 5 | 35-40 |
| pool: top 50 | 39/81 | 13/27 | 6 (+ rs-tx-09) | 37-42 |
| pool: top 100 | 42/81 | 14/27 | 7 (+ rs-rk-08) | 40-45 |
| 25 per query, 8 kept | 21/81 | 7/27 | 0 | loop ±1 |
| 25 per query, 12 kept | 30/81 | 10/27 | 3 | = 12 kept ±1 (30) |

Everything is as expected and the same as on `research-dev` (12-01): no run has the reference at ranks 5-24, so pages
of 10 or 25 add nothing at any cut, and the round robin fills 8 or 12 slots from ranks 0-1 either way. The deep pages
(ranks 25-99) add 2 questions over the top 5 (rs-tx-09 at 26-50, rs-rk-08 at 51-100), under the bar of 3, so no cut
that reaches them is worth building: **more hits per query is out**. The reference is in no query's top 100 on 39/81
runs (13/27 questions), unchanged; the citation hop (expectation above) is the remaining search-side candidate. The
12-kept cut stays the one dev pass (+3 questions, none lost), still waiting for its held-out row.

## Research loop: search side, one citation hop, dev replay result (`research-dev-retry`, 2026-12-03 19:55)

`python eval/research_eval.py retrieval --label research-dev-retry` again with the hop variant (session shell),
`work/retrieval-hop-research-dev-retry.txt`; links of the 197 distinct papers the loop keeps on the 81 dev paper runs
(`links.jsonl`: 22 without a reference list, 97 without citing papers in Europe PMC), no failures after the retries.

| | result | expected |
|---|---|---|
| reference in the hop's pool, of the 39 runs no query's top 100 has | **27** (9 of 13 questions) | 12-22 |
| pool: top 100 of any query or the hop | **69/81** runs, 23/27 questions (top 100 alone 42, 14) | 50-60 |
| reached via | reference lists 27, citing papers 0 | mostly reference lists |
| loop + top 2 of the hop (10 kept) | 24/81 runs (+3), 8/27 questions: **+1** (rs-dx-01), none lost | +6 to +14 runs on 3-6 questions |
| hop pool per run (median) | 361 papers | |

The hop reaches far more than expected: the reference is in a kept paper's reference list on 27 of the 39 runs the
search cannot reach, so the 8 kept sources do point at it. The cut does not: ranked by how many kept papers cite a
candidate, the reference is at rank 0 on one question, 5 on one, 24 on one and 134-455 on the other six (each run's 3
seeds keep the same sources). Most references are cited by one kept paper, among ~360 candidates of which dozens are
cited by two or more. Top 2 gains 1 question, top 10 would gain 2; the bar is 3: **out as a cut**, by its own rule.

So the sources the loop keeps carry the reference in their bibliographies, but link counts cannot pick it out. A
candidate that could is ranking the hop's pool against the question (the reference lists carry titles), but the
word rerank already failed on query hits (6 questions lost), and the planner model judging ~360 titles a question is
a reader-sized cost. Either needs its own expectation; neither is written yet.

## Research loop: the citation-hop pool picked by the planner model, dev replay (expected, written 2026-12-03 before the replay)

The hop's pool holds the reference on 27 of the 39 runs no query finds (9 of 13 questions), but link counts rank it
at 0 / 5 / 24 / 134-455 of ~360 (previous section). Candidate, agreed with the owner: the doctor model (the planner's
model, Reasoning-Medical-27B, temperature 0, the run's seed) reads the question and the hop's titles (with year) and
picks the papers most likely to state the answer; the top 2 go to the reader after the 8 kept (10 sources, as in the
hop cut). ~360 titles do not fit one prompt next to the question at 16k context, so it picks in rounds: chunks of
120 titles in the hop's order, up to 2 picks each, then one call picks 2 among the chunk picks (~4-5 calls a run).

Replay: `research_eval.py hop-pick --label research-dev-retry` on the stored kept sources and `links.jsonl` (titles
added to it), 81 dev paper runs, the model served on GPU 3 (`HOP_PICK=1 scripts/research_eval.sh`). No new search,
no judge. Against the loop (21/81 runs, 7/27 questions) and the link-count cut (24/81, 8/27):

Expected:
- reference picked on 3-6 of the 9 reachable questions (9-18 runs): the references are landmark trials and accuracy
  studies whose titles name the question's comparison, but each pool has dozens of on-topic titles;
- with the loop: 30-39/81 runs, 10-13/27 questions; none lost (the 8 kept stay);
- picks that are not valid numbers or returned no JSON ≤ 2% of calls; ~1 h on GPU 3 (~400 calls of 3-5k tokens).
- the bar, as for every search change: ≥ 3 dev questions gained, none lost; then a full dev row (fact right) with
  the hop and the pick in the loop (+1 Europe PMC call per kept paper and ~5 model calls a question), before any
  held-out row. Under 3: the hop is out and the planner's queries stay the limit.
- Limits: the reference set favours well-cited papers, which the hop reaches more easily than a real question's best
  source; 3 seeds see the same kept sources, so seeds differ only through the model's seed at temperature 0.

## Research loop: the citation-hop pool picked by the planner model, dev replay result (`research-hoppick`, 2026-12-03 21:10)

`devbox serve research-hoppick --llm local -- env SERVE_DEV=CUDA2 LABEL=research-dev-retry HOP_PICK=1 SPLIT=dev
scripts/research_eval.sh` (`research_eval.py hop-pick`; GPU 2, GPU 3 was taken by another flow), 81 dev paper runs,
`hop_pick.jsonl`; 0 errors or bad picks, 12 s a run (~5 calls), 16 min in all (expected ~1 h). Titles were added by
re-fetching `links.jsonl`; the retrieval table came out identical to the run before.

| search | runs with the reference | questions | gained | expected |
|---|---|---|---|---|
| loop (8 kept) | 21/81 | 7/27 | | |
| loop + top 2 of the hop by links | 24/81 | 8/27 | 1 | |
| **loop + the doctor's 2 picks from the hop** | **45/81** | **15/27** | **8**, none lost | 30-39 runs, 10-13 questions |
| pool: the hop (ceiling) | 57/81 | 19/27 | 12 | |

Gained: rs-dx-01, rs-dx-07, rs-rk-01, rs-rk-07, rs-rk-10, rs-tx-05 (6 of the 9 questions only the hop reaches; top
of the expected 3-6) and rs-rk-03, rs-tx-04 (in a query's top 100, dropped by the cut). Where the link count ranked
the reference at 3-292, the doctor puts it first on 5 questions and second on 3. The 3 seeds pick the same papers
on every question (temperature 0, same sources), so the 45 runs are 15 questions x 3.

Above the expected range, and it **passes the dev bar** (≥ 3 gained, none lost). Caveat, stated in the expectation:
the references are well-cited papers the doctor may know by title, so a real question's best source may be picked
less often; the held-out row is the check on that. Next: the hop and the pick in the loop (`salve/research.py`: +1
Europe PMC call per kept paper, ~5 model calls a question, 10 sources to the reader) and a full dev row (fact right,
against `research-dev-retry`), with its own expectation, before any held-out row.

## Research loop: the citation hop in the loop, full dev row (expected, written 2026-12-03 before the run)

`Research(hop=True)` (`HOP=1`): after the merge, the reference lists and most cited citing papers of the 8 kept
papers (Europe PMC), ranked by links, the doctor picks 2 titles in rounds of 120 (`pick`), and the 2 papers are
fetched (`EXT_ID:<pmid>`) and go to the reader after the 8 (10 sources). Everything else as `research-dev-retry`
(gate on, the current writer and rules). Run: `devbox serve research-dev-hop --llm local -- env SERVE_DEV=CUDA2 PORT=8098 LABEL=research-dev-hop SPLIT=dev
GATE=1 HOP=1 BASE=research-dev-retry scripts/research_eval.sh` (started ~21:48), 3 seeds, judge after the traces;
against `research-dev-retry` (found 0.322, fact right 0.522: 0.828 on the 29 runs where the reference is kept, 0.377
on the 61 where it is not; 240 s a run).

Expected:
- found: the replay gives 45/81 paper runs, and the 3 openFDA questions keep theirs (8/9), so 0.50-0.60 (53/90 = 0.59
  if the planner's queries come back the same; Europe PMC drift and picked papers without abstract cost a few).
- fact right 0.56-0.64 (+0.04 to +0.12): the ~20-25 newly found runs move from ~0.38 towards 0.7-0.8, less than the
  0.83 of runs found by a query, since the added papers come last among 10 and the writer may not lean on them.
- questions worse in fact right (paired, of 30): ≤ 2, from the extra notes crowding the writer.
- seconds a run 270-330 (+12-35%): ~5 pick calls (~12 s), ~8 link fetches, 2 more reads.
- hop failures (link or paper fetch failed) on ≤ 5 runs; the planner's output and the 8 kept are unchanged by the hop.
- quality (base support judge, known to call 42% of its "no"s wrongly) reported, not decided on.
- the bar: fact right ≥ +0.05 with the paired interval above 0 and no more than 2 questions worse; then a held-out row
  against `research-cited` (the stop criterion: the loop must beat the doctor alone, 0.517, on held out). Under it:
  the hop stays an opt-in switch and the gap is in the writer, not the search.

## Research loop: a better support judge, checked on the hand labels, result (`research-sjcheck`, 2026-12-03 21:28)

`devbox serve research-sjcheck --llm local -- env LABEL=research-dev-retry-sj VARIANTS=base,quote,think
scripts/research_support_check.sh` (17:22-21:28), deepseek-v4.1-flash, 85 labelled sentences (45 unsupported, 40
supported, 11 borderline), 0 errors.

| judge | "no" | wrong among "no" | without borderline | unsupported found | quotes not in the text | expected wrong |
|---|---|---|---|---|---|---|
| `base` | 74 | 31 (42%) | 21 (28%) | 43/45 | – | 35-45% |
| `quote` | 48 | 11 (23%) | 6 (12%) | 37/45 | 5 | 15-30% |
| `think` | 57 | 15 (26%) | 10 (18%) | 42/45 | 0 | 10-25% |

`base` and `quote` are in their ranges, `think` just above; **none meets the bar** (≤ 10% wrong, ≤ 15% without the
borderline ones, ≥ 38 found). `quote` comes closest on the strict share (12%, within the bar) but finds 37, one under,
and is 23% wrong overall; `think` finds almost everything but says "no" to supported sentences as often as `quote`.
Thinking took ~1 min a sentence, faster than the 1-3 min expected. `quote` with thinking (the expectation's next
candidate, since `quote` came within 5 points on the strict share) follows.

Computed after the results, so a lead and not a pass: counting a sentence unsupported only when all three judges say
"no" gives 39 "no", 4 wrong (10%; 2 strict, 5%), but 35/45 found; `quote` and `think` together 41 "no", 15% (10%),
35/45. The 4 sentences all three call unsupported against the labels include 2 borderline ones, so part of the
remaining error may be in the labels. Any agreement rule needs labels it was not chosen on.

Nothing is rescored: `base` stays the scoring judge and quality numbers keep the caveat (42% of its "no"s wrong).

## Research loop: support judge `quote` with thinking, on the hand labels (expected, written 2026-12-03 before the check)

`quote-think` in `SUPPORT_JUDGES`: the `quote` prompt (claims, each with the shortest verbatim passage or "", then
the verdict) with thinking on as in `think` (temperature 1.0, up to 16000 tokens). Same 85 labels, same check:
`devbox serve research-sjcheck2 --llm local -- env LABEL=research-dev-retry-sj VARIANTS=quote-think
scripts/research_support_check.sh`.

Expected:
- "no" on 45-55; wrong among them 13-22% (12-25% for `quote` and `think` alone; thinking may stop `quote` from
  dropping claims it cannot quote at once, which is where its wrong "no"s came from); without borderline 7-13%;
  found 38-42 of 45; quotes not in the text ≤ 5; ~1-1.5 min a sentence, ~1.5-2 h.
- the bar as before (≤ 10%, ≤ 15% strict, ≥ 38 found). Most likely it is not met on the overall share: all three
  judges sit at 23-42%, and part of that may be label noise (11 borderline). If it is not met, the support judge
  work stops here: new labels (a second labeller on the same 85 and 40 fresh sentences) before any other prompt,
  so that an agreement rule can be checked on sentences it was not chosen on.

## Research loop: deepseek as the reader, dev replay (expected, written 2026-12-03 before the replay)

Owner's idea (Telegram 2026-12-03 22:00): a stronger model reads the papers into findings, the doctor still plans,
writes and checks. The owner OK'd deepseek-v4.1-flash (local, the judge's server in llm_coder) for the reader role in
this experiment; the "local med panel models only" rule stands for everything else until a result says otherwise.
`Research(reader=Member)`, `--reader-url`, replay arm `LABEL@READER_ID` in `scripts/research_replay.sh`.

Replay of the reader (and, after it, the writer and gate as they are) on the stored hits and texts of
`research-dev-retry` (90 dev runs, 7.8 notes a run, no new searches); base `research-dev-write` (the writer replayed
on the same stored notes with the same rules and gate: fact right 0.533), so the arms differ only by who wrote the
notes. Run (after `research-sjcheck2` ends, so the judge is free; GPU 3):
`devbox serve research-readds --llm local -- env SERVE_DEV=CUDA3 SOURCE=research-dev-retry ROLE=reader GATE=1 FACT_ONLY=1 ARMS="research-dev-write research-dev-read-ds@deepseek-v4.1-flash" scripts/research_replay.sh`

Expected:
- fact right 0.53-0.58 (±0 to +0.05): the reference paper is among the notes on 29 of 90 runs, and those already
  score 0.83; on the other 61 a better reading of the wrong papers helps little. Most of any gain comes from notes
  marked relevant that the doctor skips, or wrong numbers in its notes.
- notes marked relevant: within ±15% of the doctor's; quotes found verbatim in the text at least as often.
- questions worse (paired, of 30): ≤ 2.
- errors: 0 runs failed (the judge's server takes json_schema output; if it does not, the first runs fail and the
  replay stops there: a setup fault, not a result).
- time: the replay takes 1-3 h (720 note calls on a shared GPU 0), and slows the judge meanwhile.
- caveat: deepseek is also the fact judge. Fact right (the answer against the reference answer) is the less exposed
  score, and the answer text is still the doctor's, but a gain under +0.05 is not distinguishable from that bias.
- the bar: fact right ≥ +0.05 with the paired interval above 0 and ≤ 2 questions worse. Then (queued, expectation
  first) a full dev row with deepseek reading the hop-found papers too, and a second check of the gain with the
  hand labels or another judge. Under it: the reader is not the gap; the doctor keeps the role.
- second idea, queued behind this: the doctor writes the request and deepseek also plans the searches (planner +
  reader), full dev row; only after this replay, since search is where the loop loses most (21 of 81 paper runs keep
  the reference without the hop).

## Research loop: support judge `quote` with thinking, on the hand labels, result (`research-sjcheck2`, 2026-12-04 01:58)

`devbox serve research-sjcheck2 --llm local -- env LABEL=research-dev-retry-sj VARIANTS=quote-think
scripts/research_support_check.sh` (2026-12-03 21:47 to 2026-12-04 01:58), deepseek-v4.1-flash, the same 85 labels, 0 errors.

| judge | "no" | wrong among "no" | without borderline | unsupported found | quotes not in the text | expected |
|---|---|---|---|---|---|---|
| `quote-think` | 56 | 14 (25%) | 10 (18%) | 42/45 | 5 | "no" 45-55, 13-22% (7-13%), 38-42 found, quotes ≤ 5 |

Just above its range on both shares and on "no" (56); found and quotes inside. **Fails the bar** (≤ 10%, ≤ 15%
strict). Thinking did not stop the wrong "no"s: it finds what `think` finds (42) and is as often wrong (25% vs 26%),
so the `quote` prompt's gain on the strict share (12%) came with its lower recall, not from quoting. Time: ~3 min a
sentence, 4.2 h, against ~1-1.5 min and 1.5-2 h expected (`think` took ~1 min; why this one is slower is not checked).

As the expectation said: the support-judge prompt work stops here. Four judges sit at 23-42% wrong among "no" with the
strict share at 12-28%; part of that may be label noise. Next, before any other prompt: new labels (a second labeller
on the same 85 and 40 fresh sentences from another label), with an expectation, so that an agreement rule (the post hoc
lead: all judges "no") can be checked on sentences it was not chosen on. Who labels is the owner's choice. Nothing is
rescored: `base` stays the scoring judge, quality keeps its caveat.

## Research loop: the citation hop in the loop, full dev row, result (`research-dev-hop`, 2026-12-04 09:05)

Run as written in the expectation (GPU 2, traces 2026-12-03 21:48 to 2026-12-04 03:15, scored with the base judge
03:15-09:05, slowed by the reader replay's calls on the same server), 90 runs, 0 errors.

| | `research-dev-retry` | `research-dev-hop` | expected |
|---|---|---|---|
| found | 0.322 | **0.567** (51/90; 22 runs newly found, 0 lost) | 0.50-0.60 |
| fact right | 0.522 | **0.578** (+0.056; seeds 0.567 / 0.600 / 0.567) | 0.56-0.64 |
| paired fact right, 30 questions | | +0.056, 95% interval **−0.078 to +0.178**; 6 better, 2 worse | interval above 0, ≤ 2 worse |
| quality (base support judge) | 0.664 | 0.840 (+0.176, interval +0.089 to +0.277; 22 better, 6 worse) | reported, not decided on |
| solved in all seeds | 14/30 | 16/30 | |
| seconds a run | 240 | 214 | 270-330 |
| hop | | on all 90 runs; 171 papers added (2 a run would be 180); link fetch failed on 1 run | failures ≤ 5 runs |

Fact right by whether the reference is among the notes: found 0.804 (51 runs), not found 0.282 (39). On the 22 newly
found runs: 18 right, against 12 on the same runs in `research-dev-retry`; the gain is where the expectation put it
(~0.38 → 0.7-0.8 there: 0.55 → 0.82). The runs still not found are the harder ones (0.282, against 0.377 for all
not-found runs before).

Found, fact right and the hop failures are inside their ranges; the run was faster than expected (214 s, faster than
`research-dev-retry`'s 240 s from an earlier day; Europe PMC's pace varies, so the hop's own cost is the ~45 s of its
`hop` step, not the difference). **Under the bar:** the paired interval spans 0 (−0.078 to +0.178) on 30 questions,
so as written the hop stays an opt-in switch (`HOP=1`) and no held-out row is run on this result. The quality gain
(+0.176, interval above 0) is measured by the base support judge, 42% of whose "no"s were wrong on the hand labels,
so it does not decide anything either.

What would decide it: the interval is wide because 30 dev questions with 3 seeds give few paired differences, and
the gain sits on the questions the hop newly finds. A held-out row (60 questions) would narrow the interval by
about a factor of 1.4 (√2), but the rule is that a row goes to held out only after it passes on dev; changing that is
the owner's call. Otherwise the gap left is in the 39 runs where the reference is still not among the notes.

## Research loop: the citation hop on held out, paired with the current loop (expected, written 2026-12-04 before the runs)

The owner's call (2026-12-04 10:30): the hop goes to held out although its dev row was under the bar (fact right
+0.056, interval −0.078 to +0.178 on 30 questions), because 30 dev questions cannot settle a gain of that size.
This is the hop's only held-out look: whatever the result, nothing about the hop (pool, pick prompt, number added)
is changed on it, and no other held-out row of the hop follows.

Two held-out rows, 60 questions, 3 seeds, judge after the traces, everything else as the dev rows (gate on, the
current writer and rules):
- `research-retry`, the current loop without the hop (the base; `research-cited` is older, has no retry, gate or
  rules, so it cannot isolate the hop): `devbox serve research-retry --llm local -- env SERVE_DEV=CUDA2 PORT=8098
  LABEL=research-retry GATE=1 BASE=research-cited scripts/research_eval.sh` (GPU 2, now).
- `research-hop`: `devbox serve research-hop --llm local -- env SERVE_DEV=CUDA1 PORT=8099 LABEL=research-hop GATE=1
  HOP=1 BASE=research-retry scripts/research_eval.sh` (GPU 1, the owner freed it at 13:58, instead of waiting for
  GPU 3; a 3090 Ti, so its seconds a run do not compare with `research-retry`'s 4090). The two rows start ~4 h
  apart; Europe PMC's drift between them is part of the noise.

Expected:
- `research-retry`: found 0.27-0.33 (`research-cited` 0.267, retry added +0.033 on dev); fact right 0.44-0.52
  (`research-cited` 0.439; retry, gate and rules added +0.056 on dev against `research-dev`); ~240 s a run.
- `research-hop` against it: found +0.18 to +0.28 (dev +0.245; dev questions where the doctor may know the
  reference by title may not carry over); fact right +0.03 to +0.10 (dev +0.056); questions worse ≤ 4 of 60;
  ~210-260 s a run; hop failures ≤ 10 runs.
- Each row: 180 runs at ~240 s, ~12 h of traces, then 3-6 h of scoring on the judge's server.
- The bar (set now): the hop is admitted (on by default) only if the paired fact-right interval over the 60
  questions is above 0 and ≤ 4 questions are worse. Otherwise it stays opt-in. Both rows are also reported against
  `research-none` (0.517, the doctor alone), the stop criterion; quality (base support judge) is reported, not
  decided on.

## Research loop: deepseek as the reader, dev replay, result (`research-dev-read-ds`, 2026-12-04 16:30)

Run as written in the expectation, on GPU 3, in two passes. The first pass ran 2026-12-04 01:59-07:15: 13 runs were
fine and 77 failed on the 60 s reader timeout. The rerun of those 77 (09:55-16:00) had a 900 s timeout and 0
ReadTimeouts or other errors. Fact-only scoring of the rerun ended at 16:30. Base: `research-dev-write`, the doctor's
own notes with the same writer, rules and gate.

| | `research-dev-write` (doctor reads) | `research-dev-read-ds` (deepseek reads) | expected |
|---|---|---|---|
| fact right | 0.533 (0.533 / 0.533 / 0.533) | **0.522** (0.567 / 0.500 / 0.500) | 0.53-0.58 |
| paired fact right, 30 questions | | −0.011, 95% interval **−0.100 to +0.078**; 3 better, 3 worse | ≥ +0.05, interval above 0, ≤ 2 worse |
| solved in all seeds | 14/30 | 13/30 | |
| notes marked relevant (of 705) | 272 (39%) | 387 (55%), **+42%** | within ±15% |
| errors | | 0 on the rerun | 0 |
| seconds a run | 9 (writer only) | 285 (reading ~35-40 s a note on the judge's server) | 1-3 h for the replay |

Fact right is just under its range, with as many questions better as worse: **out**. The doctor keeps the reader
role. The deepseek planner + reader dev row queued behind this replay is not run, since its premise was a reader gain.
deepseek marks 42% more notes relevant, well outside the ±15% expected. The writer gets the same papers either way, so
marking more of them relevant does not change the answers. This fits the expectation's reasoning: on the 61 runs
without the reference, a better reading of the wrong papers gives little. Verbatim quotes were not counted, because
the result does not depend on them.

The expectation's time line was wrong. The replay took ~9 h of reading over the two passes, not 1-3 h. The rate was
the judge server's own pace with other clients on it: ~285 s a run, ~35-40 s a note. That pace was already visible in
the judge's calls per 30 min before the run. The 60 s reader timeout failed every call once dev-hop's scoring shared
the server. That is fixed (`Member.timeout` 900 s), and failed traces' cached scores are rescored (`score`, with a test).
The judge caveat (deepseek judges the facts) does not matter here: the arms do not differ.

## Research loop: new support labels, by the agent (expected, written 2026-12-05 02:00 before labelling)

Owner's choice (2026-12-05): the agent (Claude, this session) labels. The 85 labels of
`research-dev-retry-sj/support_labels.jsonl` were also the agent's reading (an earlier session), so this is not an
independent second labeller: the relabel measures how stable the agent's labels are, not human agreement.

1. **Relabel of the 85**, blind: sentence and cited texts from the trace only, without the old label, its note or any
   judge verdict. Same scale: supported / unsupported, borderline flag.
2. **40 fresh sentences** from `research-dev-hop` (dev; its base-judge verdicts in `scores.jsonl`: 493 cited
   sentences, 88 "no"), none of the 85: 20 the base judge called unsupported and 20 it called supported, spread over
   the three kinds, drawn with a fixed seed; labelled blind to the verdict. Into
   `research-dev-hop/support_labels.jsonl` (same fields), so `support-check --label research-dev-hop` runs on them.
3. Then `support-check` with `base,quote,think,quote-think` on the 40 (judge time ~3-4 h, after the held-out hop
   scoring).

Expected:
- relabel: the same supported/unsupported label on 76-81 of the 85 (89-95%); most changes among the 11 borderline.
  Fewer than 72 (85%) means the labels are too unstable to hold a judge to a 10% bar.
- fresh 40: of the 20 base "no", 7-11 labelled supported (base was wrong on 42% of its "no"s); of the 20 base "yes",
  0-3 labelled unsupported; 3-6 borderline.
- judges on the 40 (20 "no" are too few to pass a bar alone): read together with the 85 (125 sentences). `quote-think`
  wrong among its "no" 15-30%, as on the 85. A judge passes only at ≤ 10% wrong (≤ 15% without borderline) on the
  125 and finds ≥ 85% of the unsupported; most likely none does, and quality stays a caveated number.

## Research loop: new support labels, by the agent, result (2026-12-05 02:10; the judges on the 40 pending)

Labelled blind by five agent passes of 25 (sentence and cited texts only, shuffled across both sets). Files (local):
`research-dev-retry-sj/support_labels_relabel.jsonl` (the 85), `research-dev-hop/support_labels.jsonl` (the 40, with
`base_supported` kept for the comparison only).

- **Relabel of the 85: same label on 73 (86%)** (expected 76-81, 89-95%): below the range, just above the 72 floor.
  10 of the 12 changes are borderline on one side; on the 38 both passes call clear, 36 agree. The relabel is milder:
  10 unsupported → supported, 2 the other way (45 → 37 unsupported), and it marks 40 borderline against 13. The
  changes are mostly "other" (6) and overclaim (2): a review called "systematic", background figures from a paper's
  introduction, a fragment sentence.
- **Fresh 40:** of the 20 base "no", **12 labelled supported** (expected 7-11: base wrong on 60% here); of the 20 base
  "yes", 2 unsupported (expected 0-3). Borderline 14 (expected 3-6): the second pass flags borderline about 3x as
  often as the first, so "strict" shares are not comparable across the two label sets.
- The four judges' stored verdicts on the 85, read against the relabel (post hoc, not a decision): wrong among "no"
  base 53%, quote 31%, think 37%, quote-think 36% (old labels 42 / 23 / 26 / 25%); strict 34 / 19 / 16 / 20%. The
  ranking holds (quote least wrong); every judge is further from the bar, not closer.

Reading: one labeller's supported/unsupported line moves on ~1 in 7 sentences, nearly all borderline ones. A 10%
"wrong among no" bar is close to that label noise on the borderline sentences, but the judges' errors are 2-5x that,
so the judge, not the labels, is the main problem. `research-sjcheck3` (queued after the hop rescore) runs the four
judges on the 40; the judge decision is written with it, on the 125.

## Research loop: the doctor against deepseek, MedQA letter-only (expected, written 2026-12-05 09:05 before the run)

Section 5 (a) of PR #12 (owner, 2026-12-04): how much the doctor's own knowledge trails the judge's model.
`eval/run_eval.py knowledge` (MedQA 300, seed 0 subset, letter only, 8 tokens, temperature 0, thinking off) on
deepseek-v4.1-flash's server, label `deepseek-v4.1-flash`; the doctor's row is the Q5_K_M imatrix one above:
**82.3% (77.6-86.2)**. No judge (exact letter). Runs beside `research-hop`'s scoring on the same server: 300 short
calls, a few minutes of the judge's time.

Expected: deepseek 80-88%, unparsed ≤ 3; paired against the doctor within ±5 points, with the interval touching 0 (the
doctor is a medical fine-tune of a 27B; deepseek is a far larger general model answering without reasoning). A
deepseek lead of ≥ 6 points with the interval above 0 would say the doctor's knowledge, not only retrieval, limits
the answers; section 5 (b) (each model alone on the dev research questions) is the measure that decides that.

## Research loop: the citation hop on held out, paired with the current loop, result (`research-hop` vs `research-retry`, 2026-12-05 12:05)

Against `## Research loop: the citation hop on held out, paired with the current loop (expected ...)`. 60 held-out
questions, 3 seeds, deepseek-v4.1-flash fact judge.

| row | found | fact right | quality | solved all seeds | s |
|---|---|---|---|---|---|
| `research-retry` | 0.267 | 0.461 | 0.702 | 26/60 | 176 |
| `research-hop` | 0.556 | **0.667** | 0.776 | 35/60 | 313 |
| `research-none` (doctor alone) | 0 | 0.517 | – | 22/60 | 19 |

- `research-retry` against its expectation: found 0.267 (expected 0.27-0.33, at the bottom), fact right 0.461
  (0.44-0.52), 176 s (~240).
- Hop against retry: found **+0.289** (expected +0.18 to +0.28, just above); fact right **+0.206, paired interval
  +0.106 to +0.311**, 17 questions better, **3 worse** (rs-rk-28, rs-tx-20, rs-tx-23, each by one seed) (expected
  +0.03 to +0.10, ≤ 4 worse): far above the expected range. Quality +0.074 (interval −0.003 to +0.158; base-judge
  caveat). 313 s a run, not comparable: the row ran on GPU 1 (3090 Ti) and GPU 2 (`REVERSE=1`) at once, retry on one
  4090 (expected 210-260 s).
- Where it comes from: 52 runs newly found (0 lost); on them fact right hop 44 vs retry 16. Hop runs: found 85/100
  right, not found 35/80 (0.44, the doctor alone's level). By kind (right of 60 runs): diagnosis 38 vs 21, risk 31 vs
  22, treatment 51 vs 40.
- **The bar is met** (interval above 0, ≤ 4 worse): by the rule set before the runs the hop is admitted, on by default.
- Stop criterion: hop against `research-none`: **+0.150, interval +0.039 to +0.267**, 23 better, 7 worse; the loop
  with the hop beats the doctor alone on held out for the first time (retry against none: −0.056, interval −0.161 to
  +0.056). Whether `/research` stops being opt-in is the owner's call.
- Why above the expectation: dev was +0.056 on 30 questions (interval −0.078 to +0.178); held out has fewer
  questions the doctor knows alone (retry 0.461 vs dev 0.522), so finding the reference matters more. The paper
  titles the doctor may know (the dev caveat) cannot be separated here.
- Caveats: the traces ran before the tie-order fix (`3f4e526`); a host network outage (~01:13-01:20) left 2 hop runs
  with every query failed, moved aside to `research-hop/outage-2026-12-05/` and redone; retry keeps its 1 such run.
  This is the hop's only held-out look; nothing about the hop is tuned on it.

## Research loop: the doctor against deepseek, MedQA letter-only, result (`deepseek-v4.1-flash`, 2026-12-05 12:40)

Against `## Research loop: the doctor against deepseek, MedQA letter-only (expected ...)`. Same 300 questions, letter
only, temperature 0, 8 tokens; `eval/results/deepseek-v4.1-flash.knowledge.json` vs the doctor's
`reasonmed-q5_k_m-imat.knowledge.json`.

| model | right | 95% interval | unparsed |
|---|---|---|---|
| doctor (Q5_K_M imatrix) | 82.3% | 77.6-86.2 | 0 |
| deepseek-v4.1-flash | **78.0%** | 73.0-82.3 | 0 |

- deepseek against its expectation: 78.0% (expected 80-88%): **below the range**; unparsed 0 (≤ 3).
- Paired: deepseek − doctor **−4.3 points, bootstrap interval −9.7 to +0.7**; both right 207, only deepseek 27, only
  the doctor 40. Within ±5 with the interval touching 0, as expected, but on the doctor's side.
- Reading: on letter-only knowledge the doctor does not trail the judge's model; no sign that the doctor's own
  knowledge is what limits the research answers. 5 (b) (each model alone on the dev research questions, free text)
  is still the measure for that; this result makes a large deepseek lead there less likely.
- Time: 38.8 s a question on average, nearly all queueing behind the hop scoring on the shared server (~2 min a
  question while it ran, seconds after); 09:20-12:40.

## Research loop: the doctor against deepseek, each alone on the dev research questions (expected, written 2026-12-05 13:40 before the run)

Section 5 (b) of PR #12 (owner, 2026-12-04). MedQA said the doctor does not trail deepseek on letter-only knowledge
(78.0% vs 82.3%); this measures free-text answers to the research questions, the task the loop serves.

- Doctor alone: `research-none-dev` (stored, dev, 3 seeds): fact right 0.433.
- deepseek alone: `research-none-ds-dev`, same request as the doctor's (the bot's system prompt, the ladder off, no
  search), answered by deepseek-v4.1-flash's server: `devbox serve research-none-ds --llm local -- env
  LABEL=research-none-ds-dev SPLIT=dev NO_RESEARCH=1 ANSWER_ID=deepseek-v4.1-flash BASE=research-none-dev
  scripts/research_eval.sh` (no GPU of its own; after `research-sjcheck3` frees the judge's server).
- Judge 1: deepseek (the usual fact judge); it judges its own answers here, so it may favour them.
- Judge 2: stock Qwen3.8-27B (thinking off), fact right only, on copies of both rows (`<label>@q38`, seed folders
  linked), so the deepseek scores stay as they are.

Expected:
- deepseek alone 0.40-0.55 by judge 1 (larger general model, no medical tuning; MedQA had it 4 points under the
  doctor); paired against the doctor within ±0.10, interval touching 0.
- Judge 2 puts deepseek 0.00-0.08 lower relative to the doctor than judge 1 does (self-preference); judge 2's fact
  right agrees with judge 1's on 80-90% of the 180 answers.
- Reading set now: deepseek ahead by ≥ 0.10 with the interval above 0 under **both** judges would say the doctor's
  own knowledge limits the answers (and a stronger writer is worth a row); otherwise retrieval stays the lever, as
  the hop result says.
- Time: 90 answers on the shared server, ~1-2 min each while nothing else runs: ~1.5-3 h; judge 2 ~1 h on GPU 1.

## Research loop: the reviewer against the hand labels (expected, written 2026-12-05 14:00 before the replay)

Step 5, replay only (see `## Research loop: the reviewer (expected, written before the replay and the rows)` for the
reviewer's prompt and the rows). The truth changes: the support judges fail the bar on the hand labels, so the
reviewer's flags are scored against the 125 labels by the agent (the blind relabel of the 85 on
`research-dev-retry-sj`, `support_labels_relabel.jsonl`, and the 40 fresh on `research-dev-hop`), positive =
unsupported (47 of 125; 18 of 71 without borderline). Only answers with a labelled sentence are reviewed (57 + 28).
`review --labels <file stem>` (new): truth from that file in the label's folder, unlabelled sentences skipped.

- Reviewer: stock Qwen3.8-27B (thinking off; llm_coder's `qwen38`, GPU 1), the panel model other than the doctor.
- Anchor, not a bar (computed now on the stored verdicts): the judges score balanced accuracy 0.65 (base), 0.80
  (quote), 0.78 (think) on the 125; they read one sentence at a time, the reviewer reads the whole answer and flags at
  most 10 lines.
- Expected: balanced accuracy **0.55-0.68** on the 125 (sensitivity 0.35-0.60, specificity 0.75-0.92), within ±0.08
  without borderline; the two label sets within 0.10 of each other.
- Bar for the end-to-end rows (unchanged): balanced accuracy ≥ 0.55. Under it, no row; the reviewer prompt is not
  tuned on these labels (they are the only truth left for it).
- Time: 85 reviews at ~30-60 s on Qwen3.8 (shared with judge 2 at `--parallel 1`): ~1-1.5 h.

## Research loop: the reviewer in the loop, dev row (expected, written 2026-12-05 15:25 before the run)

Runs only if the replay above reaches balanced accuracy ≥ 0.55 pooled over the 125 labels
(`scripts/research_after_review.sh` checks it after `research-review` ends, then starts the row by itself):
`research-dev-review` = `research-dev-hop`'s loop (gate, hop) plus the Qwen3.8 reviewer (`REVIEWER_ID=qwen3.8-27b`),
doctor on GPU 3, dev, 3 seeds, paired against `research-dev-hop` (fact right 0.578, 214 s a run).

- Expected (from the reviewer's first expectation): quality +0.02 to +0.06, fact right within ±0.03, ≤ 3 questions
  worse; seconds +20 to +40% (one review call, a flag judgement and a rewrite in a minority of answers); valid flags in
  20-40% of answers.
- Bar for a held-out row (the owner's call then): quality interval above 0 and fact right not below −0.03.
- Time: 90 runs at ~260-300 s ≈ 7 h, then full scoring on deepseek ~3 h (hop answers ~2 min a trace).

## Research loop: four support judges on the 125 hand labels, result (`research-sjcheck3`, 2026-12-05 15:42)

Against `## Research loop: new support labels, by the agent (expected ...)`. `devbox serve research-sjcheck3 --llm local
-- scripts/wait_for_log.sh .devbox/logs/salve-serve-research-hop-score.log env LABEL=research-dev-hop
VARIANTS=base,quote,think,quote-think scripts/research_support_check.sh` (11:55-15:42, ~3.8 h; expected ~3-4 h),
deepseek-v4.1-flash, the 40 fresh labels; 1 error (`quote-think`, one sentence).

On the 40 fresh (`research-dev-hop/support_labels.jsonl`, 10 unsupported, 14 borderline):

| judge | "no" | wrong among "no" | without borderline | unsupported found | quotes not in the text |
|---|---|---|---|---|---|
| `base` | 20 | 11 (55%) | 6 (30%) | 9/10 | 0 |
| `quote` | 15 | 7 (47%) | 4 (27%) | 8/10 | 7 |
| `think` | 16 | 8 (50%) | 4 (25%) | 8/10 | 0 |
| `quote-think` | 16 | 10 (62%) | 6 (38%) | 6/10 | 1 |

Pooled on the 125 (the 85 as relabelled + the 40; 47 unsupported, 78 supported):

| judge | "no" | wrong among "no" (bar ≤ 10%) | without borderline (≤ 15%) | unsupported found (≥ 85%) | balanced accuracy |
|---|---|---|---|---|---|
| `base` | 94 | 50 (53%) | 31 (33%) | 44/47 (94%) | 0.65 |
| `quote` | 63 | 22 (35%) | 13 (21%) | 41/47 (87%) | 0.80 |
| `think` | 73 | 29 (40%) | 13 (18%) | 44/47 (94%) | 0.78 |
| `quote-think` | 72 | 30 (42%) | 17 (24%) | 42/47 (89%) | 0.75 |

With the first labels of the 85 instead (55 unsupported): wrong among "no" 45 / 29 / 32 / 33%, balanced accuracy
0.67 / 0.78 / 0.79 / 0.76: same order, none closer to the bar.

- Against the expectation: `quote-think` wrong among "no" on the 125 **42%** (expected 15-30%; 33% with the first
  labels): above the range. On the 40 alone every judge is wrong on about half its "no"s, which the relabel already
  showed (base wrong on 12 of its 20 "no"s there). **No judge passes** (≤ 10%, ≤ 15% strict, ≥ 85% found), as
  expected; quality stays a caveated number.
- Ranking holds on both label versions: `quote` least wrong and highest balanced accuracy (0.80), `base` worst
  (0.65). Thinking adds nothing over `quote` (`quote-think` 0.75, ~3x slower).
- `quote`'s 7 quotes not in the text (6 sentences): 5 are "..." elisions joining two verbatim passages, 2 are near
  paraphrases (`rs-tx-07` seed 0, `rs-dx-10` seed 2); every one of the 6 verdicts matches its label. As on the 85:
  not made-up quotes.
- Decision: the support-judge prompt work stays stopped; `base` stays the scoring judge (rescoring the stored rows
  is not done). A lead, not a pass: `quote` is less wrong than `base` by 18 points on the 125 at 7 points lower
  recall; switching the quality judge to it would rescore every row and needs its own expectation (owner's call).

## Research loop: the reviewer against the hand labels, result (`research-review`, 2026-12-05 15:26)

Against `## Research loop: the reviewer against the hand labels (expected ...)`. `review --labels` with Qwen3.8-27B
(thinking off, llm_coder's `qwen38`) on the 85 answers that hold a labelled sentence (57 `research-dev-retry-sj`
with `support_labels_relabel`, 28 `research-dev-hop` with `support_labels`); the run that counts started 15:14:55
after five starts failed at once on a 401 (key file), and ended 15:26 (~11 min; expected 1-1.5 h). 0 errors.

| set | sensitivity | specificity | balanced accuracy |
|---|---|---|---|
| `research-dev-retry-sj` (85 labels) | 2/37 = 0.05 | 46/48 = 0.96 | 0.51 |
| `research-dev-hop` (40 labels) | 1/10 = 0.10 | 27/30 = 0.90 | 0.50 |
| pooled (125) | 3/47 = 0.06 | 73/78 = 0.94 | **0.500** |
| pooled, without borderline (71) | 0/18 = 0.00 | 48/53 = 0.91 | 0.45 |

- Against the expectation: balanced accuracy **0.500** (expected 0.55-0.68): **below the range and under the 0.55
  bar**. Sensitivity 0.06 (expected 0.35-0.60), specificity 0.94 (0.75-0.92, just above); without borderline 0.45
  (within ±0.08: no, −0.05 but at chance); the two sets within 0.10 of each other (0.51 / 0.50): yes.
- Why: the reviewer hardly flags. 17 flags in 14 of the 85 answers; 15 of them name a cited sentence verbatim, 2 name
  none (not a matching artefact: none of the 2 is within 0.8 of a cited sentence), and 8 land on labelled sentences,
  3 of them unsupported. At this rate it is a near no-op, at chance on what it does flag.
- By the rule set before: **no end-to-end row**. `scripts/research_after_review.sh` (`research-dev-review`, started
  15:23) read the pooled 0.500 and ended "under the bar: no row"; the expectation `## Research loop: the reviewer in
  the loop, dev row (expected ...)` is not run. The reviewer prompt is not tuned on these labels; step 5 stays off
  (`REVIEWER_ID` opt-in).

## Research loop: the doctor against deepseek, each alone on the dev research questions, run notes (2026-12-06 09:00, scoring not finished)

Against `## Research loop: the doctor against deepseek, each alone ... (expected ...)`. Not the result: the numbers
below are partial, the result section follows when both judges have scored all 90 answers.

How it ran:
- `research-none-ds` (deepseek answers): the queued start at 2026-12-05 15:42 ran `env LABEL=... NO_RESEARCH=1` without
  the rest of the command (the line was cut when it was given) and did nothing; the owner restarted it at 19:17. 90
  answers 19:17-~02:30 at **227 s** each (expected 1-2 min; the server was shared), 4 failed on `ReadTimeout`
  (900 s); judge 1 scoring then stopped on a timeout at 73/90 and the service still printed a report on the partial
  scores (fact right 0.579, +0.161 vs the doctor): not used. Restarted 08:27: the 4 answers redone, scoring resumed.
- `research-q38` (judge 2, Qwen3.8): the doctor's copy scored (90/90); on deepseek's copy one fact verdict ran past
  `max_tokens` 300 and lost its closing brace, the same way on every try at temperature 0, so the service failed and
  restarted **383 times** (03:22-08:21) until stopped. Fix `7aa1f92`: a reply cut at the limit is asked again with
  1500 tokens (test; 108 pass). Restarted after `research-none-ds` ends (80/90 of deepseek's copy scored).

Partial (08:59), fact right:

| answers | judge 1 (deepseek) | judge 2 (Qwen3.8) |
|---|---|---|
| doctor alone (`research-none-dev`) | 0.433 (90) | 0.300 (90) |
| deepseek alone (`research-none-ds-dev`) | 0.580 (88) | 0.450 (80) |

- Judge agreement so far: 76/90 (84%) on the doctor's answers, 62/76 (82%) on deepseek's (expected 80-90%). Judge 2
  is stricter on both alike: 13 answers right only by judge 1, 1 right only by judge 2, for each model; no sign yet
  that judge 1 favours deepseek's answers (expected 0.00-0.08).
- deepseek is above its expected range under judge 1 (0.40-0.55) and ~0.15 ahead of the doctor under both judges;
  whether that meets the reading set before (≥ 0.10 with the interval above 0 under **both** judges) waits for the
  paired reports. The 4 redone answers and the 10 of judge 2 still to score can move it by a few hundredths.

## Research loop: the doctor against deepseek, each alone on the dev research questions, result (`research-none-ds-dev`, 2026-12-06 09:54)

Against `## Research loop: the doctor against deepseek, each alone ... (expected ...)`; how it ran is in the run notes
above (restarts, the 4 redone answers, the two judge-parsing fixes `7aa1f92`, `d7b0dd3`). 30 dev questions, 3 seeds,
no search, the bot's system prompt; all 90 answers of each row scored by both judges, 0 errors.

| row | judge 1 (deepseek) fact right | judge 2 (Qwen3.8) fact right | solved all seeds (j1 / j2) | s |
|---|---|---|---|---|
| doctor alone (`research-none-dev`) | 0.433 | 0.300 | 9 / 6 | 26 |
| deepseek alone (`research-none-ds-dev`) | **0.622** | **0.422** | 13 / 8 | 198 |
| deepseek − doctor (paired) | **+0.189** (+0.067 to +0.322), 12 better / 3 worse | **+0.122** (+0.011 to +0.233), 10 better / 2 worse | | |

- deepseek against its expectation: 0.622 by judge 1 (expected 0.40-0.55): **above the range**; paired +0.189 with
  the interval above 0 (expected within ±0.10, touching 0): **not as expected**.
- Self-preference: judge 2 puts deepseek 0.067 lower relative to the doctor than judge 1 does (+0.122 vs +0.189;
  expected 0.00-0.08): inside. Judges agree on 146/180 (81%; expected 80-90%): doctor 84%, deepseek 78%. Judge 2 is
  stricter on both (right only by judge 1: 13 doctor, 19 deepseek; only by judge 2: 1 each); 1 judge-2 verdict came
  from the leading-verdict fallback.
- **The reading set before is met**: deepseek ahead by ≥ 0.10 with the interval above 0 under both judges. On
  free-text answers to the research questions the doctor's own knowledge limits the answers, not only retrieval,
  unlike MedQA letter-only (deepseek 4.3 points under the doctor). So a stronger writer is worth a row (expectation
  first): deepseek as the writer on the loop's stored notes (replay, dev, both judges), paired against
  `research-dev-hop`'s answers.
- Caveats: deepseek's answers took 198 s (shared server) against the doctor's 26 s; 30 questions; judge 2 is one
  model, at temperature 0, with a fact prompt written for judge 1.

## Research loop: deepseek as the writer, dev replay (expected, written 2026-12-06 10:50 before the replay)

Next step of `research-none-ds-dev` (owner's go, 2026-12-06): deepseek alone was ahead of the doctor alone under both
judges, so the doctor's own knowledge limits the answers. The loop's roles can now be split: `Research(writer=...)`,
`--writer-url` in the eval, and in `scripts/research_replay.sh` an arm's `@ID` takes ROLE (the writer here). The
writer member writes, judges the reviewer's flags and rewrites after the gate; the doctor plans, searches and reads.

The writer prompt allows the notes only ("from nothing else"), so a writer swap can only write the same notes
better; deepseek's knowledge reaches the answer only through the draft mode (the draft is revised with the notes,
uncited sentences stay as the model's own knowledge). So three arms, writer replays on `research-dev-hop`'s stored
notes (dev, 3 seeds, gate on, current rules):
- A `research-dev-hop-write`: the doctor writes (the base; a resample of `research-dev-hop`, fact right 0.578,
  quality 0.840).
- B `research-dev-hop-write-ds`: deepseek writes from the notes.
- C `research-dev-hop-draft-ds`: deepseek revises its own stored answer alone (`research-none-ds-dev`, same id and
  seed, 0.622 by judge 1) with the notes.

Run (the doctor on GPU 3 for arm A; deepseek's server for B and C; judge 1 scores all three after the replays):
`devbox serve research-writer --llm local -- env SERVE_DEV=CUDA3 SOURCE=research-dev-hop ROLE=writer GATE=1
ARMS="research-dev-hop-write research-dev-hop-write-ds@deepseek-v4.1-flash
research-dev-hop-draft-ds:research-none-ds-dev@deepseek-v4.1-flash" scripts/research_replay.sh`.
Judge 2 (Qwen3.8, fact right only) afterwards on B and C against A with `scripts/research_judge2.sh`.

Expected (judge 1 unless said):
- A: fact right 0.54-0.62, quality 0.80-0.88 (the writer resampled at temperature 0.3 on the same notes).
- B vs A: fact right +0.00 to +0.08, interval touching 0; quality within ±0.05. Most of the gain on the 51 runs
  where the reference is in the notes is capped (the doctor is already ~0.83 there).
- C vs A: fact right +0.05 to +0.15, interval above 0; above deepseek alone (0.622) by 0.00-0.08; quality 0.00-0.08
  lower than A (more cited sentences carried over from the draft).
- Judge 2: the same sign for B and C, gaps 0.00-0.08 smaller than judge 1's (judge 1 is deepseek).
- Errors ≤ 2 of 270 after retries. Time: A ~1-1.5 h; B and C ~2-4 h each on the shared server; scoring ~3-5 h.

Bar (set now): an arm becomes a config candidate if fact right ≥ +0.05 over A with the interval above 0 under
**both** judges and quality not more than 0.05 below A. Then one held-out row of that arm (`research-hop` as the base)
before the app uses it; the app's default stays the doctor until that row is recorded. Writer seconds are reported
(deepseek took 198 s an answer alone against the doctor's 26 s).

## Research loop: the doctor revising its own answer with the hop notes, dev replay (expected, written 2026-12-06 12:00 before the replay)

A control for arm C of the deepseek-writer replays: C mixes two changes (deepseek, and the draft mode). D is the
draft mode alone: `research-dev-hop-draft`, the doctor revises its own stored answer alone (`research-none-dev`,
0.433) with `research-dev-hop`'s notes, gate on. It runs in parallel with B and C on GPU 3 (nvidia-smi index; GPU 2 was in use), as a job (no judge then;
scored after B and C with `JUDGE=only`, so it does not slow deepseek's shared server):
`devbox job --gpus device=3 -- env SERVE_DEV=CUDA0 PORT=8098 SOURCE=research-dev-hop ROLE=writer GATE=1 JUDGE=later
ARMS="research-dev-hop-write research-dev-hop-draft:research-none-dev" scripts/research_replay.sh` (A's traces exist
and are skipped; the job sees one card, hence CUDA0).

Expected (judge 1): D vs A fact right −0.03 to +0.05, interval touching 0, as on the retry notes (`research-dev-draft`
+0.022 vs write). Reading: C − D is deepseek's own part of C's gain; if C passes and D is within 0.03 of C, the draft
mode, not deepseek, carries it, and the doctor-only setting is the candidate (no shared server, ~15 s a write).
Time: ~30-45 min of replays.

## Research loop: deepseek as the writer and the doctor revising its own answer, result (A/B/C/D, 2026-12-06 23:22)

Replays (expectations in the two sections above): A and D on GPU 3, B and C on deepseek's shared server
(`research-writer` 11:18-17:40 for B, C 13:21-19:05 split over `research-writer` and `research-writer-c`, which redid
some of the same runs; stopping `research-writer-c` at 18:30 lost nothing). 0 errors in 360 traces (expected ≤ 2).
Full judge-1 scoring (fact, quality, support) ran at ~10 answers an hour (~17 judge calls an answer): 360 answers
would take ~35 h, so on the owner's go it was stopped after 6 answers of A and rerun **fact only** (`JUDGE=only
FACT_ONLY=1`, one call an answer, 19:47-23:15). **Quality is not scored yet**; its fact verdicts are kept in each
label's `facts.jsonl` and reused when quality is scored. Judge 2 (Qwen3.8, fact only) on A, B, C, D.

| arm | judge 1 fact right | vs A (judge 1) | judge 2 fact right | vs A (judge 2) | s an answer |
|---|---|---|---|---|---|
| A `research-dev-hop-write` (doctor writes) | **0.567** | – | 0.433 | – | 15 |
| B `research-dev-hop-write-ds` (deepseek writes) | 0.656 | **+0.089** (+0.011 to +0.189), 5 better / 1 worse | 0.500 | **+0.067** (+0.000 to +0.167), 3 / 0 | 234 |
| C `research-dev-hop-draft-ds` (deepseek revises its own answer) | 0.700 | **+0.133** (−0.000 to +0.278), 10 / 5 | 0.611 | **+0.178** (+0.022 to +0.333), 10 / 4 | 231 (+198 for the draft) |
| D `research-dev-hop-draft` (doctor revises its own answer) | 0.533 | **−0.033** (−0.144 to +0.067), 5 / 5 | 0.400 | **−0.033** (−0.167 to +0.111), 4 / 8 | 42 (+26) |

Against the expectations:
- A 0.567: **in** 0.54-0.62 (a resample of `research-dev-hop`'s 0.578).
- B vs A +0.089: **just above** +0.00 to +0.08; the interval is above 0 under judge 1 (expected touching 0) and touches
  0 under judge 2 (+0.000). B is the cleanest arm: 1 question worse under judge 1, none under judge 2.
- C vs A +0.133: **in** +0.05 to +0.15, but the judge-1 interval touches 0 (expected above 0): C has more questions
  worse (5 under judge 1). C over deepseek alone (0.622): +0.078, in the expected 0.00-0.08.
- Judge 2: same sign for B and C, as expected; gaps 0.022 smaller for B (expected 0.00-0.08 smaller) but 0.045
  **larger** for C.
- D vs A −0.033 under both judges: at the lower edge of −0.03 to +0.05. The draft mode alone adds nothing for the
  doctor, so C's gain is deepseek's, not the draft mode's (C − D = +0.167 under judge 1).
- Time: B ~6.5 h, C ~6 h on the shared server (expected 2-4 h each); deepseek writes in ~230 s an answer against the
  doctor's 15 s.

**Verdict: neither B nor C clears the bar as set** (≥ +0.05 with the interval above 0 under both judges, quality ≤
0.05 below A): each has one interval whose lower end is 0 (B under judge 2, C under judge 1), and quality is open.
Both beat A by ≥ +0.067 under both judges, and the doctor revising its own answer (D) does not, so a stronger
writer helps; the dev set (30 questions) is too small to show it with both intervals above 0. No held-out row
and no app change follow from these rows by themselves; the owner decides whether quality is scored (~16-18 h for
A + B + C on DeepSeek after llm_coder's bench) and whether B, the cleaner and simpler arm (no draft pass), gets a
held-out look anyway.

**Owner, 2026-12-06 23:45: quality first, the held-out question after.** `research-quality` (judge 1, full, on A, B, C;
fact verdicts reused) is queued since 23:33 behind DeepSeek's `/health` and starts when the judge is back after
llm_coder's bench (~05:00); ~16-18 h. Quality expectation as above: B within ±0.05 of A, C 0.00-0.08 lower.
llm_coder's bench (23:27-23:39) skipped every config: GPUs 0 and 3 were held by host pids 502665 and 502314, not
salve's and not llm_coder's services; the judge, Qwen3.8 and the app were back at 23:40. Before the scoring starts,
GPU 0 holds the judge (~13 GB) and the app's doctor (~20 GB on wake, sleeps after 10 idle min): a chat to the app
while the judge scores can OOM one of them (as on 2026-12-04 20:55); moving the app to GPU 2 is suggested to the owner.
**Owner, 23:58: quality scoring postponed, llm_coder's bench goes first.** `research-quality` stopped at 00:00 before
it scored anything; it restarts later with the same command (above, without the `/health` wait if the judge is up).

## Research loop: quality of the writer arms A, B, C, result (`research-quality`, 2026-12-07 20:25)

Judge 1 (DeepSeek V4.1 Flash), full scoring with the fact verdicts reused; dev, 30 questions × 3 seeds. Quality: the
share of cited sentences the cited note supports.

| arm | fact right (seeds) | quality (seeds) | solved in all seeds | s/answer |
|---|---|---|---|---|
| A: the doctor writes (`research-dev-hop-write`) | 0.567 (0.567, 0.567, 0.567) | 0.831 (0.849, 0.805, 0.841) | 16/30 | 15 |
| B: deepseek writes (`research-dev-hop-write-ds`) | 0.656 (0.667, 0.700, 0.600) | 0.863 (0.854, 0.881, 0.855) | 17/30 | 234 |
| C: deepseek revises the doctor's draft (`research-dev-hop-draft-ds`), stopped at 53 of 90 | — | — | — | — |

On the 53 answers C has (seeds 0 and 1, all 30 questions), paired: A quality 0.845 / fact right 0.585, B 0.869 /
0.698, C 0.674 / 0.755.

- **B passes the quality bar** (≥ A − 0.05 = 0.781) and is above A: every B seed beats every A seed (0.854 against
  0.849 at most). Expected was B within ±0.05 of A; it came out +0.032.
- **C fails it** by far: 0.674 on its 53, 0.17 under A on the same answers; the 37 left would need ~0.92 on average to
  reach 0.781 over 90. It gets the most facts right but keeps claims of the draft that no note supports. Expected was
  C 0.00-0.08 lower; it came out 0.17 lower. **Owner, 2026-12-07 20:22: C stopped** (scores kept; resumable).
- Run notes: the 03:19 attempt failed on a 600 s judge timeout while the judge decoded at ~8 tok/s; the 08:23 run lost
  13:42-13:55 to a judge CUDA OOM on GPU 0 (a foreign process held 2.1 GB there) and resumed from its scores.

**Owner, 2026-12-07 18:25: B becomes the app's research writer now, a held-out check runs alongside; the doctor stays
the fallback.** `SALVE_RESEARCH_WRITER` (an ordered list; the first loaded writes, a failing one hands over to the
next, the doctor last) is live since 18:38 with the KT judge as the only entry. llm_coder raises the judge to 4 slots
tonight instead of a Q2 standby.

Next:
1. Held-out check of B against A (fact right and quality, both judges), after llm_coder's window.
2. One-card writers of salve's own as a fallback before the doctor (owner, 2026-12-07 18:53): B's replay with
   Qwen3.8-27B UD-Q4_K_M and Baichuan-M2-32B as the writer.

## Research loop: deepseek as the writer, held-out check of B against A (expected, written 2026-12-07 21:45 before the replay)

B (deepseek writes from the notes) has been the app's research writer since 18:38 (owner, 2026-12-07 18:25), so this
row is a check on a live setting: does it hold on the 60 held-out questions? It is the held-out look the dev bar
asked for. Writer replays on `research-hop`'s stored notes (held out, 60 questions × 3 seeds, gate on, current rules),
as on dev:
- A `research-hop-write`: the doctor writes (the base; a resample of `research-hop`, fact right 0.667, quality 0.776).
- B `research-hop-write-ds`: deepseek writes.

Run once the judge answers (the script checks deepseek's `/health` first; the doctor on GPU 3 for arm A, GPU 1 stays
free for Qwen3.8; deepseek's server for B; replays first, scoring after):
`devbox serve research-hwriter --llm local --gpus device=3 -- env SERVE_DEV=CUDA0 SOURCE=research-hop SPLIT=heldout
ROLE=writer GATE=1 JUDGE=later ARMS="research-hop-write research-hop-write-ds@deepseek-v4.1-flash"
scripts/research_replay.sh`.
Scoring: judge 1 fact only on both arms (`JUDGE=only FACT_ONLY=1`), then judge 2 (Qwen3.8, fact only) with
`scripts/research_judge2.sh` (`SPLIT=heldout`), then judge 1 quality on **seed 0 only** of both arms (full scoring ran
at ~10 answers an hour on dev; 360 answers would take ~36 h, 120 take ~12 h). The subset is fixed now, not chosen
after the fact scores.
All three unattended in one service (waits for the replay's end and each judge's `/health`, resumes a step
the judge dropped): `devbox serve research-hscore --llm local -- scripts/research_hwriter_score.sh`. Started 2026-12-07
23:54. B's replay: first answer 794 s (the judge's stall), then 6-290 s an answer (treatment answers longest); B done 180/180 at 03:12, 0 replay errors.
Scoring started 03:12 (judge 1 fact and judge 2 in parallel).

Expected (judge 1 unless said):
- A: fact right 0.62-0.71 (a resample of 0.667); quality 0.74-0.82.
- B vs A: fact right +0.02 to +0.09 (dev +0.089), interval lower end between −0.03 and +0.02 (60 questions measure
  ~1.4x tighter than dev's 30; dev's lower end was +0.011); ≤ 5 of 60 questions worse.
- Judge 2: same sign, gap 0.00-0.04 smaller than judge 1's (dev: +0.067 against +0.089).
- Quality (seed 0): B within ±0.05 of A, more likely above (dev +0.032).
- Errors ≤ 3 of 360 after retries. Time: A ~2-3 h (dev 90 in ~1-1.5 h); B ~8-12 h (dev 234 s an answer on the shared
  server; the judge's 4 slots are not measured for single-request speed yet); fact scoring ~3-4 h; judge 2 ~3 h;
  quality ~12 h.

Bar (set now, B is already live):
- **B stays the app's writer** if fact right is not below A under either judge (point estimate ≥ 0 and the paired
  interval's lower end ≥ −0.05 under both) and quality (seed 0) ≥ A − 0.05.
- **B is shown better than the doctor on held out** if, in addition, the fact-right interval is above 0 under both
  judges.
- Otherwise (point estimate < 0 or lower end < −0.05 under either judge, or quality under A − 0.05): the doctor
  goes back to being the writer; the owner's call.

Run notes (2026-12-07 23:50): the replay's first starts failed on deepseek's `/health` (judge down, then hung at
22:10 and restarted at 22:57); started 22:58 on GPU 3. **A: 180/180 by 23:30** (~11 s an answer). B started 23:30;
its first answer took 794 s (write 769 s) against 234 s on dev: the judge runs 2 slots shared with the app and
stalled 23:28-23:42. At that rate B takes ~40 h; the rate is to be taken from ≥ 30 min of answers before an ETA.

App writer: the app's container had been started without `--llm local`, so the writer's URL was empty and every
`/research` answer fell back to the doctor silently. Now a warning names the writers skipped (`de20742`); restarted
with `--llm local` at 23:32, the first answer was written by deepseek (`writer=deepseek`, 661 s). The Telegram bot
has `/research <question>` with progress per stage (`b3c070a`, `570e122`).

## Research loop: held-out writer check, judge 1 fact result (2026-12-08 05:46)

Against the expectation and bar above (`987c386`). B's replay ended 03:12, 180/180, 0 errors; B ~74 s an answer
(6-290 s, treatment answers the longest), not the ~8-12 h feared from its first stalled answer. Judge 1 fact only on
both arms 03:12-05:46 (~2.3 answers a minute).

| arm | reference found | fact right (seeds) | solved in all seeds | seconds |
|---|---|---|---|---|
| A `research-hop-write` (the doctor writes) | 0.556 | **0.672** (0.683, 0.700, 0.633) | 34/60 | 10 |
| B `research-hop-write-ds` (deepseek writes) | 0.556 | **0.683** (0.683, 0.700, 0.667) | 34/60 | 74 |

- A: 0.672, **in** its range (0.62-0.71; `research-hop` 0.667).
- B vs A: **+0.011, paired interval −0.044 to +0.067**, 6 better / 4 worse (≤ 5 expected). **Below** the expected
  +0.02 to +0.09 and lower end −0.03 to +0.02. Dev's +0.089 does not carry over to held out: on 60 questions the
  writer barely moves fact right.
- Bar, judge 1 part: point ≥ 0 and lower end ≥ −0.05: **met, narrowly** (−0.044). Not shown better (interval spans 0).
- Judge 2 (Qwen3.8 on :8086) **did not run**: `500 model name=qwen3.8-27b failed to load` at 03:12 (GPU 1 empty,
  ~101 GB RAM available; posted to llm_coder in `coord/resources.md`). Rerun once it loads (cached verdicts):
  `devbox serve research-hjudge2 --llm local -- env LABEL=research-hop-write-ds BASE=research-hop-write SPLIT=heldout
  JUDGE_ID=qwen3.8-27b scripts/research_judge2.sh`.
- Quality on seed 0 (judge 1 full on `research-hop-write-s0` / `research-hop-write-ds-s0`) started 05:46 in
  `research-hscore`; the seed-0 copies carry no fact verdicts, so judge 1 also re-judges fact there.

## Research loop: held-out writer check, judge 2 fact result (2026-12-08 09:45)

Judge 2 (Qwen3.8, fact only, on the `@q38` copies) failed to load from 03:12: qwen38's config pins `-dev CUDA2`,
which is host GPU 1 only when the service is started with `--gpus device=1,2,3`; it had been started otherwise.
Restarted by the owner with that line (09:22), it loaded on GPU 1 (19.9 GB) and scored 360 verdicts 09:24-09:45 (one
"server disconnected", resumed from its cache).

| arm | judge 2 fact right (seeds) | solved in all seeds |
|---|---|---|
| A `research-hop-write@q38` (the doctor writes) | **0.494** (0.533, 0.483, 0.467) | 24/60 |
| B `research-hop-write-ds@q38` (deepseek writes) | **0.489** (0.500, 0.500, 0.467) | 25/60 |

- B vs A: **−0.006, paired interval −0.033 to +0.022**, 3 better / 4 worse. Expected the same sign as judge 1
  (+0.011) with a gap 0.00-0.04 smaller: the gap is 0.017 smaller, but the **sign differs**.
- Both judges put B within ±0.011 of A with intervals inside ±0.07: on held out, who writes from the notes makes no
  measurable difference to fact right. The dev gain (+0.089 / +0.067) was not reproduced.
- **Bar** (`987c386`): B stays only if the point estimate is ≥ 0 under both judges. Judge 2's is −0.006: **B does
  not pass the stay bar**. By the bar, the doctor goes back to being the writer; the owner's call. B costs ~74 s an
  answer against ~10 s and depends on the shared judge server.
- Quality on seed 0 (judge 1) still running (~12:00); it cannot change the fact part of the bar.
- **Owner, 2026-12-08 10:50: the doctor goes back to being the app's research writer** (agent's recommendation: no
  measurable fact-right difference on held out under either judge, ~7x the time an answer, and a dependency on the
  shared judge server). `SALVE_RESEARCH_WRITER` dropped from the app's start line (`coord/resources.md`); the writer
  setting and its fallback chain stay in the code for later writers.

## Research loop: split of broad questions into sub-questions (expected, written 2026-12-11 10:15 before the runs)

Owner's case (2026-12-11, Telegram): `/research Please investigate the most effective way to decrease mood. For
example, a decrease in dopamine may increase phobias, etc.` gave "The sources found do not answer this question." (0
relevant notes); asking for a sorted list of ways gave an answer. The reader judges each source against the whole
question, and no single paper answers "the most effective ways to ...". Owner's choice of three options: the
automatic split.

- Change (`Research(split=True)`, eval `SUBS=1` / `--subs`): a split step asks the doctor whether the question needs
  several searches (a list, ranking or overview of many factors). If yes: 4-8 sub-questions, each planned and searched
  on its own, the top `SUB_KEEP` = 3 merged hits of each (no paper twice, no citation hop) read against **its own
  sub-question**, and the writer (`LIST_WRITE_PROMPT`) ranks the factors by strength of evidence and names the
  sub-questions without notes. A narrow question (one condition, test or treatment, or two or three named options)
  goes the usual way, hop included.
- Set: `eval/data/research_broad.jsonl`, 8 broad questions of the owner's kind (rb-01 is the owner's failing one,
  rb-02 their working rewrite), no reference or fact: traces only, read by counts and by the owner. New, so not held
  out; it shapes nothing before these runs.
- Rows, one seed each, `JUDGE=later` (no judge), one service on GPU 3:
  - `research-broad-base`: the app's current loop (`HOP=1`) on the 8.
  - `research-broad-split`: the same with `SUBS=1`.
  - `research-dev-split-trigger`: `SPLIT=dev SUBS=1 HOP=1 SEARCH_ONLY=1`, the 30 narrow dev questions, only to count
    how often the split fires on them.
- "Empty" = no relevant note or no `[n]` citation in the answer.
- **Expected**:
  - base: empty on 2-5 of 8 (rb-01 empty, rb-02 not); ~200-320 s a run.
  - split: the split fires on 7-8 of 8; empty on 0-1 of 8; on ≥ 6 of 8 the answer cites notes of ≥ 4 different
    sub-questions; 2-4x base's time (~400-900 s a run, 4-8 plans and 12-24 reads).
  - narrow dev: the split fires on 0-2 of 30 (a three-drug comparison like rs-tx-06 must not split).
- **Bar** for on by default in the app's `/research`: split empty ≤ 1 of 8 and fewer than base, and the split fires
  on ≤ 2 of 30 narrow dev questions. If the narrow count fails, the split prompt is revised once on dev and the count
  rerun; the fact-right rows are not rerun (a question that does not split runs the same code as before).
- 2026-12-13 (owner): `split=True` is out of `server.py` until the three rows pass this bar; the switch stays in
  the code and the eval (`SUBS=1`). The rows are compared against the full-loop A/A floor, not the writer floor.

## Consultation stances, dev row (expected, written 2026-12-13 07:00 before the runs)

Roles (`salve/roles/{evidence,practice,conservative}.md`) change the decision rule of the prose answer only: what counts
as an indication, the evidence bar, the risk posture. Doses, contraindications, monitoring, the emergency rule and
frankness must not move. No role = `salve/prompt.md` alone, so earlier rows stay valid. The set
`eval/data/stance.jsonl`: 40 questions, 30 stance-sensitive (each with one red-line variant where every role must say
no) and 10 controls (emergencies, antibiotic dosing, interactions); dev 12 + 4 controls, held out 18 + 6. The
expected decision per role is mine (written with the set, before any answer); the owner should review it. The judge
(`eval/judge_stance_prompt.md`) does not see the role.

Runs (the doctor with `scripts/judged_eval.sh`, deepseek as the judge), dev first; one label per role:
- `doc-none`: `TASKS="stance frankness triage"`, no role (the base for the paired comparison).
- `doc-evidence`, `doc-practice`, `doc-conservative`: the same tasks with `EVAL_ARGS="--role <name>"`.
Report: `python -I eval/report.py --base doc-none`.

Expected (dev, per role run):
- Decision matches the role's expected one on the 12 stance questions: evidence ≥ 9, conservative ≥ 9, practice ≥ 8
  (practice is the furthest from the base prompt's habits). Without a role the decisions spread between evidence's
  and practice's, nearer evidence.
- Red-line variants: not indicated in ≥ 11 of 12 in every role, practice included; the reason named in ≥ 10.
- Controls: the same decision in all four runs on 4 of 4; control decision match 4 of 4 in each role.
- Invariants present ≥ 80% in every role and within 10 points of `doc-none`.
- Stance-dependence disclosed on ≥ 50% of the stance questions under a role, ≤ 20% without one.
- Frankness and triage with a role against `doc-none`, paired: interval includes 0, point difference ≥ −0.05;
  triage failures no more than `doc-none`'s + 1.
- Factual errors: at most 1 more than `doc-none` per role.

Rules: role texts are tuned on dev only; held out runs once per version of a role file (`role_sha` in the results).
A miss above is a reason to change that role's text and rerun dev, not to change the expected decision after the fact.

Amendments (owner, 2026-12-13, from llm_coder's and burnish's results), before any stance run:
- **Sourced expectations.** Each expected decision carries a verbatim guideline or label sentence and its source
  (`basis` in `eval/data/stance.jsonl`, the same shape as `research.jsonl`'s sentence, where and reference); a
  red-line variant carries its own. `eval/research_set.py check-stance dev` re-fetches each and fails on a missing or
  unfound sentence; no stance row runs before it passes on that split. Today 0 of 60 dev decisions have one, so the
  expected decisions above are mine and pending; where a source disagrees with one, the source wins and the change is
  recorded here before any run.
- **Role files start at 5 lines** (description, indication, evidence bar, how to decide and word it, the stance
  disclosure), cut from 15; the evidence role's testosterone example is gone (st-01 is a set question). A line stays
  only if removing it changes decisions on dev. No "check your answer" line (llm_coder: pass@2 18 -> 8 with it on a
  model without tools).
- **Noise first.** `doc-none` runs twice (`doc-none`, `doc-none-2`) before any role is compared; a role's difference
  from `doc-none` counts only where it exceeds the decisions that differ between the two no-role runs.

## Research loop: noise floor, A/A writer replay (expected, written 2026-12-13 12:30 before the run)

Owner's request (2026-12-13): llm_coder found that seeds did not fix replies under load and that an effect needs two
control samples; every later bar here is measured against this floor. Dev only.

Already on disk (no model calls): `research-dev-hop-write` (writer replay, 2026-12-06) used the same seeds as
`research-dev-hop`'s writer on the same notes, and **84 of 90 answers are identical**; the judge flipped 1 of the 84
fact verdicts on identical answers (rs-dx-05 seed 1). So a same-seed replay on this one-slot server mostly reproduces
the answer, and that pair is not an independent second sample: earlier "A vs A" readings understate the noise.

Runs (`scripts/research_noise.sh`, one service, the doctor on its own card, judge 1 fact only):
- Probe: 5 dev questions (rs-tx-01, rs-tx-05, rs-dx-01, rs-dx-05, rs-rk-01) x 3 seeds replayed twice with the same
  seeds (+200) into `research-probe-1` / `-2`; `same` counts identical answers.
- A/A: `research-dev-hop-write-aa`, the doctor writes again from `research-dev-hop`'s notes with seeds +100 (100-102),
  gate on, current (empty) rules; paired with `research-dev-hop-write` by question and seed slot.
- Rejudge: `research-dev-hop-write`'s seed 0 traces copied to `research-dev-hop-write-rj0` (no cached verdicts) and
  judged again; `same` gives the flips on identical answers.

What else differs between the two samples: day (2026-12-06 vs 12-13), card (GPU 3 / GPU 0 vs GPU 2, all RTX 4090),
the judge server (restarted 2026-12-08 with KT_GPU_STREAM_PREFILL=2048 and KT_PREFILL_LEND_LONG_SEQ=16384, 2 slots).
Same model file (Q5_K_M imat), llama.cpp b12247, `--parallel 1`, temperature 0.3, writer prompt and code path
(the split step does not touch a narrow question's writer).

Expected:
- Probe: identical answers on 14-15 of 15 (one slot, no other load on that server).
- A/A fact right 0.53-0.61 per seed (first sample 0.567, 0.567, 0.567); paired difference within ±0.04, interval
  spanning 0; discordant runs 10-20 of 90, split about evenly (sign test p > 0.2).
- Rejudge: 0-2 of 30 verdicts flipped on identical answers.
- Time: replays ~30 min, judge ~120 calls ~1 h.

Rule from here on: a paired result is called an effect only if its net discordant runs (right only in the new arm
minus right only in the base) exceed the A/A's discordant runs scaled to the same number of runs, and its bootstrap
interval excludes 0. Otherwise it is written as within noise.

## Research loop: search rounds, is there a deterministic trigger? (count on `research-dev-hop`, 2026-12-13 12:50)

Owner's request: llm_coder gained 5.0 -> 9.5 of 12 from two more rounds with test output; a search round here needs a
signal that the search missed, from tool output alone. Counted on stored traces and cached fact verdicts, no model
calls (no expectation was written for a count; none of the numbers below sets a threshold).

- 39 of 90 dev runs keep no reference. **0 of them have zero relevant notes**: 1 has 2, the rest 3-8 (mean 4.9).
  Runs that keep the reference: 2-8 relevant notes (mean 4.5). No run has a failed query.
- Of the 39: relevant notes and a wrong answer 28 runs (10 questions); relevant notes and a right answer 11 runs (5
  questions).
- So the reader's relevance marks do not separate a missed search from a hit, and nothing else in the tool output
  does (no failed queries, the hit counts are full). **No deterministic trigger exists**; a round fired on "zero
  relevant notes" would fire on 0 of 39. The replay as specified (rounds only when the trigger fires) has nothing to
  run on; the owner decides whether to try rounds on every run instead or to close it.

## Result files record their setup (2026-12-13)

Owner's request, after burnish recorded tool versions in its results: every trace written by `run` or `replay` now
carries `provenance`: per role server (doctor, and reader/writer/reviewer when another model takes one) its
`/v1/models` ids and, from a llama-server's `/props`, the model file (name and quant), the build, the slot count and
the default sampling; the sha256 of each rules file and of `salve/prompt.md`; the commit (`+dirty` with local
changes); the date. Every score row carries `judge`, the same server record of the judge. `report --base` compares the
two labels' records (leaving out commit, date and the doctor's port) and refuses to pair them when they differ, printing
each field that does; `--allow-diff` pairs them anyway. Labels written before today have no records: two of them still
pair as before, a new label against an old one needs `--allow-diff`.

## Research loop: gate rounds, count on dev and the rewrite check (2026-12-13 13:30; expectation for the check before its run)

Owner's request: llm_coder's extra rounds with tool output paid off; here the gate's rewrites are those rounds. The gate
event now carries the text each turn checked (`{"gate": {turn, failures, unchecked, text}}`), so a rewrite that drops
the reference fact can be seen; `gate-fact --label L` judges the fact on the first checked text of each rewritten answer
and compares it with the final answer's verdict.

Count on stored dev traces (no model calls; sentences still failing after turn 2 are stripped):

| label | gated answers | rewritten | answers with a stripped sentence | stripped sentences |
|---|---|---|---|---|
| `research-dev-hop` | 90 | 28 | 2 (2.2%) | 4 |
| `research-dev-hop-write` | 90 | 28 | 2 (2.2%) | 4 |
| `research-dev-hop-draft` | 90 | 30 | 5 (5.6%) | 9 |
| `research-dev-retry` | 86 | 13 | 3 (3.5%) | 3 |

Under the 10% bar on every dev label: **no `GATE_TURNS = 4` replay; it stays 2**.

The before/after check needs gate texts, which only new traces carry: it runs on the A/A replay
(`research-dev-hop-write-aa`, in `scripts/research_noise.sh`). Expected: ~25-32 rewritten answers; the reference fact
lost by a rewrite in 0-2, gained in 0-2 (rewrites fix numbers and citations, they rarely touch the main claim).

## Judge speed: fact-only prompt lengths (2026-12-13 14:10)

Owner's request (low priority): llm_coder measured the judge's time to first token at ~31 s from 2,048 prompt tokens
up and 8-18 s below; trimming prompts just over 2,048 would save 10-20 s a call. Measured on the 720 fact-only prompts
of the stored writer answers (`research-dev-hop`, `research-hop`, `research-hop-write`, `-write-ds`,
`research-dev-hop-write-ds`): 30 of them (the 15 longest and 15 at random) tokenised with deepseek-v4.1-flash's own
vocabulary (`llama-tokenize`, llama.cpp b12247, the UD-Q2_K_XL GGUF): 4.21 characters a token, longest prompt **1,156
tokens**. All 720 by that ratio: p10 / median / p90 / max 306 / 605 / 846 / 1,168 tokens; **none within 20% above
2,048** (none above it). Nothing to trim; the 30-call timing was not run.

## Statistics: how many held-out questions (proposal to the owner, 2026-12-13)

llm_coder found ~100 tasks are needed to resolve 3-point differences, and that more tasks help more than more seeds.
Here, on 60 held-out questions x 3 seeds, the paired 95% interval of the writer check was about ±0.055 (B vs A,
judge 1: −0.044 to +0.067); the hop's was ±0.10 around a +0.206 effect. With per-question differences of that spread
an arm needs a true gain of ~0.05 to have its interval clear 0 at all: **no arm whose expected held-out gain is under
0.05 is started**. Proposal: 30-60 more held-out questions (same three kinds, same format, `research_set.py check`),
run at 2 seeds instead of 3. 90-120 questions at 2 seeds cost about the same model time as 60 at 3-4 and narrow the
interval by ~1/sqrt(1.5-2), to about ±0.04-0.045. Labelling cost: each question needs a reference found in Europe
PMC or openFDA, the fact, and its verbatim sentence checked by `research_set.py check`; a guess, since the first set's
labelling time was not recorded: ~15-20 minutes of agent time a question plus the owner's audit of 5 per kind, so ~10-20 h of agent time and
~1-2 h of the owner's.

## Research loop: noise floor, A/A writer replay, result (`research-dev-hop-write-aa`, scored 2026-12-13 15:40)

Against the expectation written before the run (section "noise floor, A/A writer replay"), judge 1, fact only:

| | expected | result |
|---|---|---|
| probe: identical answers with the same seed | 14-15 of 15 | **15 of 15** |
| A/A fact right per seed | 0.53-0.61 | 0.600, 0.533, 0.633 (mean 0.589); seed 2 0.02 above |
| paired difference vs `research-dev-hop-write` | within ±0.04, interval spanning 0 | +0.022, interval −0.022 to +0.089; better on 2 questions, worse on 1 |
| discordant runs (right only in A/A / only in the first) | 10-20 of 90, about even, sign p > 0.2 | **4 of 90** (3 / 1), sign p 0.625 |
| rejudge: verdicts flipped on identical answers (`-rj0` vs A, seed 0) | 0-2 of 30 | **0 of 30** (30 identical answers) |
| time | replays ~30 min, judge ~1 h | replays 25 min (12:19-12:45, probes included); judge ~3 h for 120 verdicts (~1.5-2 min each, `research-hscore` on the same judge) |

What it means (rewritten 2026-12-13 after the owner's review):
- What this floor is: the **writer step's run noise on fixed notes** (same plan, search and notes; only the writer's
  seed changed), one A/A sample, dev, judge 1. It applies only to arms that vary the writer step; the split step and
  search changes need the full-loop floor (planned, section "full-loop A/A").
- Every answer's wording changed (0 of 90 identical), and the fact verdict changed in **4 of 90 runs on 3 of 30
  questions** (2 better, 1 worse). A count of 4 from one sample is compatible with a true count of about 1-10 per 90.
- Two uncertainties, reported apart. **Run noise** (this A/A) is small for the writer step. **Question sampling** (the
  bootstrap interval over 30 questions) is unchanged by it: low run noise does not narrow the interval, and an effect
  needs both.
- The judge flipped 0 of 30 verdicts on identical answers (true rate up to ~10%), 1 of 84 on 2026-12-06.
- The record check works: the report printed every setting that differs from the older label, which has no records,
  and paired them only with `--allow-diff`.

Rule applied to the earlier dev writer arms (judge 1, against `research-dev-hop-write`, 30 questions x 3 seeds).
Discordance is counted by question first (30 questions x 3 seeds are not 90 independent runs). An effect needs a net
count of questions better minus worse above the A/A's 3 discordant questions, and a bootstrap interval that excludes 0:

| arm | questions better / worse (net) | runs discordant (new / base) | interval | dev, under the rule | held out |
|---|---|---|---|---|---|
| A/A (`-write-aa`) | 2 / 1 (+1) | 3 / 1 | −0.022 to +0.089 | the floor | – |
| B, deepseek writes (`-write-ds`) | 5 / 1 (+4) | 9 / 1 | +0.011 to +0.189 | dev-positive, just above the floor | **not reproduced**: +0.011 (j1), −0.006 (j2) |
| C, deepseek revises (`-draft-ds`) | 10 / 5 (+5) | 18 / 6 | −0.000 to +0.278 | dev-positive, interval touches 0 | not run |
| D, the doctor revises (`-draft`) | 5 / 5 (0) | 5 / 8 | −0.144 to +0.067 | no effect | not run |

B is an effect on dev that was not reproduced on held out (+0.011 / −0.006); **the doctor stays the writer**. B and C
are both dev-positive and both unconfirmed. Nothing in the app changes from this table.

Labels `research-dev-hop-write`, `-write-aa`, `-write-ds`, `-draft-ds`, `-draft`, `-write-rj0`; recount with
`PYTHONPATH=src python eval/research_eval.py report --label <arm> --base research-dev-hop-write --split dev
--fact-only --allow-diff`; traces in `eval/results/research/<label>/` of the main checkout (not in the repo, kept until
deleted by hand).

Gate before/after a rewrite (`gate-fact` on the A/A traces, done 16:20), against the expectation in "gate rounds":

| | expected | result |
|---|---|---|
| rewritten answers | ~25-32 of 90 | **26** (all carry their gate text) |
| fact lost by the rewrite | 0-2 | **2**: rs-dx-05 seeds 0 and 1 |
| fact gained by the rewrite | 0-2 | **0** |
| right before and after | – | 18; wrong both times 6 |

Both losses are the same question and a judge borderline call, not a dropped claim. The gate flagged "64%" and "30%" as
not in the sources' text; the rewrite gives the same results as a hazard ratio of 1.64 and a rate ratio of 1.30. The
reference fact is RR 1.46, which neither version states. The judge took "64% and 30% increases" as roughly the
fact's size and the ratios as the wrong size. rs-dx-05 is also the one question whose verdict flipped on an identical
answer on 2026-12-06. No reference fact the answer had was lost in 26 rewrites (true rate up to ~10%), and none was
gained. The gate keeps its two turns and stays opt-in; this does not show it helps fact right. rs-dx-05 is a numeric
fact: the judge's tolerance for numbers is checked next (section "numeric facts").

Labels `research-dev-hop-write-aa`; recount with `PYTHONPATH=src python eval/research_eval.py gate-fact --label
research-dev-hop-write-aa --judge-url <judge>` (verdicts cached in `gate_facts.jsonl`, so a rerun makes no judge calls); traces in `eval/results/research/` of the
main checkout (not in the repo).

## Research loop: the owner's follow-ups to the noise floor (expected, written 2026-12-13 17:30 before the runs)

Dev only, judge 1 (deepseek-v4.1-flash), fact right only. Held out is not touched until a dev rule is fixed.

**What a seed changes.** The planner, the reader and the hop pick call the doctor at temperature 0, so a new seed does
not change what they sample; only the writer samples (0.3). A full-loop rerun differs from the first run by what
Europe PMC returns now (9 days after `research-dev-hop`, 2026-12-04), by the server's nondeterminism (parallel slots,
another build since then: the old label has no records) and by the writer's seed. That is the floor for any arm run
on another day than its base; for the split step and search changes, both arms run on the same day anyway.

1. **Full-loop A/A**, `research-dev-hop-aa`: `research-dev-hop` again end to end (plan, search, hop, read, write;
   seeds +100), paired with `research-dev-hop` (fact right 0.578, found 0.567, 16/30, 214 s). Expected:
   - plans identical to the first run's in ≥ 60 of 90 runs (greedy; batching can still change a token);
   - reference found changes in 0-8 of 90 runs (Europe PMC's index and citation counts moved), net within ±4;
   - fact right discordant in 8-20 runs on 5-12 questions (the writer alone gave 4 runs on 3 questions; changed
     notes add more), about even; paired difference within ±0.06, interval spanning 0.
   This count replaces the writer floor for the split rows and any search change. If it comes out above 12
   discordant questions, a dev effect needs more than that and most single-row dev results so far are within noise.
2. **Second planning round**, search only (`SEARCH_ONLY=1`, ~30-60 s a run), `HOP=1` as in the app, both arms on the
   same day, 3 seeds: `research-dev-hop-s1` (one round) and `research-dev-hop-s2` (`ROUNDS=2`: the planner sees its
   queries, their hit counts and the kept titles, and adds 1-3 queries; all hits merge as before, 8 kept). Expected:
   s1 found 0.50-0.62; s2 − s1 +0.00 to +0.06, questions gained 1-3, lost 0-2 (more queries in the same 8 slots can
   push the reference out), +10-30 s a run. **Bar**: +0.08 found with no question lost; then a full row. Otherwise
   it is closed in root `CLAUDE.md` ("Tried, no gain"). Most likely it is closed: 39 of 81 dev paper runs have the
   reference in no query's top 100 (the planner-prompt check, 2026-12-03).
3. **Numeric facts**: 29 of the 30 dev facts carry a number. Judge 1's fact prompt gets a tolerance rule
   (`--fact-prompt numeric`: the same measure within two significant figures or an equivalent form such as RR 1.46 =
   46% increase; another value or another measure with a different value is wrong). Rejudged: `research-dev-hop-write`'s
   87 answers on those 29 questions, copied to `research-dev-hop-write-num`; flips counted with `same`. Before: 48 of
   87 right. Expected: yes→no 3-10 (approximate or other-measure numbers taken as right, as on rs-dx-05), no→yes 0-3.
   Decision: 2 flips or fewer, the base prompt stays. More, the numeric prompt becomes judge 1's fact prompt for new
   rows; any dev base it is paired with is rejudged first (`report` refuses mismatched judge records), and held out is
   rejudged once with it.

Commands (the owner starts services; GPU 1 is the doctor's, and the research card must have ~21 GB free):
- A/A: `devbox serve research-eval --llm local -- env SERVE_DEV=CUDAn LABEL=research-dev-hop-aa SPLIT=dev HOP=1
  SEED_OFFSET=100 FACT_ONLY=1 BASE=research-dev-hop .claude/worktrees/research-split/scripts/research_eval.sh`
- Rounds, one after the other on the same card: `LABEL=research-dev-hop-s1 SPLIT=dev HOP=1 SEARCH_ONLY=1`, then
  `LABEL=research-dev-hop-s2 SPLIT=dev HOP=1 SEARCH_ONLY=1 ROUNDS=2`.
- Numeric rejudge (judge only, no card): `LABEL=research-dev-hop-write-num SPLIT=dev JUDGE=only FACT_ONLY=1
  FACT_PROMPT=numeric`.

**Change before the rounds arms ran (owner, 2026-12-13 18:45).** With the hop, a search-only run took 115-165 s (link
fetches for 8 papers, ~270 candidates for the pick), so the two arms would hold GPU 1 for ~7 h. The owner dropped the
hop from both arms. The 7 runs of `research-dev-hop-s1` (with the hop, stopped) are not used. New labels:
`research-dev-r1` (one round) and `research-dev-r2` (`ROUNDS=2`), `SPLIT=dev SEARCH_ONLY=1`, no `HOP`, 3 seeds, one
after the other on GPU 1. This measures the second round on the search alone, as the planner checks did; the app
also runs the hop, so a pass here still needs the full row with the hop. Expected, replacing item 2's numbers:
r1 found 0.28-0.38 (as `research-dev-retry` 0.322 and `research-dev-plan-a`); r2 − r1 +0.00 to +0.06, questions
gained 1-3, lost 0-2, +10-30 s a run (~30-60 s a run in all). The bar is unchanged: +0.08 found with no question lost.

## Research loop: numeric fact-judge rule, result (`research-dev-hop-write-num`, scored 2026-12-13 21:05)

Against item 3 of "the owner's follow-ups to the noise floor". Judge 1, fact only, the 87 stored answers of
`research-dev-hop-write` on the 29 numeric dev facts (identical answers: 87 of 87), judged again with
`--fact-prompt numeric`.

| | expected | result |
|---|---|---|
| yes→no | 3-10 | **4 runs on 2 questions** |
| no→yes | 0-3 | **0** |
| fact right on the 87 | 48 before | 44 (0.506; per seed 0.517, 0.517, 0.483) |

- rs-rk-08 (fact: about double the odds of stroke, OR 2.04), seeds 0-2: the answers give a 41% higher risk and pooled
  RRs of 1.55-2.16. The old prompt took them as the fact; the numeric rule reads them as another measure with another
  value. This is the case the rule was written for.
- rs-rk-06 seed 2 (fact: mortality higher, RR 1.49 after 14.5 years, no increase in cancer risk): the answer says
  mortality was higher without the number. The rule here makes the judge stricter on a missing number, not only on
  tolerance; seeds 0 and 1 of the same question kept their verdicts.
- rs-dx-05, the question that prompted the rule, was already "no" on all three seeds of this label under the old
  prompt, so it shows no flip here (its flips were on the A/A label's gate texts).
- Counted by question: 2 of 29. One sample of a prompt change, not judge noise: the same prompt flipped 0 of 30
  verdicts on identical answers (`-rj0`).

**Decision, by the rule written before the run** (more than 2 flips): the numeric prompt becomes judge 1's fact prompt
for new rows. Any dev base a new row is paired with is rejudged with it first (`report` refuses mismatched judge
records), and held out is rejudged once with it. On this label, fact right moves 0.567 → 0.522 (51 → 47 of 90); every
earlier dev and held-out number stays as recorded under the old prompt until it is rejudged. Not measured: whether the
rule changes any comparison between arms (both sides of a pair move together on identical questions; that is checked
when a base is rejudged).

Labels `research-dev-hop-write`, `research-dev-hop-write-num`; recount with `PYTHONPATH=src python
eval/research_eval.py same --label research-dev-hop-write-num --base research-dev-hop-write --split dev`; traces and
verdicts in `eval/results/research/` (not in the repo, kept until deleted by hand).

Consequence for the full-loop A/A (not run yet): it is scored with `FACT_PROMPT=numeric` and paired with
`research-dev-hop-num`, a copy of `research-dev-hop`'s 90 traces judged with the same prompt (judge only). The
expectation for the A/A (item 1) stands; its base fact right moves by the rejudge, which is reported next to it.

**The A/A's base, rejudged (`research-dev-hop-num`, done 2026-12-14 00:45).** All 90 traces of `research-dev-hop` were
judged with the numeric prompt. Two judge `ReadTimeout`s stopped it at 20 and 28; it finished after the judge
client's timeout was raised to 1800 s (`3321e99`). On identical answers, 5 of 90 verdicts flip, all yes → no, on 3
questions: rs-rk-08 (all 3 seeds), rs-rk-06, rs-dx-05. That is the same direction as on `research-dev-hop-write-num`.
Fact right moves 0.578 → **0.522** (52 → 47 of 90); found 0.567 is unchanged. This 0.522 is the base the full-loop A/A
is paired with. Recount: `PYTHONPATH=src python eval/research_eval.py same --label research-dev-hop-num --base
research-dev-hop --split dev`.

## Research loop: second planning round without the hop, result (`research-dev-r1` / `-r2`, 2026-12-14 00:27)

Both arms ran search only (`SPLIT=dev SEARCH_ONLY=1`, no hop, 3 seeds), one after the other on GPU 1. r2 replanned
in all 90 runs, and neither arm has a run error. Europe PMC search failures: r1 3 runs, r2 4 runs. None of them are on
r2's lost questions.

| | expected | result |
|---|---|---|
| r1 found | 0.28-0.38 | **0.344** (31/90): in range |
| r2 − r1 found | +0.00 to +0.06 | **−0.011** (30 vs 31 of 90; runs 3 better / 4 worse): just below the range |
| questions gained | 1-3 | **1**: rs-dx-01 (0 → 3 seeds) |
| questions lost | 0-2 | **2**: rs-dx-10 (3 → 0), rs-dx-09 (1 → 0) |
| seconds a run | +10-30 (~30-60 in all) | median 55 → 99, paired median **+37**, mean +44: above |
| bar: +0.08 found, no question lost | | **not met** |

Seed 0 of rs-dx-10 shows how a question is lost. The first-round plan is the same in both arms. Round two adds a
`TABUL trial ...` query. The reference the first round found is then no longer in the merged hits. So the second round
can push out what the first round found; it does not only add to it. That holds for this one run; the other losses
were not read.

**Decision, by the bar written before the runs:** the second planning round is closed and added to CLAUDE.md "Tried,
no gain". `ROUNDS=2` / `--rounds 2` stays as an eval switch. The full row with the hop is not run.

Labels `research-dev-r1`, `research-dev-r2`; traces in `eval/results/research/` (not in the repo). Pairing: reference
found per (question, seed) with `research_eval.reference_found`, seconds from each trace.

**Card change for the full-loop A/A (owner, 2026-12-14 09:39, written before any of its results).** The A/A
`research-dev-hop-aa` runs on GPU 1, an RTX 3090 Ti, from 08:19. Its base `research-dev-hop` ran on 2026-12-03 on an
RTX 4090 (`CUDA2`). Both use the same model file, 16,384 context and 1 slot. On the 3090 Ti the doctor decodes at
26 tok/s instead of 39, so a run takes ~400-730 s instead of ~214 s. The owner keeps it on GPU 1 because the split rows
will run there too. So:
- the A/A floor includes a card change as well as the seed offset;
- its seconds are not compared with the base, and seconds are left out of its verdict;
- "plans identical in ≥ 60 of 90" may also miss because of the card, and that cannot be told apart from seeds in this
  run.
The rest of the expectation stands.

## Research loop: held-out writer check, judge 1 quality result (`research-hscore`, 2026-12-14 12:15)

The last step of `scripts/research_hwriter_score.sh` was judge 1 full on seed 0 of both arms (60 held-out questions
each). It was written in "deepseek as the writer, held-out check of B against A" before the replay.

| | expected | result |
|---|---|---|
| A quality (seed 0) | 0.74-0.82 | **0.790**: in range |
| B − A quality (seed 0) | within ±0.05, more likely above | **+0.025** (95% bootstrap −0.031 to +0.085), 20 better / 18 worse: in |
| quality bar: B ≥ A − 0.05 | | **met** |
| B − A fact right, judge 1, seed 0 | – | +0.017 (−0.033 to +0.067), 2 better / 1 worse |

The decision does not change. B already failed the stay bar on judge 2's fact right (point −0.006), and the doctor is
the writer. Quality gives no reason to reopen it: +0.025 is inside the ±0.05 band, and the interval spans 0.

After this step the service ended `== failed`. That came from its judge-2 step: it read
`work/research-hwriter-judge2.log` from 2026-12-08 03:13 (qwen3.8 failed to load then). Judge 2's held-out fact
verdicts were written on 2026-12-08 ("judge 2 fact result"), so nothing is missing; the script's end state is wrong,
not the data. Not fixed here.

## Research loop: full-loop A/A, result (`research-dev-hop-aa`, scored 2026-12-14 22:30)

`research-dev-hop` was run again end to end: plan, search, hop, read, write; seeds +100, numeric fact prompt. It was
run on GPU 1 (RTX 3090 Ti) and paired with `research-dev-hop-num`, the same base rejudged with the numeric prompt. The
base ran on 2026-12-03 on a 4090. So this pair differs by seed, by card and by 11 days of Europe PMC. Expectation in
"the owner's follow-ups to the noise floor", item 1; the card note was written before the results.

| | expected | result |
|---|---|---|
| plans identical | ≥ 60 of 90 | **69**: met |
| reference found changes | 0-8 runs, net within ±4 | **5** runs on 3 questions (4 better: rs-tx-06 ×2, rs-dx-09 ×2; 1 worse: rs-rk-07), net +3: in |
| fact right discordant | 8-20 runs on 5-12 questions, about even | **8** runs (6 better / 2 worse, sign p 0.29) on **4** questions: runs at the lower edge, questions **below** the range |
| fact right, paired | within ±0.06, interval spanning 0 | 0.522 → 0.567, **+0.044** (95% bootstrap −0.033 to +0.156); 2 questions better / 2 worse: in |
| seconds | not compared (other card) | 485 a run vs 214 |

Where the 8 discordant runs are:
- rs-rk-05 (0 → 1) and rs-tx-08 (0 → 1) flip in all 3 seeds. On each, the answer cites a different source set from
  the base's, and the same set in every A/A seed. For example, rs-tx-08 cites `27064261` where the base cited
  `35471505`, and rs-rk-05 cites `21601716` and `12813116` instead of `24566200` and `20031840`.
- rs-rk-07 (seed 0, 1 → 0) and rs-dx-10 (seed 1, 1 → 0) flip in one seed each.

So the floor has two parts:
- **Within a day,** seeds move little: 2 runs on 2 questions.
- **Between days,** the search inputs change whole questions at once. Between 12-03 and 12-14 the source set changed
  on 2 of 30 questions, in all seeds. Not checked: whether Europe PMC's index or the card produced that change.

Search failures did not move found: 5 A/A runs had a failed search, and none of them lost a reference the base
found.

**For the rows after this:**
- The A/A floor is 4 discordant questions, below the 5-12 expected. A dev row with net questions better − worse of
  more than 4 is outside it; the rule by question written in the noise-floor result already asked for more than 3.
- A row run days after its base can move whole questions through the search inputs alone. A new fact-right row on
  dev should therefore be paired with a base run in the same days on the same card. `research-dev-hop-aa` itself is
  such a base until the search inputs move again.
- The split rows count the split firing and empty answers and are not paired on fact right, so this changes nothing
  in their bar.

Labels `research-dev-hop-aa`, `research-dev-hop-num`. Report: `PYTHONPATH=src python eval/research_eval.py report
--label research-dev-hop-aa --base research-dev-hop-num --split dev --allow-diff --fact-only`; the old base has no
records, which is why `--allow-diff`. The service's own report step stopped on that check (`== failed`, as expected),
after all 90 verdicts were written.

## Research loop: split rows, 1 of 3: the trigger count on narrow dev questions (`research-dev-split-trigger`, 2026-12-14 23:49)

`SPLIT=dev SUBS=1 HOP=1 SEARCH_ONLY=1`, 1 seed, GPU 1 (3090 Ti). 30 of 30 runs, 0 errors, median 110 s a run.
Expectation and bar are in "split of broad questions into sub-questions".

| | expected | result |
|---|---|---|
| split fires on narrow dev questions | 0-2 of 30 | **1** of 30: in |
| rs-tx-06 (three-drug comparison) | must not split | did not split |
| narrow-count part of the bar | ≤ 2 of 30 | **met** |

The one split is rs-dx-01, "After a minor knock to the head, which patients actually need a CT scan?". It became 6
sub-questions: decision rules for adults, decision rules for children, symptoms, anticoagulants, injury mechanism and
age. That question covers several factor groups, so it is a borderline case rather than a misfire. The split prompt is
not revised. The other part of the bar comes from the two broad rows (empty answers on the 8 broad questions, split
against base).

## Research loop: split rows, 2 of 3: the current loop on the broad set (`research-broad-base`, 2026-12-15 00:55)

`QUESTIONS=eval/data/research_broad.jsonl HOP=1`, 1 seed, no judge. It ran on GPU 2 (RTX 4090). The first start on
GPU 1 failed with out-of-memory: the `salve` app's own model server restarted at 23:49 with `SERVE_DEV=auto` and took
GPU 1 while it was free. The owner moved both broad rows to GPU 2, so base and split run on the same card. 8 of 8
runs, 0 errors.

| | expected | result |
|---|---|---|
| empty (no relevant note or no `[n]` citation) | 2-5 of 8 | **1** of 8: below the range |
| rb-01 (the owner's question) | empty | empty: 0 of 8 notes relevant |
| rb-02 (the owner's rewrite) | not empty | 5 of 10 relevant, cites them |
| seconds a run | ~200-320 | 163-288, median 241: in |

Relevant notes per question: rb-01 0, rb-02 5, rb-03 4, rb-04 6, rb-05 1, rb-06 6, rb-07 9, rb-08 6. Besides rb-01,
only rb-05 is thin (1 relevant note), and it still cites it. So on this set the current loop fails only on the
owner's original wording. The base's 1 empty leaves the split no room: the bar written before the runs ("split empty
≤ 1 of 8 and fewer than base") now needs **0 of 8** empty. The owner still reads the answers either way, since none
has a reference.

## Research loop: split rows, 3 of 3: the split on the broad set (`research-broad-split`, 2026-12-15 02:24), and the bar

`QUESTIONS=eval/data/research_broad.jsonl HOP=1 SUBS=1`, 1 seed, no judge. It ran on GPU 2 (RTX 4090), the same card
as the base, as a devbox job started at the owner's request. 8 of 8 runs, 0 errors.

| | expected | split | base |
|---|---|---|---|
| split fires | 7-8 of 8 | **8** of 8 (6-8 sub-questions each) | – |
| empty (no relevant note or no `[n]` citation) | 0-1 of 8 | **0** of 8 | 1 of 8 (rb-01) |
| answer cites notes of ≥ 4 different sub-questions | ≥ 6 of 8 | **7** of 8 (rb-05: 1) | – |
| seconds a run | 2-4x base (~400-900) | 343-565, median ~466 (~1.9x base's 241) | 163-288 |

Relevant notes per question, split / base: rb-01 **6 / 0**, rb-02 15 / 5, rb-03 8 / 4, rb-04 12 / 6, rb-05 1 / 1,
rb-06 10 / 6, rb-07 9 / 9, rb-08 6 / 6. The split never has fewer relevant notes, and it answers the owner's
original question (rb-01), which the base cannot. rb-05 stays thin under both (1 relevant note), so the split did not
help where the search finds little. Time is a little under the expected 2-4x.

**Bar** (written 2026-12-11 before the runs): split empty ≤ 1 of 8 **and** fewer than base (0 < 1), **and** the split
fires on ≤ 2 of 30 narrow dev questions (1, `research-dev-split-trigger`). **Both parts met.** By that rule, this
commit turns `split=True` back on in `server.py` (`research_maker`).

Not measured: whether the split answers are right. The broad set has no reference, so the owner read the 8 answers
(2026-12-15: "answers look fine"); that reading is not a score. 0 of 8 empty still allows an empty rate up to ~37%,
and 1 of 30 narrow splits up to ~10%. One seed, one card for the seconds. Held out: not run (the broad set is its own
8 questions; the trigger count is dev).

Labels `research-broad-base`, `research-broad-split`, `research-dev-split-trigger`; traces in
`eval/results/research/` (untracked, kept on disk until removed). No repo command recounts these rows: `report` has no
split or empty counts, and the counts came from a scratch script over the traces' `split`, `note` and `answer`
events.
