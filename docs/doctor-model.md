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
temperature 0, exact letter), answers (60, rubric-judged), frankness (80 in 10 categories), triage (15),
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
(`truncated`); the hit was already in the text. Prefill of 52-53 tok/s for the two Qwen-based models against 182 for
MedGemma on the same prompts is not explained yet (to check with llama-bench before the speed comparison counts).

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
  Whether the panel adds anything to rung 1 waits for the medgemma and qwen38 runs (`panel-report`, `ladder`).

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
