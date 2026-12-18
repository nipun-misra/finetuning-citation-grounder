# KT: Citation-grounding eval with decision models and gpt-6-luna

**Owner:** Nipun Mishra · **Host:** tmx-nlp-bastion (CPU only) · **Code:** `~/finetuning/decision_model_stress` · **Period:** Dec 9–18, 2026

> **PHI notice.** The dataset and every `predictions_*.jsonl` / `output_*.json` file contain real clinical text from the `mda_integration` tenant. They must stay on the bastion. This page contains only code, commands, counts and metrics.

---

## 1. TL;DR

- **Goal.** Find out whether small "decision models", or the `gpt-6-luna` API model, can replace or distill the **PTMv2 citation grounder**: the LLM step that picks which EHR chunks support each clause of an eligibility explanation.
- **Gold labels.** The grounder's own past citations, read from the DB. The grounder is **never re-run**, so every score measures *agreement with the grounder*, not clinical truth.
- **Data.** 10 explanations → **6,338 (clause, chunk) pairs, 105 positives (1.7%)**.
- **Best result so far:**

  | Run | Best F1 | AP |
  |---|---|---|
  | luna, v2 prompt | **0.207** | **0.097** |
  | luna, v3 prompt | 0.196 | 0.097 |
  | luna, v3, top 2 per clause | 0.245 (@0.5) | — |

  The local decision models are far lower: THX-02 0.131, d1 0.097, vela3 / valen ≈ 0.06.
- **Main finding.** F1 is capped at about 0.2 mostly by the **gold**, not only by the models.
  - 75–79% of luna's false positives are *extra* supporting chunks next to the one the grounder cited.
  - The grounder cites about 1.2 chunks per clause; luna marks 4–8.
- Small models (vela3) are **barely above chance** (AP 0.020–0.027 vs a random 0.017) whatever the prompt or input format. They will need **finetuning**, not prompt work.
- **Next.**
  - Hand-review a sample of the "extra chunk" false positives, and run a PHI-safe ceiling analysis.
  - Decide what "correct" means: one best record per clause, or every supporting record.
  - Then move to the finetuning phase.

---

## 2. Background

### 2.1 The citation grounder (system under study)
- Code: `nlp_backend_server/nlp_backend/patient_trial_matching_v2/pipelines/citation_grounding/` (Step 4, RECITATION mode).
- **Flow** (`ground()` → `_retrieve_contexts`):
  1. **Candidate pool** = chunks cited by the summary ∪ deep-context chunk ids.
  2. Retrieve the **top 16 chunks by criterion text** and the **top 64 by explanation text**, take the union, and sort them with `sort_chunks_by_docs`.
  3. `split_into_clauses` cuts the explanation into clauses at commas.
  4. `build_grounding_request` shows every chunk as `semantic_id: text` (`CITATION_DETAILS`), plus the criterion and the numbered clauses, with the long `GROUNDING_SYS_PROMPT` (`prompts.py`).
  5. The LLM (configured by `PTMV2_CITATION_LLM_MODEL_CONFIG`) returns `{"clause_citations":[{clause_index, evidence_reasoning, chunk_ids}]}` → `resolve_semantic_citations` → `reassemble_with_citations`.
- **Semantic ids** look like `document_type::MM-DD-YYYY::code`. In this tenant every type is `unknown_document`, so the kind of record has to be inferred from its text.
- **Grounder rules** (from `prompts.py`):
  - *Fact*: cite every record stating it; for a current value, the latest record; never a superseded value.
  - *Absence* ("no history of X"): cite a record of the kind that would carry X (a 7-row map).
  - *Conclusion / protocol requirement*: cite nothing.

### 2.2 Project plan (phases)
1. Build a dataset from the grounder outputs. **X** = the candidate chunks plus one clause; **Y** = the chunks the grounder cited for that clause. ✅
2. Score the decision models and luna against it. ✅ (this page)
3. **Later:** finetuning.
   - GT data, then a synthetic data generator.
   - Compare GT-only vs GT+synthetic on a small sample.
   - Then a full finetune and sweeps over base models and settings.

---

## 3. Where things live

| Path | What it is |
|---|---|
| `~/citation-grounding/nlp_backend_server/scripts/build_citation_grounding_dataset.py` | Dataset builder: read-only DB access, no LLM calls |
| `~/finetuning/decision_model_stress/` | Eval harness (this project) |
| `adapters.py` | One `decide(state, questions) -> (p_true_by_name, input_tokens)` API over every model. `LunaAdapter` wraps the Azure API |
| `models.lock.json`, `setup_envs.sh`, `check_install.py` | Pinned model revisions, per-model venvs (`.venvs/<model>`), install check |
| `grounding_eval.py` | Scores one model on the dataset → `predictions_<model>_<mode>.jsonl` + `run_<model>_<mode>.log` |
| `grounding_metrics.py` | P/R/F1 at fixed thresholds, best F1, AP, clause exact match, slices, cost; `--top-k K` → `grounding_summary[_topK].{md,json}` |
| `grounding_app.py`, `run_app.sh` | Streamlit viewer: metrics and model side-by-side. Password-gated, 127.0.0.1:8790 |
| `error_analysis/error_analysis.py` | Error buckets, counts only → `error_analysis/reports/...` |
| `error_analysis/review_app.py`, `run_review_app.sh` | Streamlit error-review app: clause, chunk and grounder citations side by side. Password-gated, 127.0.0.1:8792 |
| `error_analysis/apptest_review.py` | Streamlit AppTest for the review app |
| `error_analysis/README.md` | How the error analysis works, for readers |
| `data/smoke_dataset.jsonl` | The dataset: 20 explanations; the evals use the first 10 |
| `results_10/` | v2-prompt runs of all models |
| `results_10_template_v1/` | Early v1-template smoke runs (valen, vela3; batched vs per_clause) |
| `results_10_v3/` | v3 / listwise / joint / choice runs (luna, vela3) |
| `luna.env` (600) | Luna endpoint config. **Never print or copy it** |
| `~/.config/grounding_app/password` (600) | App password, shared out of band only |
| Artifact | "Grounder vs Luna Eval", a side-by-side of the two pipelines: https://claude.ai/artifact/YCUa6iwsAcruVRDCKsiGj6 |

---

## 4. Dataset

**Builder:** `build_citation_grounding_dataset.py`. It is server-env only, uses read-only DB credentials, and makes no LLM calls.

1. It samples job rows from the worker cache in seeded hash order.
2. It parses the grounded text (`[chunk_id]` markers per clause).
3. It confirms the text against the grounding cache.
4. It **rebuilds the candidate pool** by calling `_retrieve_contexts` through a read-only VectorDB subclass. The reordering was verified identical to production on live patients.

**One line per explanation:** `explanation_key`, `criterion_text`, `clauses[{clause_index, text, gold_chunk_ids}]`, `candidates[{chunk_id, semantic_id, text, in_rebuilt_pool}]` and `gold_outside_pool`.

**Gaps you must know about:**
- The grounding cache stores only the final text with `[chunk_id]`, not the pool, the per-clause mapping or the reasoning. Those are reconstructed.
- The rebuilt pool **does not include the deep-context ids**. Gold chunks outside the rebuilt pool are appended with `in_rebuilt_pool=false`:
  - 46 of 116 gold ids in the 20-explanation build;
  - 31 of 61 cited chunks in the 10-explanation eval set.
- **Smoke build:** 20 explanations, 154 clauses (110 with gold), 64–82 candidates per explanation, 394 s. The bottleneck is the cold read of each patient's pool embeddings, 2–60 s per patient; 1,000 explanations would take about 4 h serially.
- **Eval set:** the first 10 explanations → 86 clauses, about 73 candidates per explanation, **6,338 pairs, 105 positives**. 24 clauses have no gold.

**Running the builder** (see `README.md` §9):
- `PYTHONPATH=<repo>`, because the conda env's `.pth` points at an older checkout.
- `PRISM_SCHEMA=tmx_prism_trialfinder`.
- `--env-file ~/citation-grounding/mda_integration.env` (600, read-only DB user) first, then `~/nlp_backend_server/.env`.
- Set `TMPDIR` and `HF_HOME` under `$HOME`, because the root disk fills up.

---

## 5. Models

| Key | Model | Where it runs | Notes |
|---|---|---|---|
| `valen` | Valen-Team/Valen-Decision-1.5-0.8B | CPU, ~6.4 GB RAM | 16k context |
| `vela3` | vllm-sr/vela3-fast | CPU, ~3.5 GB RAM | 32k context. **Re-reads the whole input once per question** (`vela3_encoder.py`) |
| `gs1` | bigai/GS1-0.8B | CPU | Adapter exists, **never scored** |
| `d1` | LiquidAI/d1-2B | CPU, ~11 GB RAM | 128k context |
| `thx02` | HAL-X-AI/THX-02 | CPU, ~26 GB RAM | Slowest (27 s/call). **Never use its hosted client (api.hal-x.ai)**; local only |
| `luna` | gpt-6-luna on the company Azure OpenAI endpoint | API (approved endpoint only) | `reasoning_effort="none"`, strict JSON schema, logprobs |

**Luna's probability** (`LUNA_P_METHOD`):
- Default `both`: P(yes) = exp(logprob) of the answer token if the answer is yes, else 1 − exp(logprob). The p_yes luna states itself is also saved (`p_stated`).
- `stated`: the stated p_yes only. This is required when reasoning is on, because the endpoint refuses `logprobs` then.

**Venv setup:**
- Run `setup_envs.sh`. Use `TORCH_INDEX=https://pypi.org/simple`, because download-r2.pytorch.org is blocked from the bastion.
- Check each model with `check_install.py`.

**Considered and dropped:**
- **grafanalabs/gavel-1-flash:** runs on CPU (26 GB) but takes about 87 s per call, because its linear-attention kernels fall back to plain PyTorch without a GPU. A full run would take about 18 h. Dropped by the owner; all gavel code and lock entries were removed.
- **Qwen/Qwen3.5-9B:** a disk / RAM / time sizing estimate only. Parked.

---

## 6. Eval modes and prompts (`grounding_eval.py`)

Every mode produces **a p for every (clause, chunk) pair**, saved in the same per-chunk shape, so metrics, the apps and the error analysis read every run the same way.

| `--mode` | Calls | What the model sees | Models |
|---|---|---|---|
| `batched` | 1 per chunk (730) | One chunk (`semantic_id` + text) and one yes/no question per clause | all |
| `per_clause` | 1 per (chunk, clause) | One chunk and one question | all (v1 smoke only) |
| `listwise` | 1 per clause (86) | **Every** chunk as `[cN] semantic_id: text`, the criterion, all clauses and the clause to judge; one yes/no per chunk | luna. vela3 is allowed but impractical: 73 re-reads per call |
| `joint` | 1 per explanation (10) | Every chunk and **every** clause (`[kM]`); one yes/no per pair (~630 keys) | luna only |
| `choice` | 1 per clause (86) | **One multiple-choice question**: the options are every record (its text in the option) plus `none`. Probabilities sum to 1 per clause | vela3 only |

**Question templates** (`--template`):
- **v1:** the first wording; early smoke runs only.
- **v2** (default): criterion + clause; "yes if the record states the fact; for an absence, yes if the record is the kind where X would be written and doesn't mention it; no for a requirement or conclusion".
- **v3:** v2 plus the **grounder's rules**: the fact / absence (7-row map plus `unknown_document` type inference) / conclusion rules, plus the **2 previous clauses** as context. The predictions file records its template, and the script refuses to mix templates in one file.
- **listwise-v1 / joint-v1 / choice-v1:** the v3 rules reworded for those modes, plus the grounder's comparison rules (latest record for a current value, never a superseded value).

**Implementation notes:**
- Joint mode hit the endpoint's limit of **1,000 enum values per schema**. It defines the yes/no answer once under `$defs` and points every key at it with `$ref` (`shared_answer_schema`). It also leaves out the per-question lines (`list_questions=False`) and uses a 900 s timeout.
- `LunaAdapter` attributes:
  - `system_prompt` and `state_label` (swapped per mode);
  - `list_questions`, `request_timeout`, `shared_answer_schema`;
  - `reasoning_effort` (env `LUNA_REASONING_EFFORT`, default `none`).
- `Vela3Adapter.choose()` returns the probability for each option (used by choice mode).
- Runs **resume**: finished explanations are skipped. Rerun the same command after a crash.
- Logs hold ids, counts and metrics only.

---

## 7. Metrics (`grounding_metrics.py`)

- **Pair-level:** TP / FP / FN at thresholds **0.5, 0.8 and 0.9**, plus **best**: the F1-maximising threshold chosen on the same pairs, so it is optimistic.
- **AP:** average precision; threshold-free, with ties grouped. The random baseline is 0.017.
- **Clause exact match / clause mean F1:** does the chosen set equal the grounder's set, per clause.
- **Slices:** clauses with gold, clauses without gold, and rebuilt-pool-only chunks.
- **Cost / time:** uses `api_calls` when present, so listwise and joint report real calls.
- **`--top-k K`:** keep only the K highest-p chunks per clause (ties broken by stated p, then chunk order). Writes `grounding_summary_topK.*` and reports how many cuts fell inside a tie.

**Thresholds** are defined in `FIXED_THRESHOLDS = (0.5, 0.8, 0.9)` in `grounding_eval.py` / `grounding_metrics.py`. The "best" threshold is searched in `best_f1_threshold()`. Luna's p is near-binary, so its best threshold lands near 1.0; compare models at 0.5.

---

## 8. Results

### 8.1 v2 prompt, all models (`results_10/`, one chunk per call)

| Model | Explanations | Best F1 | AP | P / R / F1 @0.5 | Time / cost |
|---|---|---|---|---|---|
| luna (logprob p) | 10 | **0.207** | **0.097** | 0.084 / 0.514 / 0.144 | ~34 min, ~$1 |
| luna (stated p) | 10 | 0.156 | 0.075 | 0.078 / 0.486 / 0.134 | same run |
| THX-02 | 9 | 0.131 | 0.060 | 0.032 / 0.695 / 0.060 | 5.1 h |
| d1 | 8 | 0.097 | 0.032 | 0.026 / 0.486 / 0.050 | 1.5 h |
| vela3 | 10 | 0.059 | 0.027 | 0.028 / 0.314 / 0.051 | 1.3 h |
| valen | 10 | 0.058 | 0.023 | — | 1.8 h |

### 8.2 v3 prompt and input formats (`results_10_v3/`, 10 explanations)

| Run | Calls | P / R / F1 @0.5 | Best F1 | AP | Yes per clause | Cost / time |
|---|---|---|---|---|---|---|
| luna batched v3 | 730 | 0.115 / 0.400 / **0.178** | **0.196** | **0.097** | 4.3 | $1.01 / 34 min |
| luna listwise | 86 | 0.085 / 0.581 / 0.148 | 0.166 | 0.070 | 8.4 | $0.34 / 16 min |
| luna joint | 10 | 0.100 / 0.486 / 0.166 | 0.175 | 0.080 | 5.9 | **$0.12 / 11 min** |
| vela3 batched v3 | 730 | 0.018 / 0.190 / 0.033 | 0.043 | 0.020 | 12.8 | 1.8 h CPU |
| vela3 choice | 86 | 0.047 / 0.019 / 0.027 | 0.054 | 0.023 | 0.5 | 1.2 h CPU |

**Top 2 chunks per clause** (`--top-k 2`, F1 @0.5): luna listwise **0.245**, luna batched 0.197, luna joint 0.163, vela3 ≈ 0.04. About a third of luna's clauses had a tie at the cut (p saturates near 1), so part of this gain comes from tie order.

**v2 → v3 for luna:**
- conclusion-clause FPs 51 → 18;
- absence FPs 224 → 31;
- extra-chunk FPs 298 → 255;
- F1 @0.5 0.144 → 0.178.

**Reasoning probe** (luna joint, `reasoning_effort="low"`, synthetic data only):
- The endpoint **refuses logprobs** with reasoning on, so only the stated p is available.
- Stated p took only 3 distinct values (0 / 0.99 / 1.0).
- Luna used only about 300 reasoning tokens for 720 decisions, and its answers were identical to the run without reasoning.
- A full run is not done yet. It would give one P/R/F1 point at about $0.12; `medium` effort is also worth trying.

---

## 9. Why F1 is low (error analysis)

Run with `error_analysis/error_analysis.py --run <run> --results <dir> --out error_analysis/reports/<v>`. Reports are counts only.

**FP buckets:**
- conclusion / protocol clause;
- absence clause (uncited chunk);
- fact clause, *extra chunk* (the run also chose the cited one);
- fact clause, *different chunk* (missed the cited one);
- fact clause the grounder left uncited.

**FN buckets:**
- run chose this chunk for an *adjacent* clause;
- run chose it for another clause 2+ away;
- absence;
- fragment clause;
- different chunk;
- other.

**Causes, largest first:**
1. **The gold is sparse.** 75–79% of luna's FPs are *extra* chunks next to the cited one. The grounder cites about 1.2 chunks per clause, although its prompt says "cite every record that supports it". Many extras probably do support the clause.
2. **The gold is another LLM's single run**, with no human review. Only 1.7% of pairs are positive, so a few extra yeses crush precision.
3. **Clause attribution.** Clauses are cut at commas, which leaves fragments. A correct chunk attached to the neighbouring clause counts as both an FP and an FN (36 of 63 FNs in luna v3 batched).
4. **Conventions.** Which record an absence clause should cite, and citing nothing for a conclusion clause.
5. **Saturated scores.** Luna's p is near 0 or 1, so thresholds and top-k can't separate good picks from bad.
6. **Small sample:** 10 explanations and 105 positives.

**For small models:** vela3 picks the *wrong* chunk (not just extra ones) and ignores the rules. For example, conclusion clauses still get about 13 yeses each.

**Model-size trend:** valen < vela3 < d1 < THX-02 < luna on both F1 and AP. Bigger models help up to luna's level; beyond that the gold and the metric are the limit.

---

## 10. How to run

```bash
cd ~/finetuning/decision_model_stress && umask 077

# a local model, v3 prompt, one chunk per call (run in tmux; it resumes if stopped)
.venvs/vela3/bin/python grounding_eval.py --model vela3 --mode batched --template v3 \
  --dataset data/smoke_dataset.jsonl --max-explanations 10 --log-every 1 --threads 8 --out results_10_v3

# luna: listwise / joint
.venvs/luna/bin/python grounding_eval.py --model luna --mode joint \
  --dataset data/smoke_dataset.jsonl --max-explanations 10 --log-every 1 --out results_10_v3

# vela3 choice mode
.venvs/vela3/bin/python grounding_eval.py --model vela3 --mode choice \
  --dataset data/smoke_dataset.jsonl --max-explanations 10 --log-every 1 --threads 8 --out results_10_v3

# metrics (normal and top-2) and error analysis
.venvs/luna/bin/python grounding_metrics.py --dataset data/smoke_dataset.jsonl --results results_10_v3
.venvs/luna/bin/python grounding_metrics.py --dataset data/smoke_dataset.jsonl --results results_10_v3 --top-k 2
cd error_analysis && ../.venvs/luna/bin/python error_analysis.py --run luna_joint \
  --results ../results_10_v3 --dataset ../data/smoke_dataset.jsonl --out reports/v3

# apps (localhost only; reach them through an SSH tunnel)
RESULTS=results_10 bash run_app.sh                           # viewer, port 8790
RESULTS=results_10_v3 bash error_analysis/run_review_app.sh  # error review, port 8792
ssh -N -L 8792:127.0.0.1:8792 <user>@<bastion>               # then open http://localhost:8792
```

**Practical tips:**
- Ctrl-b doesn't reach tmux inside Cursor; run long jobs from a normal terminal.
- Check progress with `tail -1 results_*/run_<model>_<mode>.log`.

---

## 11. Security and PHI handling

- **The data stays on the bastion.** The only external endpoint is the **approved** company Azure OpenAI endpoint for luna (config in `luna.env`).
- **Owner-only by default:** the eval scripts run with `umask 077`, and the predictions and output files hold clinical text.
  - **Current state:** the owner has opened `data/` and `results_10_v3/` to all bastion users (`o+r`). New files are created as 600 again.
  - The recommended way to share is a dedicated Unix group, or ACLs once the `acl` package is installed. Both need the bastion admin; neither has been requested yet.
- **Never print or copy** `luna.env`, `mda_integration.env` or the app password. The luna key was exposed once and has been flagged for rotation.
- Logs and error-analysis reports hold ids / counts / metrics and counts only respectively. The apps are password-gated, bind to 127.0.0.1, and offer no export.
- **No hosted third-party inference** for any patient data (for example, THX-02's hosted client).

---

## 12. Open questions and next steps

1. **What does "correct" mean?** One best record per clause, or every supporting record? This decides the metric and possibly a regenerated gold.
2. **Hand-review** 30–50 "extra chunk" FPs in the review app (`luna_joint` or `luna_batched`, FP, the extra-chunk bucket). If most are valid, add a relaxed metric that gives credit for any supporting record.
3. **PHI-safe ceiling analysis** (planned script `error_analysis/ceiling_analysis.py`, not written yet). Re-score the existing predictions under "what if" assumptions and show how much F1 each cause costs:
   - the gold accepts equivalent records;
   - any clause counts;
   - fact clauses only;
   - the model knows how many to cite;
   - agreement across runs.
4. **Luna with reasoning** (`low` / `medium`) in joint mode: one P/R/F1 point each, about $0.12–0.30.
5. **Scale the dataset** beyond 10 explanations (the builder takes about 4 h per 1,000 serially; parallelise) before any finetuning.
6. **Finetuning phase:** use the (clause, chunk) labels to finetune a decision model, then add synthetic data.
7. **Deferred:** an "Edit" metric (an FP counted as ½ FP + ½ FN), pending its definition; sentence-level matching.

---

## 13. Glossary

- **Clause:** one comma-separated piece of an eligibility explanation (`split_into_clauses`).
- **Chunk / record:** one EHR evidence passage with a `semantic_id`.
- **Gold:** the chunk ids the grounder cited for a clause.
- **Pair:** (clause, candidate chunk), the unit that is scored.
- **p_true:** the model's probability that the chunk should be cited for the clause.
- **Best threshold:** the F1-maximising threshold, tuned on the eval set itself (optimistic).
- **AP:** average precision over all pairs ranked by p.
- **Extra-chunk FP:** a false positive on a clause where the run *also* picked the gold chunk.
