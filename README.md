# Federated Engram for Qwen3

Research implementation of personalized generative screening with Qwen3 and Engram memory. The repository includes a synthetic speech pilot and a local ADNI workflow for participant-disjoint training and evaluation under simulated non-IID client allocations. A frozen Qwen3 backbone scores the two allowed text responses without a separate classifier. Each client learns private Engram weights, and Flower SecAgg+ combines updates to the shared embedding rows.

## Run a synthetic pilot

Use Python 3.11 or 3.12. The first run downloads the public Qwen3-0.6B checkpoint. Training uses one model per concurrent worker, so size CPU memory or GPU allocations accordingly.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env
python -m federated_engram.data data --demo
OMP_NUM_THREADS=2 flwr run . --stream
python -m unittest discover -s tests -v
```

The pilot starts four simulated training sites and samples three per round. Use a fresh run name for each launch, for example `flwr run . --run-config 'run-name="pilot2" rounds=3' --stream`. The shared table is saved as `artifacts/pilot/shared.npz` after successful rounds. Each participating site saves its own `site-N.pt`, which contains private rows, key and value projections, and convolution weights. The simulation uses one filesystem. In a deployment, give each SuperNode a separate data and artifact directory, assign its `partition-id` in Flower node configuration, and deliver only the shared checkpoint to nodes that need offline inference.

## Train with Qwen3.8-27B

The Ollama tag `qwen3.8:27b` identifies the quantized inference package. Engram training requires PyTorch access to the text decoder and backpropagation through its frozen upper layers. The training profile below loads the [official Qwen3.8-27B Transformers checkpoint](https://huggingface.co/Qwen/Qwen3.8-27B) and uses only text inputs.

```bash
pip install -e .
ENGRAM_DEVICE=cuda flwr run . local-gpu --stream \
  --run-config 'model-id="Qwen/Qwen3.8-27B" revision="37561816e66b5b9153b1b64c10968c18c1e6f4a0" layer=59 run-name="qwen38-27b"'
```

The GPU profile reserves one GPU per worker. Budget roughly 55 GB per worker for BF16 weights alone, plus activations and runtime buffers. Layer 59 is a starting point near the end of the 64-layer text decoder. Every site must use the same revision and insertion layer. Start from a fresh run directory and use `ENGRAM_API_RUN=qwen38-27b` to serve its trained checkpoints.

## Local dataset and evaluation

For an approved Pitt/DementiaBank experiment, prepare a local JSONL file with one record per visit and the same pseudonymous participant ID across that participant’s visits. Supply locally prepared ASR text and verified study labels as integers (0 for control, 1 for elevated). Optional numeric `age` and `education` fields influence simulated site assignment. Corpus access, ASR processing, and source label mapping are upstream inputs.

```json
{"participant_id":"study-001","text":"Example ASR transcript.","label":0,"age":67,"education":14}
```

```bash
python -m federated_engram.data data --input /path/to/local-asr.jsonl --sites 4
python -m federated_engram.local validate data/validation.jsonl --site 0
python -m federated_engram.local test data/test.jsonl --site 0 --threshold 0.60
```

Use the threshold printed by validation in place of the example value. Choose a site that participated in the run. The partition command creates a fresh output directory, holds out validation and test participants before assigning anyone to a training site, and uses contiguous age/education-sorted groups to simulate heterogeneous sites. Small partitions may have skewed label prevalence. Reports include record-level accuracy, recall (sensitivity), positive-class F1, confusion counts, AUROC, specificity, balanced accuracy, and Brier score. Threshold selection uses validation balanced accuracy. Scores are uncalibrated model probabilities over the two allowed categories.

For an edge device, copy the shared checkpoint into the local run directory and fit the private memory and projections once using local labeled records before serving. Edge nodes can stay outside the training federation entirely. A registered SuperNode with `role=edge` supplies a masked zero contribution when sampled and accesses no local training data. Training nodes can use `role=hospital` or `role=research`, with a larger default FedProx coefficient for research nodes.

```bash
python -m federated_engram.local personalize /path/to/edge-train.jsonl --site 4
```

## Local API

Set `ENGRAM_API_RUN`, `ENGRAM_API_SITE`, and `ENGRAM_API_THRESHOLD` in `.env`. The API loads a shared checkpoint and the selected site's locally trained private state at startup. It binds to loopback in the example.

```bash
uvicorn federated_engram.api:app --host 127.0.0.1 --port 8000 --no-access-log
curl -s http://127.0.0.1:8000/screen \
  -H 'Content-Type: application/json' \
  -d '{"transcript":"A person reaches toward a jar."}'
```

## Methodology choices

- All nodes in one federation use the same model checkpoint, insertion layer, and hash mapping. Compare model sizes and insertion layers in separate runs. Engram uses normalized token pieces, two deterministic hashes each for 2-grams and 3-grams, separate shared and private tables, an RMS-normalized gate, and a causal depthwise convolution. The backbone remains frozen while gradients flow through layers above the insertion point.
- Training supervises the answer category and the turn terminator. Inference forces the fixed `Risk:` field and normalizes the two teacher-forced category sequence likelihoods, since a category can span multiple Qwen tokens. No rationale data or auxiliary classifier is required.
- The update gate clips each active row's delta and packs its sample-weighted numerator and sample weight inside a fixed-size tensor. Inactive entries are zero before noise. The public Flower weight is always one. The server receives the secure aggregate, divides each numerator by its own row weight, and adds the resulting delta to the previous table. In zero-noise mode, inactive rows stay unchanged and active rows are sample-weighted up to SecAgg+ quantization.
- Full-table padding has constant upload size and hides individual row addresses inside SecAgg+. It trades sparse communication savings for a public, data-independent layout. The coordinator requires at least three masked contributions before unmasking. As with the underlying protocol, the deployment assumes honest clients and the protocol's stated collusion and dropout limits. Small cohorts or repeated aggregate releases can still reveal information about participation.
- The default `noise-multiplier=0.0` runs secure aggregation without DP noise. A positive value adds client-side Gaussian noise to every coordinate of the packed numerator and weight vector, scaled to a conservative replacement sensitivity bound. The server uses a noisy weight floor and clips the recovered step. A noisy round can update a row with no real contributors. The sensitivity bound can produce substantial noise, especially with larger tables.

For positive noise, `python -m federated_engram.transport --rounds 2 --noise-multiplier 2 --delta 1e-6` computes the ideal Gaussian composition bound assuming a client participates in every round and taking no credit for sampling. This bound covers the numeric contribution under replacement of one site's data, with a fixed roster and public configuration. It excludes participation and out-of-band failures. The finite-precision noise sampler and full deployment have not been audited for a formal privacy guarantee.

The [Flower SecAgg+ documentation](https://flower.ai/docs/examples/flower-secure-aggregation.html) describes the deployment engine and secure aggregation wiring. The public model and license are available in the [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B).

## Prepare the local ADNI screening dataset

Use Python 3.11 or 3.12 from the project directory. These commands install preparation dependencies and run the pipeline locally in JupyterHub.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p test_adni.py -v
python -m federated_engram.adni --data ADNI --config adni_config.json --out reports/adni/prepared
```

Supply a new output directory on each invocation. The run is staged privately and published after validation. Keep the source and all outputs in approved local storage under the ADNI data-use agreement. The pipeline does not send data to a service or train a model.

### Sources and cohort construction

After obtaining approved ADNI access, place the downloaded files under the local `ADNI/` directory. The source directory contains the downloaded DXSUM and DATADIC CSVs, duplicate copies in a ZIP, the ADNIMERGE2 methods PDF, and the ADNIMERGE2 R archive. The pipeline verifies duplicate copies by SHA-256, inventories archives, reads the PDF and dictionary, and uses the R package documentation for fields and phases that are only described there. It converts selected R tables to Parquet, including `BLCHANGE` (Diagnostic Summary – Baseline Changes). The methods PDF explains that ADNIMERGE2 no longer ships a single merged table. The separately downloaded DXSUM is the label source. The archived DXSUM remains a separate snapshot and is compared at exact visit keys.

The binary target is `Not elevated` for CN and `Elevated` for dementia with a supported Alzheimer's etiology. For ADNI1, the mapping requires the documented DXAD flag and excludes explicit other dementia. For ADNIGO, ADNI2, ADNI3, and ADNI4, it requires DXDDUE to indicate dementia due to Alzheimer's disease. Possible and probable etiologies both qualify. MCI, other or unspecified dementia, unknown diagnoses, and TEAM administrative records are excluded. The pipeline removes ambiguous participant-day diagnosis anchors and checks that RID and PTID are bijective in the diagnosis cohort.

Longitudinal assessments use RID, PTID, collection phase, and translated visit code. Form-based assessments also require the original visit code. Measurements must be dated at or before the diagnosis anchor, within 30 days for forms and within 180 days for imaging and CSF. Tied candidate measurements are treated as ambiguous. Imaging requires the documented QC pass, and imaging and CSF require the processing or assay run date to be at or before the anchor. The latest dated demographic form on or before the anchor supplies birth year, reported sex, and recorded education. APOE4 dosage uses a dated genotype measured by the anchor. The demographic and genotype joins use both participant identifiers and a time cutoff, and carry forward earlier observations only. Age is the examination year minus birth year, and can differ from age on the visit date by up to one year.

### Screening features and circularity

The full feature set includes cognitive and functional scores. The Baseline Changes form explicitly considers worsening on ADAS, MMSE, neuropsychological testing, FAQ, and CDR in a diagnostic context. The full feature set therefore has incorporation bias even where measurements meet the date cutoff. The `without_cognitive` sensitivity configuration removes all cognitive and functional scores, including MoCA and RAVLT, and uses the same rows and assignments as the full dataset. It still has potential ascertainment bias from cohort selection, assessment availability, and biomarkers that may inform diagnosis. The exports support screening comparisons in this selected cohort, and results are not evidence of future conversion, clinical utility, or prevalence in a general screening population.

Declared negative missing codes and invalid or unavailable measurements become null in Parquet and are omitted from text. There is no imputation, scaling, or other learned preprocessing. Rows with no observed feature in the sensitivity configuration are excluded from both configurations. Scores, scans, and assays from individual releases can have substantial missingness. A measurement or run date is a proxy for availability, and registry fallback dates and same-day ordering cannot establish when a clinician saw a result. Medical history uses recorded cardiovascular and endocrine-metabolic categories and excludes free text. No diagnosis fields, phase, site, identifiers, dates, or diagnosis-derived values are exported as model features.

### Partitioning and files

A participant's earliest retained binary diagnosis defines their allocation stratum. Later eligible visits preserve their own labels. The default split is 70% train, 15% validation, and 15% test at the participant level. Each alpha draws class-specific Dirichlet weights shared across the three partitions. The pipeline deterministically redraws if any client partition is empty, so the distributions are conditional on nonempty partitions. Individual client partitions can still be single-class. The hospital, research center, and edge device are simulated clients. Age and education reports use one observation per participant to avoid overweighting frequent visitors.

- `datasets/alpha_*/{full,without_cognitive}/{hospital,research_center,edge_device}/` contains split-specific Parquet and JSONL files. The JSONL stores one Hugging Face-style `messages` conversation per row with a system instruction, measured observations and screening question, and an assistant target. For instruction tuning, use the tokenizer's chat template and supervise the assistant response.
- `reports/` contains the cohort and source summaries, visit-link audit counts, longitudinal transition table, missingness, and client tables and figures.
- `restricted/` contains converted source tables, source hashes and documentation extracts, and row-level temporal and partition audit data. This directory contains ADNI identifiers and must be kept local and access controlled. Model datasets retain real participant measurements and remain subject to the same access limitations.

### Train and evaluate the ADNI federation

Activate the Python environment that provides Flower simulation, PyTorch with CUDA, and the ADNI preparation dependencies. The pinned Qwen3-0.6B weights must already be available in the local Hugging Face cache. Run from the project root on a CUDA GPU with bfloat16 support.

```bash
scripts/run_adni_federation.sh reports/adni/prepared reports/adni/federated-replication adni-replication
```

The experiment trains six independent Flower SecAgg+ simulations with five communication rounds each. Every round presents every training visit once to its assigned client. The simulated edge client trains in this experiment. ADNI uses the prepared clinical chat prompt and supervises only the screening category and completion terminator. The frozen backbone uses bfloat16, while the shared and private Engram parameters are trained in float32. The run uses a batch size of 32, learning rate 0.002, and FedProx coefficients 0.01 for hospital and edge and 0.10 for research. SecAgg+ hides individual updates from the simulated server. Differential privacy noise is disabled.

Each round saves an aggregated shared table and the matching private state for all three clients. Round trajectories use validation visits only. One pooled validation threshold per round maximizes balanced accuracy. The final round's threshold is then applied to held-out test visits. Pooled evaluation concatenates predictions from each participant's assigned client model. Test intervals are participant-clustered percentile bootstrap intervals with 1,000 draws. The intervals describe test-cohort sampling uncertainty and do not capture training-seed variability. Reports include CSV tables and publication-format PDF and 300 DPI PNG figures. Keep the dataset, logs, and trained checkpoints in approved local storage.

## NACC multi-disease federation

The NACC workflow extends screening from one disease to five categories: normal cognition, Alzheimer's dementia, Lewy body dementia, FTLD-spectrum dementia (FTLD, PSP, CBD and FTLD with motor neuron disease), and vascular dementia. Categories come from the NACC cognitive status (`NACCUDSD`: 1 normal, 4 dementia) and the primary etiology (`NACCETPR`). MCI, other etiologies and missing etiologies are excluded. The model generates one category name, and evaluation normalizes the teacher-forced likelihood of all five names, as the ADNI workflow does for two.

Each NACC research center (`NACCADC`) is one federated client, so heterogeneity across clients is real rather than simulated. Centers below `--min-participants` (default 100) are pooled into `other_centers`, or dropped if the pool is also smaller. Participants are split 70/15/15 within each center and category stratum, using the category at their earliest eligible visit; every eligible visit keeps its own label. NACC missing codes (-4, 8, 9, 88, 99 and similar) become missing and are left out of the prompt text.

```bash
python -m federated_engram.nacc --out NACC/prepared
python -m unittest tests.test_nacc -v
scripts/run_nacc_federation.sh NACC/prepared reports/nacc/federated nacc-v1
```

The runner trains one federation per feature set (`full`, `without_cognitive`, `background`, or those passed after the run prefix). It sets the node count and the example bound from `reports/summary.json` and checks the SecAgg+ quantization limit. All centers use the `center-mu` FedProx coefficient. `ROUNDS` and `GPUS_PER_CLIENT` (default 0.5) can be set in the environment.

- `full` adds MMSE, MoCA, CDR sum of boxes and the FAQ total. These measures inform the clinical diagnosis, so results carry incorporation bias.
- `without_cognitive` keeps demographics, APOE, BMI, vascular history, GDS and the informant NPI-Q. NPI-Q symptoms such as hallucinations and disinhibition are part of LBD and bvFTD criteria, so some circularity remains.
- `background` keeps only demographics, APOE, BMI and vascular history.

Evaluation reports accuracy, balanced accuracy, macro F1, one-vs-rest AUROC per class and macro AUROC, a dementia-versus-normal AUROC (one minus the normal-cognition probability), the multiclass Brier score, per-center results, participant-clustered bootstrap intervals and an all-normal baseline. Keep `NACC/` in approved storage under the NACC data use agreement, and cite NACC and ADSP-PHC as the data release emails require.

## Heterogeneous backbones and server aggregation

Each site can run a different frozen backbone. The `mixed` profile in `federated_engram/config.py` gives the ADNI hospital Phi-4-mini-instruct (3.8B), the research center Granite-3.3-2B-instruct, and the edge device Qwen3-0.6B. Every revision is pinned, and each insertion layer sits at about 70% of decoder depth. With more sites than profile entries, as in NACC, sites cycle through the profile.

Sites can share one memory table across backbones for three reasons:

- The shared table has the same shape at every site: 4 slots × `rows` × `width`. Each site's private key, value and convolution weights map it into that backbone's hidden size, and they never leave the site.
- Rows are addressed by hashed word bigrams and trigrams of the decoded text, not by tokenizer pieces. A row therefore denotes the same context for every backbone. Chat-template special tokens end words but never form them, and template wording that differs between models only addresses rows that one backbone uses.
- Each backbone keeps its own conventions. Answers end with the token that the backbone's chat template uses to close an assistant turn, and Granite's logit scaling is applied in the scoring path.

Word addressing replaces the earlier token-piece addressing for every run. Checkpoints from earlier runs cannot be resumed with this version.

`aggregation` selects how the server applies the securely aggregated row update:

- `fedavg` adds the sample-weighted mean delta, as before.
- `fedadam` and `fedyogi` (Reddi et al., 2021, *Adaptive Federated Optimization*) treat the mean delta as a pseudo-gradient. They keep per-row first and second moments and step with `server-lr` (default 0.01), `server-beta1`, `server-beta2` and `server-tau`. Only rows that receive an update change, including their moments. Tune `server-lr` on validation.

All three need only the aggregate sum, so SecAgg+ is unchanged.

```bash
MODEL_PROFILE=mixed AGGREGATION=fedadam scripts/run_adni_federation.sh \
  reports/adni/prepared reports/adni/mixed-fedadam adni-mixed-fedadam
```

Use a separate report directory for each aggregation, because the paper script expects one run per alpha and feature set in a directory. The first run needs the Phi-4-mini and Granite checkpoints in the local Hugging Face cache. The runner sets `HF_HUB_OFFLINE=1`. Clients run one at a time on a single GPU, and the hospital's Phi-4-mini dominates the run time.
