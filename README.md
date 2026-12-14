# NeuroDR: Explainable Visual AI through Neuro-Symbolic Execution

> **Perceive → structure → execute → explain.**
> A neural network only *perceives* what is in an image. What it perceives is written into a structured **scene graph**, and a domain-agnostic **symbolic engine** executes explicit rules over that graph. The decision therefore comes with a reasoning trace that *is* the decision process, not a heatmap drawn afterwards.
>
> **Case study:** diabetic retinopathy (DR) grading from fundus photographs.

**Author:** Prajwal Raj R, B.Tech Artificial Intelligence and Data Science, Sri Krishna College of Engineering and Technology
**Status (Dec 2026):** Phase 1 (perception and scene graphs) is complete. Phase 2's rulebook and execution engine are implemented and evaluated on IDRiD (grade QWK 0.72, referable-DR sensitivity 95%).

---

## Contents

1. [Why this project](#1-why-this-project)
2. [How it works](#2-how-it-works)
3. [Results so far](#3-results-so-far)
4. [Project structure](#4-project-structure)
5. [Setup](#5-setup)
6. [Data](#6-data)
7. [Running the pipeline](#7-running-the-pipeline)
8. [The visualizer](#8-the-visualizer)
9. [Scene graph format](#9-scene-graph-format)
10. [Rulebook and engine](#10-rulebook-and-engine)
11. [Evaluation and metrics](#11-evaluation-and-metrics)
12. [Design decisions](#12-design-decisions)
13. [Known limitations](#13-known-limitations)
14. [Troubleshooting](#14-troubleshooting)
15. [Roadmap](#15-roadmap)
16. [References](#16-references)

---

## 1. Why this project

Most medical AI explanations are **heatmaps** (attention maps, Grad-CAM). They show *where* a model looked, not *why* it decided, and there is no guarantee the highlighted region caused the prediction.

This project asks a different question: **can the decision itself be made by explicit, checkable reasoning over what the network perceived?**

| Typical deep model | This project |
|---|---|
| Image → black box → "Grade 3" | Image → lesions + landmarks → scene graph → clinical rules → "Grade 3" |
| Explanation = heatmap (post-hoc) | Explanation = the executed rules (the actual decision path) |
| Can't say which finding mattered | Every decision links to the rule, conditions and lesion IDs behind it |
| Can't test faithfulness directly | Remove a concept and check the decision changes as the trace predicts |

## 2. How it works

```
 Fundus image
     │
     ├──► M1 Lesion segmenter (U-Net, ResNet34) ── MA · HE · EX · SE masks + confidence
     │
     ├──► M2 Landmark model (ResNet34) ─────────── optic disc + fovea
     │
     ▼
 M3 Scene graph (deterministic geometry)
     entities   : lesions, optic disc, fovea, 4 quadrants, macula
     relations  : located_in, within, part_of, centred_on
     facts      : count(he, st, 6).  quadrants_with(he, 3).  within(ex_2, macula).
     │
     ▼
 M5 Execution engine (domain-agnostic) ◄── M4 Rulebook (DR plug-in: ICDR grades, DME, referral)
     │
     ▼
 Decision + reasoning trace + explanation
     grade · DME risk · referral · fired rules · evidence · why-not · counterfactual
```

| Module | What it does | Code |
|---|---|---|
| **M0** Manifest | One table over every dataset (16,781 images) | `src/data/build_manifest.py` |
| **M1** Lesion segmenter | Pixel masks for microaneurysms (MA), haemorrhages (HE), hard exudates (EX), soft exudates (SE) | `src/perception/train_segmenter.py`, `predict_lesions.py` |
| **M2** Landmarks | Optic disc and fovea centres; heuristic fallback | `src/perception/train_landmarks.py`, `landmarks.py` |
| **M3** Scene graph | Masks + landmarks → entities, relations, symbolic facts | `src/scene/build_scene_graph.py` |
| **M4** Rulebook | ICDR grading, DME risk and referral as declarative rules | `rules/dr_icdr_v1.json` |
| **M5** Engine | Executes any rulebook over any scene graph, with provenance | `src/symbolic/engine.py` |
| **M6** Visualizer | Overlays, scene graph, proof tree, live interventions | `app/visualizer.py` |

The engine contains **no retina-specific code**. DR enters only through the perception models, the vocabulary and the rulebook, so the same engine could run a different rulebook on another visual domain.

## 3. Results so far

All numbers are on held-out IDRiD test images.

**Perception (M1, 27 images)**

| Lesion | AUPRC | Dice@0.5 |
|---|---|---|
| Hard exudates (EX) | 0.88 | 0.83 |
| Haemorrhages (HE) | 0.67 | 0.67 |
| Soft exudates (SE) | 0.57 | 0.60 |
| Microaneurysms (MA) | 0.48 | 0.54 |
| **Mean** | **0.65** | |

**Landmarks (M2, 103 images, error in optic-disc diameters, DD)**

| Method | Optic disc (median) | Fovea (median) | Fovea within 0.5 DD |
|---|---|---|---|
| Heuristic (anatomy offset) | 0.20 DD | 0.22 DD | 97.5% |
| ResNet34 model | **0.04 DD** | **0.13 DD** | **100%** |

**Scene graphs and reasoning (27 images, model vs expert annotation)**

| Check | Result |
|---|---|
| Lesion-count correlation (HE / EX / MA) | 0.95 / 0.96 / 0.89 |
| Lesion presence agreement | 93% |
| Same number of quadrants with haemorrhages | 81% |
| Same DR grade from the rules (predicted vs true lesions) | 89% |
| Same DME risk from the rules (predicted vs true lesions) | 96% |

**Rule-engine grading (IDRiD graded test set, 103 images, predicted lesions and landmarks)**

Thresholds were tuned on the 413 training images only (train QWK 0.749): `min_ma = 6`, `min_other = 8`, `he_per_quadrant = 1`.

| Task | Result (95% bootstrap CI) |
|---|---|
| DR grade, 5-class QWK | **0.721** (0.618–0.805) |
| DR grade, 4-class QWK (grades 3 + 4 merged) | **0.745** (0.633–0.841) |
| DR grade accuracy (5-class / 4-class) | 58% / 67% |
| Referable DR: sensitivity / specificity | **95%** / 44% |
| DME risk accuracy | 70% |

Grade-4 images are graded 3, as expected, because neovascularization is not perceived. The main error source for DME and referral specificity is hard-exudate false positives inside the macula (20 of the 45 DME-0 images were scored DME 2). Results are saved in `outputs/metrics/reasoning_pred_unet_r34_test.json`.

## 4. Project structure

```
NeuroDR/
├── app/
│   ├── visualizer.py          Streamlit app (Overview + Explorer pages)
│   └── render.py              drawing, tables, scene-graph and proof-tree rendering
├── rules/
│   └── dr_icdr_v1.json        M4 rulebook: vocabulary, parameters, outputs, rules
├── src/
│   ├── config.py              all paths and tunable constants
│   ├── common/imageio.py      image / mask loading, field-of-view mask
│   ├── data/build_manifest.py M0 unified manifest
│   ├── perception/            M1 + M2
│   │   ├── seg_data.py        patch dataset, sliding-window inference
│   │   ├── seg_metrics.py     AUPRC, Dice
│   │   ├── train_segmenter.py
│   │   ├── predict_lesions.py
│   │   ├── eval_segmentation.py   re-score saved predictions (no GPU)
│   │   ├── landmarks.py       landmark sources, heuristic, quadrant frame
│   │   └── train_landmarks.py train + predict optic disc / fovea
│   ├── scene/build_scene_graph.py   M3
│   └── symbolic/              M5
│       ├── engine.py          domain-agnostic execution engine + explanation
│       ├── run_engine.py      run a rulebook over a folder of scene graphs
│       ├── evaluate.py        QWK, accuracy, DME, referral, bootstrap CIs
│       └── tune.py            threshold tuning on the training split only
├── tests/test_rules.py        unit tests for the rulebook + engine
├── run_phase2.ps1             one-command Phase 2 run (Windows)
├── requirements.txt
├── data/                      datasets (not in git)
└── outputs/                   generated files (only outputs/metrics/ is in git)
    ├── manifest.csv
    ├── checkpoints/           model weights
    ├── predictions/<run>/     lesion probability maps (PNG, original resolution)
    ├── landmarks/             predicted optic disc / fovea
    ├── scene_graphs/<variant>/    one JSON per image (gt, pred_unet_r34)
    ├── decisions/<variant>/   decision + trace per image, summary.csv
    └── metrics/               all evaluation results (JSON)
```

## 5. Setup

Tested on Windows 11 with an NVIDIA RTX 3050 (6 GB). Python 3.11.

```bash
conda create -n neuro_dr python=3.11 -y
conda activate neuro_dr
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"     # must print True
```

Run every command from the project root (`E:\NeuroDR`). To move the project, either keep the folder layout or set the environment variable `NEURODR_ROOT` to the new root.

## 6. Data

Datasets live in `data/` and are **not** committed to git. Download them yourself and keep this layout:

```
data/
├── IDRiD/
│   ├── A. Segmentation/A. Segmentation/...
│   ├── B. Disease Grading/B. Disease Grading/...
│   └── C. Localization/C. Localization/...
├── APTOS/            train_1.csv, valid.csv, test.csv, train_images/, val_images/, test_images/
└── DDR/              DR_grading.csv, DR_grading/DR_grading/*.jpg
```

| Dataset | Images | Labels used | Role |
|---|---|---|---|
| IDRiD A (segmentation) | 81 (54 train / 27 test) | MA, HE, EX, SE, optic-disc masks | Train/test M1; ground-truth scene graphs |
| IDRiD B + C (grading, localization) | 516 (413 / 103) | DR grade, DME risk, optic disc + fovea points | Train M2; grading and DME evaluation |
| APTOS 2019 | 3,662 (2,930 / 366 / 366) | DR grade | Grading under camera shift; baselines |
| DDR (grading part) | 12,522 (fixed 80/10/10 split, seed 42) | DR grade | Grading at scale; baselines |

Grade distribution over all three datasets: 0: 8,239 · 1: 1,025 · 2: 5,644 · 3: 522 · 4: 1,270.

### Download links

**Used now**

| Dataset | Where to get it | How |
|---|---|---|
| **IDRiD** | [IEEE DataPort (DOI 10.21227/H25W98)](https://doi.org/10.21227/H25W98) · [challenge page](https://idrid.grand-challenge.org/Data/) | Free IEEE account; log in, then use "Dataset Files" to download parts A, B and C. Licence CC-BY 4.0 |
| **APTOS 2019** | [Kaggle: APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection) | Kaggle account; accept the competition rules, then `kaggle competitions download -c aptos2019-blindness-detection` |
| **DDR** | [github.com/nkicsl/DDR-dataset](https://github.com/nkicsl/DDR-dataset) | Google Drive or Baidu Drive links in the repository README. The `DR_grading` part is used now; the lesion-segmentation part is planned |

**Planned**

| Dataset | Where to get it | Why |
|---|---|---|
| **DDR lesion-segmentation subset** (757 images) | Same [DDR repository](https://github.com/nkicsl/DDR-dataset) download (the lesion-segmentation part) | Oracle test: rules on true lesions |
| **FGADR** (1,842 Seg-set + 1,000 Grade-set) | [csyizhou.github.io/FGADR](https://csyizhou.github.io/FGADR) | Request access from the authors; non-commercial research only. The Seg-set has both lesion masks (incl. IRMA, neovascularization) and grades, so it enables Grade 3 vs 4 rules and the oracle test |
| **BRSET** (optional, clinical data) | [PhysioNet: BRSET](https://physionet.org/content/brazilian-ophthalmological/) | PhysioNet credentialing (CITI course + data-use agreement); age, sex, diabetes duration, insulin use |
| **mBRSET** (optional) | [PhysioNet: mBRSET](https://physionet.org/content/mbrset/) | Same credentialing; handheld-camera images with clinical fields |
| **CLEVR** (generality demo) | [cs.stanford.edu/people/jcjohns/clevr](https://cs.stanford.edu/people/jcjohns/clevr/) | Direct download; includes ground-truth scene graphs for train and val images |

Check each dataset's licence and citation requirements on its own page before publishing results.

## 7. Running the pipeline

### Phase 1: perception and scene graphs

| Step | Command | Time on RTX 3050* | Output |
|---|---|---|---|
| Manifest | `python -m src.data.build_manifest` | seconds | `outputs/manifest.csv` |
| Ground-truth scene graphs | `python -m src.scene.build_scene_graph --variant gt` | ~3 min | `outputs/scene_graphs/gt/` |
| Train segmenter | `python -m src.perception.train_segmenter` | ~25 min | `outputs/checkpoints/unet_r34/` |
| Predict + evaluate lesions | `python -m src.perception.predict_lesions --split test --eval` | ~5 min | `outputs/predictions/unet_r34/` |
| Train landmark model | `python -m src.perception.train_landmarks` | ~10 min | `outputs/checkpoints/landmarks_r34.pt` |
| Predict landmarks | `python -m src.perception.train_landmarks --predict --subset segmentation --split test` | ~1 min | `outputs/landmarks/landmarks_pred.csv` |
| Predicted scene graphs | `python -m src.scene.build_scene_graph --variant pred --run unet_r34 --split test --landmarks model` | ~1 min | `outputs/scene_graphs/pred_unet_r34/` |

### Phase 2: rule engine on graded images (one command)

```powershell
powershell -ExecutionPolicy Bypass -File .\run_phase2.ps1 -Quick   # 103 test images, default thresholds (~15–20 min*)
powershell -ExecutionPolicy Bypass -File .\run_phase2.ps1          # + 413 train images and threshold tuning (~1 h*)
```

The script runs these steps and stops at the first failure:

```bash
python -m tests.test_rules
python -m src.perception.predict_lesions --subset grading --source IDRiD --split test
python -m src.perception.predict_lesions --subset grading --source IDRiD --split train      # full run only
python -m src.perception.train_landmarks --predict --subset grading --source IDRiD
python -m src.scene.build_scene_graph --variant pred --run unet_r34 --subset grading --source IDRiD --landmarks model
python -m src.symbolic.tune --variant pred_unet_r34                                         # full run only
python -m src.symbolic.run_engine --variant pred_unet_r34
python -m src.symbolic.evaluate --variant pred_unet_r34 --split test
```

\*Times are estimates; they depend on the machine.

### Useful extras

```bash
python -m src.symbolic.run_engine --variant gt --verbose                    # print every explanation
python -m src.symbolic.run_engine --variant pred_unet_r34 --params he_per_quadrant=8 min_ma=2
python -m src.perception.eval_segmentation --run unet_r34 --split test      # re-score without the GPU
```

## 8. The visualizer

```bash
streamlit run app/visualizer.py
```

**Overview page:** goal, pipeline diagram, module status, dataset counts, segmentation and landmark metrics, training curves, reasoning results (QWK, accuracy, referral, DME, confusion matrix).

**Explorer page (per image):**

| Tab | Shows |
|---|---|
| Image + perception | Lesion overlays (toggle per type), optic disc, fovea, quadrants, macula; highlight any lesion |
| **Reasoning** | Grade, DME risk, referral, true grade; explanation; **proof tree** (decision ← rule ← conditions ← lesion evidence, with the failed higher rule in red); all rules; **live intervention**: remove a lesion type or the haemorrhages in a quadrant and watch the rules re-execute |
| Scene graph | Interactive graph (grouped or individual lesions) |
| Concepts | Lesion counts per quadrant and macula; full lesion table |
| Symbolic facts | The facts the engine reads; download the scene-graph JSON |
| GT vs prediction | Ground-truth and model scene graphs side by side |

## 9. Scene graph format

One JSON file per image in `outputs/scene_graphs/<variant>/<image_id>.json`:

```json
{
  "image_id": "idrid_seg_IDRiD_57",
  "perception": {"masks": "model:unet_r34", "optic_disc": "model", "fovea": "model"},
  "entities": [
    {"id": "optic_disc", "type": "landmark", "attrs": {"center": [3021.4, 1412.0], "diameter_px": 520.1}},
    {"id": "q_ST", "type": "region", "attrs": {"name": "superotemporal"}},
    {"id": "HE_3", "type": "lesion", "attrs": {"class": "HE", "area_px": 812, "area_dd2": 0.003,
                                                "dist_fovea_dd": 1.4, "conf": 0.91}}
  ],
  "relations": [["HE_3", "located_in", "q_ST"], ["EX_2", "within", "macula"], ["macula", "centred_on", "fovea"]],
  "summary": {"lesion_counts": {"HE": {"total": 15, "ST": 3, "SN": 7, "IN": 0, "IT": 5}},
              "quadrants_with": {"HE": 3}, "macula_counts": {"EX": 4}},
  "facts": ["lesion(he_3, he).", "located_in(he_3, st).", "count(he, all, 15).", "quadrants_with(he, 3)."]
}
```

It is built **deterministically** (no learning): OpenCV connected components split each mask into lesions; geometry assigns each lesion to a quadrant and checks whether it lies within the macula. All distances and areas are in optic-disc diameters, so the graph is independent of image resolution.

## 10. Rulebook and engine

### Rulebook (`rules/dr_icdr_v1.json`)

| Rule | If (scene-graph facts) | Then | Status |
|---|---|---|---|
| R1 | no significant lesions | Grade 0, no DR | active |
| R2 | ≥ `min_ma` MA; no significant HE / EX; no SE | Grade 1, mild | active |
| R3 | ≥ `min_other` HE or EX, or any SE | Grade 2, moderate | active |
| R4 | ≥ `he_per_quadrant` HE in all 4 quadrants | Grade 3, severe | active |
| R5 | venous beading / IRMA | Grade 3 | disabled: not perceived |
| R6 | neovascularization | Grade 4 | disabled: not perceived |
| R7–R9 | hard exudates absent / outside / inside the macula | DME 0 / 1 / 2 | active |
| R10 | grade ≥ 2 or DME 2 | Referable | active |

Thresholds (`min_ma`, `min_other`, `he_per_quadrant`) are named parameters. `src/symbolic/tune.py` tunes them on the **training split only** and saves them to `outputs/metrics/rulebook_tuned_params.json`, which `run_engine` then uses automatically.

### Engine (`src/symbolic/engine.py`)

* **Generic condition functions:** `count` (entities of a class overall / in a region / in a zone), `n_regions` (regions holding at least *k* entities), `output` (a value decided earlier).
* **Stratified execution:** outputs are decided in rulebook order, so referral can depend on grade and DME.
* **Selection:** the highest satisfied outcome wins; every fired rule is still recorded.
* **Trace per decision:** fired and failed rules, each condition's actual value vs target, supporting lesion IDs, the **why-not** for the next-higher outcome, a **counterfactual** (what would have to change), mean evidence confidence, and a template explanation generated only from the trace.

Example output:

```
Moderate NPDR — rule R3 (Moderate NPDR): 4 haemorrhages found (needs 1); 115 hard exudates found (needs 1).
   Not Severe NPDR or PDR (sight-threatening): 0 of 4 quadrants have at least 5 haemorrhages (needs 4).
DME risk: exudates within the macula — rule R9: 37 hard exudates lie within 1 disc diameter of the fovea.
Referable: refer to an ophthalmologist — rule R10: DR grade is 2 (moderate or worse); exudates threaten the macula (DME 2).
```

Run the unit tests with `python -m tests.test_rules`.

## 11. Evaluation and metrics

| Stage | Metric | Meaning |
|---|---|---|
| Lesions | **AUPRC**, Dice@0.5 | Finding rare lesion pixels without false alarms (IDRiD challenge metric) |
| Landmarks | Median error in disc diameters; % within 0.5 DD | Localisation accuracy, scale-free |
| Scene graph | Count correlation, presence and quadrant agreement | Does the structure match expert annotation? |
| DR grade | **Quadratic weighted kappa (QWK)**, accuracy, macro-F1, confusion matrix | 5-class, and 4-class with grades 3 + 4 merged |
| DME | Accuracy, QWK | IDRiD DME labels |
| Referral | Sensitivity, specificity | The screening decision |
| Uncertainty | 95% bootstrap confidence intervals | Is a difference real or test-set noise? |

Planned for Phase 2: concept-intervention faithfulness, lesion-removal tests against attention and Grad-CAM, calibration (ECE, Brier) for the probabilistic engine, and oracle error decomposition.

## 12. Design decisions

* **Working resolution 1440 px** for segmentation (IDRiD is 4288 px), so microaneurysms stay a few pixels wide; 512 px patches fit 6 GB of VRAM.
* **Quadrants** are centred on the fovea; the axis is the fovea–optic disc line; *nasal* is the optic-disc side.
* **Macula** = within 1 disc diameter (DD) of the fovea, matching the IDRiD DME definition.
* **Fovea heuristic** (when no model or label is available): average offset from the optic disc measured on 413 IDRiD images; 0.22 DD median error.
* **Minimum lesion size** at original resolution: MA 3 px, HE / EX 10 px, SE 30 px.
* **No test-set tuning:** every threshold is tuned on training images only.
* **Explanations are template-based** (no language model), so every sentence maps to a recorded rule or condition.

## 13. Known limitations

* **Grades 3 and 4 cannot be separated** by rules: venous beading, IRMA and neovascularization are not perceived. Grade 3 currently means "severe or proliferative". FGADR labels would remove this limitation.
* **ICDR thresholds were defined for clinical examination**, not a single 45° photograph; the haemorrhage-per-quadrant threshold is a tuned parameter, and its sensitivity will be reported.
* **No image here has both lesion masks and a DR grade,** so the oracle test needs the DDR lesion subset or the FGADR Seg-set (which has both).
* **Soft exudates are rare** (about 1.5 per image) and the weakest concept; no rule depends on them alone.
* The segmenter is trained on **54 images**; performance on other cameras (APTOS, DDR) is still to be measured.

## 14. Troubleshooting

| Problem | Fix |
|---|---|
| `torch.cuda.is_available()` is False | Reinstall torch with the CUDA index URL from Setup; update the NVIDIA driver |
| CUDA out of memory | `--batch 2` for training; close other GPU apps |
| DataLoader hangs on Windows | `--workers 0` |
| `run_phase2.ps1` is blocked | Run it with `powershell -ExecutionPolicy Bypass -File .\run_phase2.ps1` |
| "No scene graphs yet" in the visualizer | Run `build_scene_graph` first |
| Reasoning tab says no decision | Run `python -m src.symbolic.run_engine --variant <variant>` |
| A mask looks entirely positive | Masks saved as RGBA are handled in `load_mask` (alpha channel ignored) |

## 15. Roadmap

| Status | Work |
|---|---|
| ✅ | Phase 1: manifest, lesion segmenter, landmarks, scene graphs, visualizer |
| ✅ | Rulebook v1, execution engine with provenance, Reasoning tab, live interventions |
| ✅ | Grading evaluation on IDRiD with tuned thresholds (QWK 0.72) |
| 🔄 | Exudate-in-macula threshold for DME and referral specificity |
| ⏳ | Faithfulness evaluation: automated concept interventions, lesion-removal tests |
| ⏳ | Grading on APTOS and DDR (camera and population shift) |
| ⏳ | Baselines: ViT + attention rollout, CNN + Grad-CAM, concept bottleneck model, decision tree |
| ⏳ | Probabilistic engine (ProbLog / Scallop): confidences propagate to the grade |
| ⏳ | Oracle error decomposition (DDR lesion subset / FGADR) |
| ⏳ | Generality demo: same engine, new rulebook, CLEVR scene graphs |
| ⏳ | Paper (target: MICCAI 2027) and thesis |

## 16. References

* Wilkinson C.P. et al. *Proposed international clinical diabetic retinopathy and diabetic macular edema disease severity scales.* Ophthalmology, 2003.
* Porwal P. et al. *Indian Diabetic Retinopathy Image Dataset (IDRiD).* Data, 2018.
* Li T. et al. *Diagnostic assessment of deep learning algorithms for diabetic retinopathy screening* (DDR). Information Sciences, 2019.
* Koh P.W. et al. *Concept Bottleneck Models.* ICML, 2020.
* Yi K. et al. *Neural-Symbolic VQA.* NeurIPS, 2018.
* Manhaeve R. et al. *DeepProbLog.* NeurIPS, 2018.
* Ronneberger O. et al. *U-Net.* MICCAI, 2015.
