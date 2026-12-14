# NeuroDR: Explainable Visual AI through Neuro-Symbolic Execution

The neural network only **perceives**: it finds lesions and landmarks. What it perceives is written into a structured **scene graph** of entities, attributes and relations. In Phase 2, a domain-agnostic **symbolic engine** will execute clinical rules over that graph, so the reasoning trace *is* the decision. Diabetic retinopathy (DR) is the case study.

```
Fundus image → M1 lesion segmenter ─┐
             → M2 landmarks ────────┴→ M3 scene graph → (Phase 2) M4 rulebook + M5 engine → grade + trace
```

## Setup (Windows, RTX GPU)

```bash
conda create -n neuro_dr python=3.11 -y
conda activate neuro_dr
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # must print True
```

Run every command from this folder (`E:\NeuroDR`).

## Run order

| Step | Command | Time (RTX 3050) | Output |
|---|---|---|---|
| M0 manifest | `python -m src.data.build_manifest` | seconds | `outputs/manifest.csv` |
| M3 scene graphs from ground truth | `python -m src.scene.build_scene_graph --variant gt` | ~3 min | `outputs/scene_graphs/gt/` |
| M1 train segmenter | `python -m src.perception.train_segmenter` | ~20–40 min | `outputs/checkpoints/unet_r34/` |
| M1 predict + evaluate (IDRiD test) | `python -m src.perception.predict_lesions --split test --eval` | ~5 min | `outputs/predictions/unet_r34/`, `outputs/metrics/` |
| M2 train landmark model | `python -m src.perception.train_landmarks` | ~10 min | `outputs/checkpoints/landmarks_r34.pt` |
| M2 predict landmarks | `python -m src.perception.train_landmarks --predict --subset segmentation --split test` | ~1 min | `outputs/landmarks/landmarks_pred.csv` |
| M3 scene graphs from the model | `python -m src.scene.build_scene_graph --variant pred --run unet_r34 --split test --landmarks model` | ~1 min | `outputs/scene_graphs/pred_unet_r34/` |
| Visualizer | `streamlit run app/visualizer.py` | | opens in the browser |

The manifest and the ground-truth scene graphs are already built. You can open the visualizer straight away.

**If training runs out of GPU memory:** use `--batch 2`. **If the DataLoader hangs on Windows:** use `--workers 0`.

## Data (in `data/`, not committed to git)

| Dataset | What is used | Role |
|---|---|---|
| IDRiD A (segmentation) | 81 images, masks for MA/HE/EX/SE/optic disc | Train/test the segmenter; ground-truth scene graphs |
| IDRiD B + C (grading, localization) | 516 images, DR grade, optic disc + fovea points | Landmark model; grading evaluation (Phase 2) |
| APTOS 2019 | 3,662 graded images | Grading evaluation (Phase 2); ViT baseline |
| DDR | 12,522 graded images (grading part only, no lesion masks) | Extra grading evaluation (Phase 2) |

FGADR is **not** downloaded. The `data/FGADR` folder only holds the project's website files, and the real data needs an access request.

## Design decisions (documented, tunable in `src/config.py`)

- **Working resolution 1440 px** wide for segmentation (IDRiD is 4288 px), so that microaneurysms stay a few pixels wide.
- **Quadrants** are centred on the fovea. The axis is the fovea–optic disc line, and *nasal* is the optic-disc side.
- **Macula** = within 1 disc diameter (DD) of the fovea. All distances in the scene graph are in DD, so they are scale-free.
- **Fovea for the IDRiD segmentation images:** this set has no fovea labels, so it is placed by anatomy. The average offset from the optic disc was measured on 413 IDRiD images. On the IDRiD test set this gives a median error of 0.22 DD, with 97.5% of images within 0.5 DD (`outputs/metrics/landmark_heuristic_idrid_test.json`). The trained landmark model replaces it.
- **Minimum lesion size** in px at the original resolution: MA 3, HE 10, EX 10, SE 30.

## Scene graph format (`outputs/scene_graphs/<variant>/<image_id>.json`)

```json
{
  "entities":  [{"id": "HE_3", "type": "lesion", "attrs": {"class": "HE", "area_px": 812, "dist_fovea_dd": 1.4, "conf": 0.91}}, "..."],
  "relations": [["HE_3", "located_in", "q_ST"], ["EX_2", "within", "macula"], "..."],
  "summary":   {"lesion_counts": {"HE": {"total": 15, "ST": 3, "SN": 7, "IN": 0, "IT": 5}}, "quadrants_with": {"HE": 3}},
  "facts":     ["count(he, all, 15).", "quadrants_with(he, 3).", "within(ex_2, macula).", "..."]
}
```

`facts` is exactly what the Phase 2 rule engine will read.
