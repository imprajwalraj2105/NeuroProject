"""Pure drawing / data helpers for the visualizer (no Streamlit here, so they can
be tested and reused in notebooks or the paper's figures)."""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from src import config as C
from src.common.imageio import load_mask, load_rgb
from src.perception import landmarks as L


# ------------------------------------------------------------------ loading
def list_variants():
    return sorted(p.name for p in C.SCENE_DIR.iterdir() if p.is_dir() and any(p.glob("*.json")))


def list_graphs(variant):
    return sorted(p.stem for p in (C.SCENE_DIR / variant).glob("*.json"))


def load_graph(variant, image_id):
    return json.loads((C.SCENE_DIR / variant / f"{image_id}.json").read_text())


def load_manifest():
    return pd.read_csv(C.MANIFEST) if C.MANIFEST.exists() else None


def lesion_masks(graph, variant, scale_width):
    """Lesion masks resized for display. Ground truth for 'gt', probability maps
    thresholded for 'pred_*'. Max-style downscaling keeps tiny MA visible."""
    man = load_manifest()
    W, H = graph["entities"][0]["attrs"]["width"], graph["entities"][0]["attrs"]["height"]
    size = (scale_width, round(H * scale_width / W))
    out = {}
    for les in C.LESIONS:
        m = None
        if variant == "gt" and man is not None:
            row = man[man.image_id == graph["image_id"]]
            if len(row):
                m = load_mask(row.iloc[0][f"mask_{les}"], (H, W))
        elif variant.startswith("pred_"):
            f = C.PRED_DIR / variant[5:] / f"{graph['image_id']}_{les}.png"
            if f.exists():
                m = np.array(Image.open(f)) >= int(C.PROB_THRESHOLD * 255)
        if m is not None:
            out[les] = cv2.resize(m.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0
    return out


# ------------------------------------------------------------------ drawing
def _pt(xy, s):
    return int(round(xy[0] * s)), int(round(xy[1] * s))


def draw_overlay(graph, variant, width=1400, show=("MA", "HE", "EX", "SE"), alpha=0.55,
                 landmarks=True, quadrants=True, macula=True, highlight=None):
    rgb = load_rgb(graph["image_path"])
    H, W = rgb.shape[:2]
    s = width / W
    img = cv2.resize(rgb, (width, round(H * s)), interpolation=cv2.INTER_AREA)
    base = img.copy()
    thick = max(1, width // 500)

    masks = lesion_masks(graph, variant, width)
    for les in C.LESIONS:
        if les in show and les in masks:
            col = np.array(C.LESION_COLORS[les], np.uint8)
            m = masks[les]
            img[m] = (alpha * col + (1 - alpha) * base[m]).astype(np.uint8)
    lesions = [e for e in graph["entities"] if e["type"] == "lesion" and e["attrs"]["class"] in show]
    for e in lesions:  # small rings so microaneurysms are findable
        if e["attrs"]["class"] == "MA":
            cv2.circle(img, _pt(e["attrs"]["centroid"], s), max(4, width // 180), C.LESION_COLORS["MA"], thick)

    ents = {e["id"]: e for e in graph["entities"]}
    od, fv = ents["optic_disc"]["attrs"], ents["fovea"]["attrs"]
    lm = L.Landmarks(od["center"][0], od["center"][1], od["diameter_px"], fv["center"][0], fv["center"][1],
                     od.get("source", ""), fv.get("source", ""))
    if quadrants:
        f = np.array([lm.fovea_x, lm.fovea_y])
        ax = np.array([lm.od_x, lm.od_y]) - f
        ax /= np.linalg.norm(ax) + 1e-9
        perp = np.array([ax[1], -ax[0]])
        R = 2 * max(W, H)
        for v in (ax, perp):
            p1, p2 = f - R * v, f + R * v
            cv2.line(img, _pt(p1, s), _pt(p2, s), (255, 255, 255), thick, cv2.LINE_AA)
        # quadrant labels, 1.6 disc diameters out along each diagonal
        for name in L.QUADRANTS:
            nasal = 1 if "nasal" in name else -1
            sup_dir = perp if perp @ np.array([0, -1]) > 0 else -perp
            sup = 1 if name.startswith("supero") else -1
            p = f + 1.6 * lm.od_diameter * (nasal * ax + sup * sup_dir)
            cv2.putText(img, L.QUADRANT_SHORT[name], _pt(p, s), cv2.FONT_HERSHEY_SIMPLEX,
                        width / 1400, (255, 255, 255), thick + 1, cv2.LINE_AA)
    if macula:
        cv2.circle(img, _pt((lm.fovea_x, lm.fovea_y), s), int(C.MACULA_RADIUS_DD * lm.od_diameter * s),
                   (0, 200, 255), thick + 1, cv2.LINE_AA)
    if landmarks:
        cv2.circle(img, _pt((lm.od_x, lm.od_y), s), int(lm.od_diameter * s / 2), (0, 122, 255), thick + 1,
                   cv2.LINE_AA)
        cv2.drawMarker(img, _pt((lm.fovea_x, lm.fovea_y), s), (0, 200, 255), cv2.MARKER_CROSS,
                       max(12, width // 60), thick + 1)
    if highlight and highlight in ents and ents[highlight]["type"] == "lesion":
        x, y, w, h = ents[highlight]["attrs"]["bbox"]
        pad = 12 / s
        cv2.rectangle(img, _pt((x - pad, y - pad), s), _pt((x + w + pad, y + h + pad), s), (255, 255, 255),
                      thick + 1)
    return Image.fromarray(img)


# ------------------------------------------------------------------ tables
def counts_table(graph):
    sm = graph["summary"]
    rows = []
    for les in C.LESIONS:
        c = sm["lesion_counts"][les]
        rows.append({"Lesion": f"{C.LESION_NAMES[les]} ({les})", "Total": c["total"],
                     "ST": c["ST"], "SN": c["SN"], "IN": c["IN"], "IT": c["IT"],
                     "Quadrants with": sm["quadrants_with"][les],
                     "In macula": sm["macula_counts"].get(les, 0),
                     "Area (DD²)": sm["total_area_dd2"][les]})
    return pd.DataFrame(rows)


def lesion_table(graph):
    q_of = {s: o for s, p, o in graph["relations"] if p == "located_in"}
    mac = {s for s, p, o in graph["relations"] if p == "within"}
    rows = []
    for e in graph["entities"]:
        if e["type"] != "lesion":
            continue
        a = e["attrs"]
        rows.append({"id": e["id"], "class": a["class"], "quadrant": q_of.get(e["id"], "")[2:],
                     "in_macula": e["id"] in mac, "area_px": a["area_px"], "area_dd2": a["area_dd2"],
                     "dist_fovea_dd": a["dist_fovea_dd"], "conf": a["conf"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ graph view
def graph_html(graph, mode="grouped", max_per_class=15, height=620):
    """Interactive vis-network graph. 'grouped' = one node per lesion class per
    region (readable); 'detailed' = individual lesions (largest first)."""
    ents = graph["entities"]
    nodes, edges = [], []

    def node(i, label, group, title, size=18, shape="dot"):
        nodes.append({"id": i, "label": label, "group": group, "title": title, "size": size, "shape": shape})

    node("retina", "Retina", "image", "image", 30, "box")
    node("optic_disc", "Optic disc", "landmark", json.dumps(next(e for e in ents if e["id"] == "optic_disc")["attrs"]), 24)
    node("fovea", "Fovea", "landmark", json.dumps(next(e for e in ents if e["id"] == "fovea")["attrs"]), 24)
    for e in ents:
        if e["type"] == "region":
            label = e["attrs"]["name"].capitalize() + (f" ({e['id'][2:]})" if e["id"].startswith("q_") else "")
            node(e["id"], label, "region", json.dumps(e["attrs"]), 22, "ellipse")
    for s, p, o in graph["relations"]:
        if p in ("part_of", "centred_on"):
            edges.append({"from": s, "to": o, "label": p})

    q_of = {s: o for s, p, o in graph["relations"] if p == "located_in"}
    mac = {s for s, p, o in graph["relations"] if p == "within"}
    lesions = [e for e in ents if e["type"] == "lesion"]
    if mode == "grouped":
        groups = {}
        for e in lesions:
            key = (e["attrs"]["class"], q_of[e["id"]])
            groups.setdefault(key, []).append(e)
        for (cls, q), es in groups.items():
            gid = f"{cls}@{q}"
            node(gid, f"{cls} ×{len(es)}", cls, f"{C.LESION_NAMES[cls]}: {len(es)} in {q[2:]}",
                 float(10 + min(22, 4 * np.log1p(len(es)))))
            edges.append({"from": gid, "to": q, "label": "located_in"})
            n_mac = sum(e["id"] in mac for e in es)
            if n_mac:
                edges.append({"from": gid, "to": "macula", "label": f"within ×{n_mac}", "dashes": True})
    else:
        for cls in C.LESIONS:
            es = sorted([e for e in lesions if e["attrs"]["class"] == cls], key=lambda e: -e["attrs"]["area_px"])
            for e in es[:max_per_class]:
                a = e["attrs"]
                node(e["id"], e["id"], cls,
                     f"{C.LESION_NAMES[cls]} | area {a['area_px']} px | {a['dist_fovea_dd']} DD from fovea | conf {a['conf']}",
                     8 + min(14, np.sqrt(a["area_px"]) / 6))
                edges.append({"from": e["id"], "to": q_of[e["id"]], "label": "located_in"})
                if e["id"] in mac:
                    edges.append({"from": e["id"], "to": "macula", "label": "within", "dashes": True})

    colors = {"image": "#8e8e93", "landmark": "#0a84ff", "region": "#5ac8fa"}
    colors.update({k: "#%02x%02x%02x" % v for k, v in C.LESION_COLORS.items()})
    groups_js = {g: {"color": {"background": c, "border": c}, "font": {"color": "#e5e5ea"}} for g, c in colors.items()}
    return f"""
<div id="net" style="height:{height}px;border:1px solid #3a3a3c;border-radius:8px;background:#1c1c1e"></div>
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<script>
const nodes = new vis.DataSet({json.dumps(nodes)});
const edges = new vis.DataSet({json.dumps(edges)});
const opts = {{
  groups: {json.dumps(groups_js)},
  nodes: {{font: {{color: "#e5e5ea", size: 14}}}},
  edges: {{arrows: "to", color: {{color: "#636366"}}, font: {{color: "#aeaeb2", size: 10, strokeWidth: 0}},
          smooth: {{type: "continuous"}}}},
  physics: {{solver: "forceAtlas2Based", forceAtlas2Based: {{gravitationalConstant: -60, springLength: 110}},
            stabilization: {{iterations: 250}}}},
  interaction: {{hover: true, tooltipDelay: 80}}
}};
new vis.Network(document.getElementById("net"), {{nodes, edges}}, opts);
</script>"""


# ------------------------------------------------------------------ reasoning (Phase 2)
DECISION_DIR = C.OUT / "decisions"


def load_decision(variant, image_id):
    f = DECISION_DIR / variant / f"{image_id}.json"
    return json.loads(f.read_text()) if f.exists() else None


def remove_concepts(graph, classes=(), quadrants=(), quadrant_class="HE"):
    """Intervention: delete lesion entities (all of some classes, or one class
    in some quadrants) and their relations. Used for the live faithfulness demo."""
    loc = {s: o for s, p, o in graph["relations"] if p == "located_in"}
    drop = {e["id"] for e in graph["entities"] if e["type"] == "lesion" and (
        e["attrs"]["class"] in classes or
        (e["attrs"]["class"] == quadrant_class and loc.get(e["id"], "")[2:] in quadrants))}
    g = dict(graph)
    g["entities"] = [e for e in graph["entities"] if e["id"] not in drop]
    g["relations"] = [r for r in graph["relations"] if r[0] not in drop]
    return g, len(drop)


def _esc(s):
    return str(s).replace('"', "'")


def trace_dot(decision, show_failed=True):
    """Proof tree as Graphviz DOT: outputs <- chosen rule <- conditions <- evidence,
    plus the nearest higher rule that failed (dashed) for the why-not answer."""
    tr = {r["id"]: r for r in decision["trace"]}
    L = ['digraph T { rankdir=RL; bgcolor="transparent"; nodesep=0.25; ranksep=0.45;',
         'node [fontname="Helvetica" fontsize=10 shape=box style="rounded,filled" color="#9CA3AF" fillcolor="#F3F4F6"];',
         'edge [color="#6B7280" arrowsize=0.6];']
    for name, o in decision["outputs"].items():
        L.append(f'"out_{name}" [label="{name.upper()}\\n{_esc(o["label"])}" fillcolor="#DBEAFE" color="#2E5EAA" penwidth=1.6];')
        rid = o["rule"]
        if rid:
            r = tr[rid]
            L.append(f'"{name}_{rid}" [label="{rid}\\n{_esc(r["name"])}" fillcolor="#DCFCE7" color="#16A34A"];')
            L.append(f'"{name}_{rid}" -> "out_{name}" [label="fired" fontsize=8];')
            for k, c in enumerate(r["conditions"]):
                if not c["ok"]:
                    continue
                cid = f"{name}_{rid}_c{k}"
                L.append(f'"{cid}" [label="{_esc(c["text"])}" fillcolor="white" fontsize=9];')
                L.append(f'"{cid}" -> "{name}_{rid}";')
                if c["fn"] == "output":
                    L.append(f'"out_{c["args"]["name"]}" -> "{cid}" [style=dotted];')
                elif c["evidence"]:
                    ev = c["evidence"]
                    lab = ", ".join(ev[:4]) + (f" … (+{len(ev) - 4})" if len(ev) > 4 else "")
                    L.append(f'"{cid}_ev" [label="evidence: {_esc(lab)}" shape=note fillcolor="#FEF3C7" color="#D97706" fontsize=8];')
                    L.append(f'"{cid}_ev" -> "{cid}" [style=dashed];')
        if show_failed and o["why_not_higher"]:
            wn = o["why_not_higher"][0]
            r = tr[wn["rule"]]
            fid = f"{name}_{wn['rule']}_x"
            L.append(f'"{fid}" [label="{wn["rule"]} not met\\n{_esc(r["name"])}\\n- ' +
                     "\\n- ".join(_esc(b) for b in wn["blocked_by"][:3]) +
                     '" fillcolor="#FEE2E2" color="#DC2626" style="rounded,filled,dashed" fontsize=8];')
            L.append(f'"{fid}" -> "out_{name}" [style=dashed color="#DC2626" label="why not higher" fontsize=8];')
    L.append("}")
    return "\n".join(L)


def rules_table(decision):
    rows = []
    for r in decision["trace"]:
        rows.append({"rule": r["id"], "output": r["output"], "gives": r["value"], "status": r["status"],
                     "name": r["name"],
                     "conditions": " | ".join(("✓ " if c["ok"] else "✗ ") + c["text"] for c in r.get("conditions", []))
                     or r.get("reason", "")})
    return pd.DataFrame(rows)
