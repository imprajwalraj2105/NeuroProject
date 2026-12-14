"""NeuroDR visualizer - what the pipeline has produced so far.

    streamlit run app/visualizer.py

Pages
  Overview   goal, pipeline, module status, datasets, metrics
  Explorer   one image: lesion overlays, landmarks + quadrants, interactive
             scene graph, concept tables, symbolic facts, GT vs prediction
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from app import render as R
from src import config as C

st.set_page_config(page_title="NeuroDR - Neuro-Symbolic Visual Reasoning", layout="wide")


# ------------------------------------------------------------------ cached loaders
@st.cache_data(show_spinner=False)
def manifest():
    return R.load_manifest()


@st.cache_data(show_spinner=False)
def graph(variant, image_id):
    return R.load_graph(variant, image_id)


@st.cache_data(show_spinner="Drawing overlay...", max_entries=64)
def overlay(variant, image_id, width, show, alpha, lm, quad, mac, hl):
    return R.draw_overlay(graph(variant, image_id), variant, width, show, alpha, lm, quad, mac, hl)


@st.cache_data(show_spinner=False)
def all_summaries(variant):
    rows = []
    for gid in R.list_graphs(variant):
        g = graph(variant, gid)
        s = g["summary"]
        rec = {"image_id": gid, "split": g["split"]}
        for les in C.LESIONS:
            rec[les] = s["lesion_counts"][les]["total"]
            rec[f"{les}_quadrants"] = s["quadrants_with"][les]
            rec[f"{les}_macula"] = s["macula_counts"].get(les, 0)
        rows.append(rec)
    return pd.DataFrame(rows)


def read_json(p):
    return json.loads(p.read_text()) if p.exists() else None


# ------------------------------------------------------------------ overview
def page_overview():
    st.title("Explainable Visual AI through Neuro-Symbolic Execution")
    st.caption("Case study: Diabetic Retinopathy · perception → scene graph → symbolic execution → trace")
    st.markdown(
        "**Goal:** the neural network only *perceives* (lesions, landmarks). Perception is written into a "
        "structured **scene graph**; a domain-agnostic **symbolic engine** executes clinical rules over it, so "
        "the reasoning trace *is* the decision process.")

    st.graphviz_chart("""
digraph G { rankdir=LR; bgcolor="transparent";
 node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=11 color="#636366" fontcolor="#1c1c1e"];
 img  [label="Fundus image" fillcolor="#e5e5ea"];
 m1   [label="M1 Lesion segmenter\\nU-Net · MA HE EX SE" fillcolor="#ffd6d3"];
 m2   [label="M2 Landmarks\\noptic disc · fovea" fillcolor="#ffd6d3"];
 m3   [label="M3 Scene graph\\nentities · relations · facts" fillcolor="#d4f5dd"];
 m4   [label="M4 DR rulebook\\nICDR (plug-in)" fillcolor="#dbe9ff" style="rounded,filled,dashed"];
 m5   [label="M5 Execution engine" fillcolor="#dbe9ff" style="rounded,filled,dashed"];
 out  [label="Grade + reasoning trace" fillcolor="#dbe9ff" style="rounded,filled,dashed"];
 img -> m1 -> m3; img -> m2 -> m3; m3 -> m5; m4 -> m5; m5 -> out;
}""")
    st.caption("Solid = built (Phase 1) · dashed = Phase 2")

    st.subheader("Module status")
    seg_runs = [p.name for p in C.CKPT_DIR.iterdir() if (p / "best.pt").exists()] if C.CKPT_DIR.exists() else []
    pred_runs = [p.name for p in C.PRED_DIR.iterdir() if p.is_dir() and any(p.iterdir())] if C.PRED_DIR.exists() else []
    variants = R.list_variants() if C.SCENE_DIR.exists() else []
    status = [
        ("M0 Unified manifest", C.MANIFEST.exists(), f"{len(manifest())} images" if C.MANIFEST.exists() else "run src.data.build_manifest"),
        ("M1 Segmenter trained", bool(seg_runs), ", ".join(seg_runs) or "run src.perception.train_segmenter"),
        ("M1 Lesion predictions", bool(pred_runs), ", ".join(pred_runs) or "run src.perception.predict_lesions"),
        ("M2 Landmark model", (C.CKPT_DIR / "landmarks_r34.pt").exists(),
         "trained" if (C.CKPT_DIR / "landmarks_r34.pt").exists() else "heuristic in use (run src.perception.train_landmarks)"),
        ("M3 Scene graphs", bool(variants),
         ", ".join(f"{v}: {len(R.list_graphs(v))}" for v in variants) or "run src.scene.build_scene_graph"),
        ("M4 Rulebook", (C.ROOT / "rules" / "dr_icdr_v1.json").exists(), "rules/dr_icdr_v1.json · ICDR grade, DME, referral"),
        ("M5 Execution engine", (C.OUT / "decisions").exists() and any((C.OUT / "decisions").iterdir()),
         ", ".join(f"{p.name}: {len(list(p.glob('*.json')))}" for p in sorted((C.OUT / "decisions").iterdir()) if p.is_dir())
         if (C.OUT / "decisions").exists() else "run src.symbolic.run_engine"),
    ]
    st.dataframe(pd.DataFrame([{"Module": m, "Done": "✅" if ok else "⏳", "Detail": d} for m, ok, d in status]),
                 hide_index=True, width="stretch")

    man = manifest()
    if man is not None:
        st.subheader("Datasets (unified manifest)")
        c1, c2 = st.columns([3, 2])
        tab = man.groupby(["source", "subset", "split"]).size().rename("images").reset_index()
        c1.dataframe(tab, hide_index=True, width="stretch")
        g = man.dropna(subset=["dr_grade"]).groupby(["dr_grade", "source"]).size().unstack(fill_value=0)
        g.index = [f"{int(i)}" for i in g.index]
        c2.markdown("**ICDR grade distribution**")
        c2.bar_chart(g)

    st.subheader("Results so far")
    cols = st.columns(2)
    heur = read_json(C.METRICS_DIR / "landmark_heuristic_idrid_test.json")
    lmm = read_json(C.METRICS_DIR / "landmarks_model_idrid_test.json")
    with cols[0]:
        st.markdown("**Landmarks (IDRiD test, error in disc diameters)**")
        rows = []
        if heur:
            rows.append({"Method": "Heuristic", "OD median DD": round(heur["od_heuristic_err_dd_median"], 3),
                         "Fovea median DD": round(heur["fovea_from_gt_od_err_dd_median"], 3),
                         "Fovea < 0.5 DD": f"{heur['fovea_within_0.5dd']:.0%}", "n": heur["n"]})
        if lmm:
            rows.append({"Method": "ResNet34 model", "OD median DD": lmm["od"]["median_dd"],
                         "Fovea median DD": lmm["fovea"]["median_dd"],
                         "Fovea < 0.5 DD": f"{lmm['fovea']['within_0.5dd']:.0%}", "n": 103})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch") if rows else st.info("No landmark metrics yet.")
    with cols[1]:
        st.markdown("**Lesion segmentation (IDRiD test)**")
        segm = sorted(C.METRICS_DIR.glob("segmentation_*.json"))
        if segm:
            m = read_json(segm[-1])
            st.dataframe(pd.DataFrame([{"Lesion": k, "AUPR": m[k]["aupr"], "Dice@0.5": m[k]["dice"]} for k in C.LESIONS]
                                      + [{"Lesion": "mean", "AUPR": m["mean_aupr"], "Dice@0.5": None}]),
                         hide_index=True, width="stretch")
            st.caption(segm[-1].name)
        else:
            st.info("Train the segmenter, then run predict_lesions --eval.")
    for run in seg_runs:
        h = read_json(C.CKPT_DIR / run / "history.json")
        if h:
            df = pd.DataFrame(h).set_index("epoch")
            st.markdown(f"**Training curve · {run}**")
            c1, c2 = st.columns(2)
            c1.line_chart(df[["loss"]])
            vcols = [c for c in df.columns if c.startswith("aupr_")]
            if vcols:
                c2.line_chart(df[vcols].dropna())

    reasoning = sorted(C.METRICS_DIR.glob("reasoning_*.json"))
    if reasoning:
        st.subheader("Reasoning results (rule engine vs true grade)")
        for f in reasoning:
            m = read_json(f)
            g5, g4, r = m["grade_5class"], m["grade_4class_merged34"], m["referable"]
            st.markdown(f"**{f.stem.replace('reasoning_', '')}** · n = {g5['n']}")
            c = st.columns(5)
            c[0].metric("QWK (5-class)", g5["qwk"], help=f"95% CI {g5['qwk_ci95']}")
            c[1].metric("QWK (3+4 merged)", g4["qwk"])
            c[2].metric("Accuracy", f"{g5['accuracy']:.0%}")
            c[3].metric("Referable sens / spec", f"{r['sensitivity']:.0%} / {r['specificity']:.0%}"
                        if r["sensitivity"] is not None and r["specificity"] is not None else "–")
            c[4].metric("DME accuracy", f"{m['dme']['accuracy']:.0%}" if "dme" in m else "–")
            st.dataframe(pd.DataFrame(g5["confusion"], index=[f"true {i}" for i in range(5)],
                                      columns=[f"pred {i}" for i in range(5)]), width="stretch")
        tuned = read_json(C.METRICS_DIR / "rulebook_tuned_params.json")
        if tuned:
            st.caption(f"Thresholds tuned on the training split only (n={tuned['n_train']}, train QWK {tuned['train_qwk']}): {tuned['params']}")

    if variants:
        v = "gt" if "gt" in variants else variants[0]
        st.subheader(f"Scene-graph statistics · {v}")
        s = all_summaries(v)
        c1, c2, c3 = st.columns(3)
        c1.metric("Scene graphs", len(s))
        c2.metric("Lesion entities", int(s[C.LESIONS].sum().sum()))
        c3.metric("Images with exudates in macula", f"{(s['EX_macula'] > 0).mean():.0%}")
        st.bar_chart(s[C.LESIONS].mean().rename("mean lesions per image"))


# ------------------------------------------------------------------ explorer
def page_explorer():
    variants = R.list_variants() if C.SCENE_DIR.exists() else []
    if not variants:
        st.warning("No scene graphs yet. Run: `python -m src.scene.build_scene_graph --variant gt`")
        return
    sb = st.sidebar
    variant = sb.selectbox("Scene-graph source", variants,
                           format_func=lambda v: "Ground-truth masks" if v == "gt" else f"Model: {v[5:]}")
    ids = R.list_graphs(variant)
    image_id = sb.selectbox("Image", ids, format_func=lambda i: i.replace("idrid_seg_", ""))
    g = graph(variant, image_id)

    sb.markdown("---")
    show = tuple(les for les in C.LESIONS if sb.checkbox(f"{C.LESION_NAMES[les]} ({les})", True))
    alpha = sb.slider("Overlay opacity", 0.1, 1.0, 0.6, 0.05)
    lm = sb.checkbox("Optic disc + fovea", True)
    quad = sb.checkbox("Quadrants", True)
    mac = sb.checkbox("Macula (1 DD)", True)
    width = sb.select_slider("Render width", [900, 1200, 1600, 2000], 1200)

    st.title(image_id.replace("idrid_seg_", ""))
    p = g["perception"]
    st.caption(f"{g['source']} · {g['split']} · masks: {p['masks']} · optic disc: {p['optic_disc']} · "
               f"fovea: {p['fovea']} · {len(g['entities'])} entities · {len(g['relations'])} relations")

    t1, tR, t2, t3, t4, t5 = st.tabs(["Image + perception", "Reasoning", "Scene graph", "Concepts", "Symbolic facts",
                                      "GT vs prediction"])
    with tR:
        page_reasoning(variant, image_id, g)
    lt = R.lesion_table(g)
    with t1:
        c1, c2 = st.columns([4, 1])
        hl = None
        with c2:
            st.markdown("**Legend**")
            for les in C.LESIONS:
                r, gg, b = C.LESION_COLORS[les]
                st.markdown(f"<span style='color:rgb({r},{gg},{b});font-size:20px'>■</span> {C.LESION_NAMES[les]}",
                            unsafe_allow_html=True)
            st.markdown("<span style='color:#0a84ff'>○</span> optic disc &nbsp; <span style='color:#00c8ff'>✚</span> fovea",
                        unsafe_allow_html=True)
            if len(lt):
                hl = st.selectbox("Highlight lesion", ["(none)"] + list(lt.sort_values("area_px", ascending=False).id))
                hl = None if hl == "(none)" else hl
                if hl:
                    st.json(next(e for e in g["entities"] if e["id"] == hl)["attrs"])
        c1.image(overlay(variant, image_id, width, show, alpha, lm, quad, mac, hl), width="stretch")
    with t2:
        c1, c2 = st.columns([1, 1])
        mode = c1.radio("View", ["grouped", "detailed"], horizontal=True,
                        help="grouped = one node per lesion type per region; detailed = individual lesions")
        n = c2.slider("Max lesions per type (detailed)", 5, 60, 15) if mode == "detailed" else 15
        html = R.graph_html(g, mode, n)
        if hasattr(st, "iframe"):
            st.iframe(html, height=650)
        else:
            components.html(html, height=650)
        st.caption("Drag nodes, scroll to zoom, hover for attributes. Edges: located_in · within · part_of · centred_on")
    with t3:
        st.markdown("**Lesion counts by quadrant** (ST superotemporal · SN superonasal · IN inferonasal · IT inferotemporal)")
        st.dataframe(R.counts_table(g), hide_index=True, width="stretch")
        st.markdown(f"**All lesion entities** ({len(lt)})")
        st.dataframe(lt, hide_index=True, width="stretch", height=380)
    with t4:
        st.markdown("These facts are the exact input the Phase 2 rule engine will execute over.")
        c1, c2 = st.columns([3, 2])
        summary_facts = [f for f in g["facts"] if f.startswith(("count", "quadrants_with", "macula_count"))]
        c1.code("\n".join(summary_facts), language="prolog")
        with c2:
            st.markdown(f"{len(g['facts'])} facts in total")
            st.download_button("Download scene graph (JSON)", json.dumps(g, indent=1), f"{image_id}.json",
                               "application/json")
            with st.expander("Per-lesion facts"):
                st.code("\n".join(f for f in g["facts"] if not f.startswith(("count", "quadrants_with", "macula_count")))[:20000],
                        language="prolog")
    with t5:
        others = [v for v in variants if v != variant and image_id in R.list_graphs(v)]
        if not others:
            st.info("Only one scene-graph source exists for this image. After training, run predict_lesions and "
                    "build_scene_graph --variant pred to compare model output with ground truth here.")
        else:
            other = st.selectbox("Compare with", others)
            c1, c2 = st.columns(2)
            c1.markdown(f"**{variant}**")
            c1.image(overlay(variant, image_id, 900, show, alpha, lm, quad, mac, None), width="stretch")
            c2.markdown(f"**{other}**")
            c2.image(overlay(other, image_id, 900, show, alpha, lm, quad, mac, None), width="stretch")
            a, b = R.counts_table(g), R.counts_table(graph(other, image_id))
            st.dataframe(pd.DataFrame({"Lesion": a.Lesion, f"{variant} total": a.Total, f"{other} total": b.Total,
                                       f"{variant} quadrants": a["Quadrants with"],
                                       f"{other} quadrants": b["Quadrants with"]}),
                         hide_index=True, width="stretch")


def page_reasoning(variant, image_id, g):
    d = R.load_decision(variant, image_id)
    if d is None:
        st.info("No decision for this image yet. Run: `python -m src.symbolic.run_engine --variant " + variant + "`")
        return
    o = d["outputs"]
    c = st.columns(4)
    c[0].metric("DR grade", o["grade"]["value"], o["grade"]["label"], delta_color="off")
    c[1].metric("DME risk", o["dme"]["value"], o["dme"]["label"], delta_color="off")
    c[2].metric("Referral", "Refer" if o["referable"]["value"] else "Routine", delta_color="off")
    truth = g.get("ground_truth", {}).get("dr_grade")
    c[3].metric("True grade", "–" if truth is None else truth,
                "no grade label for this image" if truth is None else
                ("match" if truth == o["grade"]["value"] else f"off by {abs(truth - o['grade']['value'])}"),
                delta_color="off" if truth is None else ("normal" if truth == o["grade"]["value"] else "inverse"))
    st.markdown("**Explanation** (generated only from the executed rules)")
    st.code(d["explanation"], language=None)
    st.markdown("**Proof tree**: decision ← rule that fired ← conditions ← lesion evidence; red = nearest higher rule and why it failed")
    st.graphviz_chart(R.trace_dot(d), width="stretch")
    with st.expander("All rules and their conditions"):
        st.dataframe(R.rules_table(d), hide_index=True, width="stretch")
        st.caption(f"Rulebook {d['rulebook']} v{d['rulebook_version']} · parameters {d['params']} · "
                   f"mean evidence confidence {d['evidence_confidence']}")

    st.markdown("---")
    st.markdown("**Try an intervention** (faithfulness): remove concepts, re-execute the rules, and check that the decision "
                "changes exactly as the trace predicts.")
    c1, c2 = st.columns(2)
    drop_cls = c1.multiselect("Remove every lesion of type", C.LESIONS)
    drop_q = c2.multiselect("Remove haemorrhages in quadrant", ["ST", "SN", "IN", "IT"])
    if drop_cls or drop_q:
        from src.symbolic.run_engine import load_engine
        g2, n = R.remove_concepts(g, drop_cls, drop_q)
        d2 = load_engine().run(g2)
        o2 = d2["outputs"]
        st.markdown(f"Removed **{n}** lesion entities.")
        cc = st.columns(3)
        for col, k in zip(cc, ["grade", "dme", "referable"]):
            col.metric(k.upper(), o2[k]["value"], f"was {o[k]['value']}", delta_color="off")
        st.code(d2["explanation"], language=None)


page = st.sidebar.radio("Page", ["Overview", "Explorer"])
st.sidebar.markdown("---")
page_overview() if page == "Overview" else page_explorer()
