"""Unit tests for the rulebook + engine on hand-made scene graphs.

    python -m tests.test_rules
"""
from src import config as C
from src.symbolic.engine import Engine

ENG = Engine.load(C.ROOT / "rules" / "dr_icdr_v1.json").with_params(min_ma=1, min_other=1, he_per_quadrant=2)
QUADS = ["q_ST", "q_SN", "q_IN", "q_IT"]


def graph(lesions):
    """lesions: list of (class, quadrant, in_macula)"""
    ents, rels = [], []
    for i, (c, q, mac) in enumerate(lesions):
        lid = f"{c}_{i}"
        ents.append({"id": lid, "type": "lesion", "attrs": {"class": c, "conf": 0.9}})
        rels.append([lid, "located_in", q])
        if mac:
            rels.append([lid, "within", "macula"])
    return {"image_id": "test", "entities": ents, "relations": rels}


def out(g, name="grade"):
    return ENG.run(g)["outputs"][name]["value"]


def test_all():
    assert out(graph([])) == 0, "empty retina -> grade 0"
    assert out(graph([("MA", "q_ST", False)])) == 1, "MA only -> mild"
    assert out(graph([("MA", "q_ST", False), ("HE", "q_SN", False)])) == 2, "MA + HE -> moderate"
    assert out(graph([("SE", "q_ST", False)])) == 2, "soft exudate -> moderate"
    sev = [("HE", q, False) for q in QUADS for _ in range(2)]
    assert out(graph(sev)) == 3, "2 HE in all 4 quadrants (theta=2) -> severe"
    assert out(graph(sev[:-1])) == 2, "one quadrant below theta -> moderate"
    assert out(graph([("EX", "q_ST", False)]), "dme") == 1, "exudate outside macula -> DME 1"
    assert out(graph([("EX", "q_ST", True)]), "dme") == 2, "exudate in macula -> DME 2"
    assert out(graph([("EX", "q_ST", True)]), "referable") == 1, "DME 2 -> referable"
    assert out(graph([("MA", "q_ST", False)]), "referable") == 0, "mild -> not referable"

    d = ENG.run(graph(sev[:-1]))
    wn = d["outputs"]["grade"]["why_not_higher"][0]
    assert wn["rule"] == "R4" and wn["needs"][0]["current"] == 3, "why-not names the missing quadrant count"
    # sufficiency: the trace alone re-derives the decision
    fired = [r for r in d["trace"] if r["output"] == "grade" and r["status"] == "fired"]
    assert max(r["value"] for r in fired) == d["outputs"]["grade"]["value"]
    # intervention: removing every HE must lower the grade to what the trace allows
    no_he = graph([l for l in [("MA", "q_ST", False)] + sev if l[0] != "HE"])
    assert out(no_he) == 1
    print("all rule tests passed")


if __name__ == "__main__":
    test_all()
