"""M5a - Symbolic execution engine (deterministic, with provenance).

The engine is DOMAIN-AGNOSTIC: it knows nothing about retinas. It reads
  * a scene graph  (entities, attributes, relations), and
  * a rulebook     (JSON: vocabulary, parameters, outputs, rules),
executes the rules, and returns a decision together with a full trace:
which rules fired, which conditions held, the entity ids that support each
condition (evidence), why higher outcomes were NOT reached, and the smallest
concept change that would flip the decision (counterfactual).

    from src.symbolic.engine import Engine
    eng = Engine.load("rules/dr_icdr_v1.json")
    decision = eng.run(scene_graph)          # dict, JSON-serialisable

Condition functions (all generic):
  count     number of entities of a class, overall / in a region / in a zone
  n_regions number of regions holding at least `min` entities of a class
  output    value of an output decided earlier (stratified evaluation)
"""
import copy
import json
import operator
from collections import defaultdict
from pathlib import Path

OPS = {">=": operator.ge, ">": operator.gt, "<=": operator.le, "<": operator.lt,
       "==": operator.eq, "!=": operator.ne}


class FactBase:
    """Ground facts extracted from one scene graph, with evidence ids."""

    def __init__(self, graph, vocab):
        etype, cattr = vocab.get("entity_type", "lesion"), vocab.get("class_attr", "class")
        self.regions = list(vocab.get("regions", {}))
        self.zones = list(vocab.get("zones", {}))
        located = {s: o for s, p, o in graph["relations"] if p == "located_in"}
        within = defaultdict(set)
        for s, p, o in graph["relations"]:
            if p == "within":
                within[s].add(o)
        self.ids = defaultdict(list)          # (class, place) -> [entity ids]; place 'all' = whole image
        self.conf = {}
        for e in graph["entities"]:
            if e["type"] != etype:
                continue
            c = str(e["attrs"][cattr]).lower()
            self.conf[e["id"]] = float(e["attrs"].get("conf", 1.0))
            self.ids[(c, "all")].append(e["id"])
            if e["id"] in located:
                self.ids[(c, located[e["id"]])].append(e["id"])
            for z in within.get(e["id"], ()):
                self.ids[(c, z)].append(e["id"])

    def count(self, cls, place="all"):
        ev = self.ids.get((cls, place), [])
        return len(ev), ev

    def n_regions(self, cls, min_count):
        hit = [r for r in self.regions if len(self.ids.get((cls, r), [])) >= min_count]
        ev = [i for r in hit for i in self.ids[(cls, r)]]
        return len(hit), ev, hit


class Engine:
    def __init__(self, rulebook: dict):
        self.rb = rulebook
        self.params = {k: v["value"] for k, v in rulebook.get("params", {}).items()}

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def with_params(self, **kw):
        """A copy of the engine with some parameters overridden (used by tuning)."""
        e = Engine(copy.deepcopy(self.rb))
        e.params.update(kw)
        return e

    # ------------------------------------------------------------ conditions
    def _resolve(self, v):
        return self.params[v[1:]] if isinstance(v, str) and v.startswith("$") else v

    def _eval(self, cond, facts, outputs):
        target = self._resolve(cond["value"])
        fn = cond["fn"]
        extra = {}
        if fn == "count":
            place = cond.get("region") or cond.get("zone") or "all"
            value, ev = facts.count(cond["class"], place)
        elif fn == "n_regions":
            mn = self._resolve(cond.get("min", 1))
            value, ev, hit = facts.n_regions(cond["class"], mn)
            extra = {"min": mn, "regions": hit}
        elif fn == "output":
            value, ev = outputs[cond["name"]]["value"], [f"output:{cond['name']}"]
        else:
            raise ValueError(f"unknown condition function {fn}")
        ok = OPS[cond["op"]](value, target)
        text = cond.get("text", "{fn} {op} {target}").format(value=value, target=target, fn=fn, op=cond["op"], **extra)
        return {"fn": fn, "args": {k: v for k, v in cond.items() if k in ("class", "region", "zone", "name", "min")},
                "op": cond["op"], "target": target, "value": value, "ok": bool(ok), "text": text,
                "evidence": ev if ok else [], **({"regions": extra["regions"]} if "regions" in extra else {})}

    # ------------------------------------------------------------ execution
    def run(self, graph):
        facts = FactBase(graph, self.rb.get("vocabulary", {}))
        outputs, trace = {}, []
        # stratified: outputs are decided in the order the rulebook lists them,
        # so a later output can depend on an earlier one (e.g. referable <- grade)
        for name, spec in self.rb["outputs"].items():
            fired = []
            for rule in [r for r in self.rb["rules"] if r["output"] == name]:
                rec = {"id": rule["id"], "name": rule["name"], "output": name, "value": rule["value"],
                       "source": rule.get("source", "")}
                if rule.get("enabled", True) is False:
                    rec.update(status="disabled", reason=rule.get("disabled_reason", ""), conditions=[])
                    trace.append(rec)
                    continue
                mode = "all" if "all" in rule else "any"
                conds = [self._eval(c, facts, outputs) for c in rule[mode]]
                ok = all(c["ok"] for c in conds) if mode == "all" else any(c["ok"] for c in conds)
                rec.update(status="fired" if ok else "failed", mode=mode, conditions=conds)
                trace.append(rec)
                if ok:
                    fired.append(rec)
            if fired:
                pick = max(fired, key=lambda r: r["value"]) if spec.get("select", "max") == "max" \
                    else min(fired, key=lambda r: r["value"])
                value, rule_id = pick["value"], pick["id"]
            else:
                value, rule_id = spec.get("default", 0), None
            outputs[name] = {"value": value, "label": spec.get("labels", {}).get(str(value), str(value)),
                             "rule": rule_id, "supporting_rules": [r["id"] for r in fired if r["value"] == value]}

        for name in outputs:
            outputs[name]["why_not_higher"] = self._why_not(name, outputs[name]["value"], trace)
        decision = {"image_id": graph.get("image_id"), "rulebook": self.rb.get("name"),
                    "rulebook_version": self.rb.get("version"), "params": dict(self.params),
                    "outputs": outputs, "trace": trace,
                    "evidence_confidence": self._evidence_conf(outputs, trace, facts)}
        decision["explanation"] = explain(decision, self.rb)
        return decision

    @staticmethod
    def _why_not(name, value, trace):
        """Failed rules that would have given a higher value, with the
        conditions that blocked them. The first entry is the counterfactual:
        the nearest higher outcome and exactly what it was missing."""
        out = []
        for r in sorted([r for r in trace if r["output"] == name and r["value"] > value], key=lambda r: r["value"]):
            if r["status"] == "disabled":
                out.append({"rule": r["id"], "value": r["value"], "blocked_by": ["rule disabled: " + r["reason"]]})
            elif r["status"] == "failed":
                failed = [c for c in r["conditions"] if not c["ok"]]
                out.append({"rule": r["id"], "value": r["value"], "mode": r["mode"],
                            "blocked_by": [c["text"] for c in failed],
                            "needs": [{"args": c["args"], "op": c["op"], "target": c["target"], "current": c["value"]}
                                      for c in failed]})
        return out

    @staticmethod
    def _evidence_conf(outputs, trace, facts):
        """Mean perception confidence of the entities that support each decision."""
        res = {}
        for name, o in outputs.items():
            ids = {i for r in trace if r["id"] in o["supporting_rules"] for c in r["conditions"]
                   for i in c["evidence"] if i in facts.conf}
            res[name] = round(sum(facts.conf[i] for i in ids) / len(ids), 4) if ids else None
        return res


# ---------------------------------------------------------------- explanation
def explain(decision, rb):
    """Template text built ONLY from the trace (no language model), so every
    sentence corresponds to a recorded rule or condition."""
    outs, trace = decision["outputs"], {r["id"]: r for r in decision["trace"]}
    lines = []
    for name, o in outs.items():
        rid = o["rule"]
        if rid is None:
            lines.append(f"{o['label']} (default: no rule fired).")
            continue
        r = trace[rid]
        held = [c["text"] for c in r["conditions"] if c["ok"]]
        joiner = " and " if r["mode"] == "all" else "; "
        lines.append(f"{o['label']} — rule {rid} ({r['name']}): " + joiner.join(held) + ".")
        wn = o["why_not_higher"]
        if wn and wn[0].get("blocked_by"):
            nxt = wn[0]
            lab = rb["outputs"][name]["labels"].get(str(nxt["value"]), nxt["value"])
            lines.append(f"   Not {lab}: " + "; ".join(nxt["blocked_by"]) + ".")
    return "\n".join(lines)
