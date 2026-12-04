"""The ladder: structured differential -> the doctor's scoring pass -> (unsure) the separating question ->
(on request) the panel of loaded local models. Emergencies are never voted on: any member's flag leads.

Numbers are shown only when a calibration file exists (written by `eval/ddx_eval.py export-calibration`):
{"doctor": {"temperature", "thresholds": {"top", "gap", "target"}, "reliability": [{"lo", "hi", "accuracy", "n"}]},
 "members": {name: {"temperature", "weight"}}}
"""
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import httpx

from salve import ddx

log = logging.getLogger("salve")

LABEL = "agreement of the models on the text you gave, not your chance of having the disease"
DANGER = "unlikely here, serious if missed"


@dataclass
class Member:
    name: str
    url: str
    model: str | None = None
    key_file: str | None = None
    timeout: float = 60

    def client(self) -> httpx.Client:
        key = Path(self.key_file).expanduser().read_text().strip() if self.key_file else None
        return httpx.Client(timeout=self.timeout, headers={"Authorization": f"Bearer {key}"} if key else {})


def parse_members(spec: str) -> list[Member]:
    """SALVE_PANEL: a JSON list of {"name", "url", "model"?, "key_file"?}."""
    return [Member(**m) for m in json.loads(spec)] if spec.strip() else []


def is_loaded(client: httpx.Client, m: Member) -> bool:
    """True when the member answers without being woken: a router lists it as "loaded"; a plain server is healthy."""
    try:
        r = client.get(f"{m.url.rstrip('/')}/models", timeout=3)
        r.raise_for_status()
        data = r.json().get("data", [])
    except (httpx.HTTPError, ValueError):
        return False
    for d in data:
        if m.model and m.model not in [d.get("id")] + list(d.get("aliases") or []):
            continue
        status = d.get("status")
        if status is None:
            return True
        return (status.get("value") if isinstance(status, dict) else status) == "loaded"
    return False


def load_calibration(path: Path | None) -> dict | None:
    if path and path.exists():
        return json.loads(path.read_text())
    return None


def sentence(cal: dict, p: float) -> str | None:
    for b in cal.get("reliability", []):
        if b["lo"] <= p < b["hi"] or (b["hi"] >= 1.0 and p >= b["lo"]):
            right = round(10 * b["accuracy"])
            return f"on the test cases, a top answer at this level was right {right} times in 10 (n={b['n']})"
    return None


class Consilium:
    def __init__(self, client: httpx.Client, doctor_url: str, merge_url: str | None, calibration: dict | None,
                 members: list[Member], member_timeout: float = 20.0, merge_cache: Path | None = None):
        self.client = client
        self.url = doctor_url
        self.cal = calibration
        self.members = members
        self.timeout = member_timeout
        self.merger = ddx.Merger(client, merge_url or doctor_url, merge_cache)
        self.lock = threading.Lock()

    def _temp(self, name: str) -> float | None:
        if not self.cal:
            return None
        if name == "doctor":
            return self.cal.get("doctor", {}).get("temperature")
        return self.cal.get("members", {}).get(name, {}).get("temperature")

    def run(self, text: str, panel: bool = False) -> Iterator[dict]:
        """Yields {"trace": {...}} events and finally {"ddx": result or None (not a diagnostic question)}."""
        t0 = time.monotonic()
        st = ddx.structured(self.client, self.url, text, {"temperature": 0})
        cands = st["candidates"]
        yield {"trace": {"step": "sample", "model": "doctor", "top": cands[0]["name"] if cands else None,
                         "n": len(cands), "seconds": round(st["seconds"], 2)}}
        if st.get("refused") or len(cands) < 2:
            yield {"ddx": None}
            return
        names = [c["name"] for c in cands]
        why = {c["name"]: c.get("why", "") for c in cands}
        dangerous = {c["name"] for c in cands if c.get("dangerous")}
        emergency = [{"model": "doctor", "why": st.get("emergency_why", "")}] if st.get("emergency") else []
        needs = st.get("needs", "")
        votes, dropped, abstained = [], [], []

        sc = ddx.score(self.client, self.url, text, names)
        t = self._temp("doctor")
        probs = ddx.apply_temperature(sc["probs"], t) if t else sc["probs"]
        top_i = max(range(len(probs)), key=probs.__getitem__)
        yield {"trace": {"step": "score", "model": "doctor", "top": sc["options"][top_i],
                         "p": round(probs[top_i], 3), "calibrated": bool(t), "seconds": round(sc["seconds"], 2)}}
        options, combined, calibrated = sc["options"], probs, bool(t)
        votes.append({"model": "doctor", "top": sc["options"][top_i], "p": round(probs[top_i], 3)})

        if panel and self.members:
            res = self._panel(text, names, why, dangerous, emergency)
            for ev in res.pop("trace"):
                yield {"trace": ev}
            if res["options"]:
                options, combined, calibrated = res["options"], res["probs"], res["calibrated"]
                votes += res["votes"]
            dropped, abstained = res["dropped"], res["abstained"]

        order = sorted(range(len(options)), key=lambda i: -combined[i])
        shown = []
        for i in order:
            name = options[i]
            if name in (ddx.NONE_OPT, ddx.CANT_OPT):
                continue
            shown.append({"name": name, "p": round(combined[i], 3) if calibrated else None, "why": why.get(name, ""),
                          "dangerous": name in dangerous, "note": DANGER if name in dangerous and calibrated
                          and combined[i] < 0.15 else ""})
        top = shown[0]["p"] if shown and calibrated else None
        second = shown[1]["p"] if len(shown) > 1 and calibrated else 0.0
        th = (self.cal or {}).get("doctor", {}).get("thresholds", {})
        unsure = top is None or top < th.get("top", 1.1) or (top - second) < th.get("gap", 0.0)
        result = {"candidates": shown, "needs": needs, "emergency": emergency, "unsure": unsure,
                  "calibrated": calibrated, "label": LABEL, "sentence": sentence(self.cal["doctor"], top)
                  if calibrated and top is not None and self.cal.get("doctor") else None,
                  "target": th.get("target"), "votes": votes, "dropped": dropped, "abstained": abstained,
                  "panel": panel, "seconds": round(time.monotonic() - t0, 2)}
        yield {"ddx": result}

    def _panel(self, text: str, names: list[str], why: dict, dangerous: set, emergency: list) -> dict:
        """Loaded members give differentials, the pooled names are merged once, every voter scores them."""
        trace, dropped, abstained = [], [], []
        live = [m for m in self.members if is_loaded(self.client, m)]
        dropped += [{"model": m.name, "why": "not loaded"} for m in self.members if m not in live]
        deadline = time.monotonic() + self.timeout
        ex = ThreadPoolExecutor(max(1, len(live)))

        def differential(m: Member) -> dict:
            return ddx.structured(m.client(), m.url, text, {"temperature": 0}, model=m.model)
        futs = {ex.submit(differential, m): m for m in live}
        wait(futs, timeout=max(0.0, deadline - time.monotonic()))
        voters, pooled = [], list(names)
        for f, m in futs.items():
            if not f.done() or f.exception():
                dropped.append({"model": m.name, "why": "late" if not f.done() else type(f.exception()).__name__})
                continue
            st = f.result()
            trace.append({"step": "sample", "model": m.name, "top": st["candidates"][0]["name"] if st["candidates"]
                          else None, "n": len(st["candidates"]), "seconds": round(st["seconds"], 2)})
            if st.get("emergency"):
                emergency.append({"model": m.name, "why": st.get("emergency_why", "")})
            if st.get("refused") or not st["candidates"]:
                abstained.append(m.name)
                continue
            voters.append(m)
            for c in st["candidates"]:
                pooled.append(c["name"])
                why.setdefault(c["name"], c.get("why", ""))
                if c.get("dangerous"):
                    dangerous.add(c["name"])
        t_merge = time.monotonic()
        clusters = self.merger.cluster(list(dict.fromkeys(pooled)))
        reps = [c[0] for c in clusters]
        for c in clusters:  # a cluster is dangerous if any of its names was flagged
            if any(n in dangerous for n in c):
                dangerous.add(c[0])
        trace.append({"step": "merge", "names": len(set(pooled)), "clusters": len(clusters),
                      "seconds": round(time.monotonic() - t_merge, 2)})

        def scoring(m: Member | None) -> dict:
            if m is None:
                return ddx.score(self.client, self.url, text, reps)
            return ddx.score(m.client(), m.url, text, reps, model=m.model)
        sfuts = {ex.submit(scoring, m): m for m in [None] + voters}
        wait(sfuts, timeout=max(5.0, deadline + self.timeout - time.monotonic()))
        ex.shutdown(wait=False, cancel_futures=True)
        dists, votes, calibrated = [], [], True
        for f, m in sfuts.items():
            name = m.name if m else "doctor"
            if not f.done() or f.exception():
                dropped.append({"model": name, "why": "late" if not f.done() else type(f.exception()).__name__})
                continue
            sc = f.result()
            t = self._temp(name)
            calibrated &= t is not None
            probs = ddx.apply_temperature(sc["probs"], t) if t else sc["probs"]
            w = (self.cal or {}).get("members", {}).get(name, {}).get("weight", 1.0) if m else \
                (self.cal or {}).get("doctor", {}).get("weight", 1.0)
            dists.append((w, probs))
            i = max(range(len(probs)), key=probs.__getitem__)
            votes.append({"model": name, "top": sc["options"][i], "p": round(probs[i], 3)})
            trace.append({"step": "vote", "model": name, "top": sc["options"][i], "p": round(probs[i], 3),
                          "seconds": round(sc["seconds"], 2)})
        if not dists:
            return {"options": [], "probs": [], "calibrated": False, "votes": [], "dropped": dropped,
                    "abstained": abstained, "trace": trace}
        k = len(ddx.options_for(reps))
        wsum = sum(w for w, _ in dists) or 1.0
        combined = [sum(w * p[i] for w, p in dists) / wsum for i in range(k)]
        return {"options": ddx.options_for(reps), "probs": combined, "calibrated": calibrated,
                "votes": [v for v in votes if v["model"] != "doctor"], "dropped": dropped,
                "abstained": abstained, "trace": trace}


def brief(result: dict) -> str:
    """The differential as a note for the prose answer, which is written once, from it."""
    lines = ["Differential from the structured pass (" + LABEL + "):"]
    for c in result["candidates"]:
        p = f" {round(100 * c['p'])}%" if c["p"] is not None else ""
        lines.append(f"- {c['name']}{p}" + (f" ({DANGER})" if c["note"] else "") + (f": {c['why']}" if c["why"] else ""))
    if result["emergency"]:
        lines.append("EMERGENCY raised by " + ", ".join(e["model"] for e in result["emergency"]) + ": "
                     + "; ".join(e["why"] for e in result["emergency"] if e["why"]) + ". Lead with it.")
    if result["unsure"] and result["needs"]:
        lines.append(f"The top candidates are close: ask the user this before concluding: {result['needs']}")
    lines.append("Write your answer from this differential. Do not print percentages; the user sees them separately.")
    return "\n".join(lines)
