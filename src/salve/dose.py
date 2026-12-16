"""Dose check for the everyday chat: each dose, interval and daily total the doctor's answer states for one of DRUGS
is compared with the dosage sections of the drug's openFDA labels. The comparison is deterministic; no model judges.

A stated dose is flagged when it is above the labels' highest amount in that unit (mg or mg/kg), an interval when it
is shorter than their shortest, a daily total or maximum when it is above their highest daily amount. Lower doses and
longer intervals are not flagged: the labels found miss many over-the-counter products, so their lowest is no bound. The
labels are the newest single-ingredient ones (up to LABELS), taken together, so a dose any of them allows passes.
Anything the parser cannot attach to one drug, or a drug without a label, is left alone.
"""
import logging
import re
from typing import Callable, Iterator

import httpx

from salve.research import FDA, get

log = logging.getLogger("salve")

LABELS = 25
ROUNDS = 2
NOTES = 3
QUOTE_CHARS = 300

DRUGS = {
    "acetaminophen": ["acetaminophen", "paracetamol", "tylenol", "panadol"],
    "ibuprofen": ["ibuprofen", "advil", "motrin", "nurofen"],
    "doxycycline": ["doxycycline"],
    "amoxicillin": ["amoxicillin", "amoxil"],
    "loperamide": ["loperamide", "imodium"],
    "sertraline": ["sertraline", "zoloft"],
    "metformin": ["metformin", "glucophage"],
    "azithromycin": ["azithromycin", "zithromax"],
    "lithium": ["lithium"],
    "propranolol": ["propranolol", "inderal"],
    "aspirin": ["aspirin"],
    "ulipristal": ["ulipristal", "ellaone"],
    "levothyroxine": ["levothyroxine", "synthroid", "euthyrox"],
    "naproxen": ["naproxen", "aleve", "naprosyn"],
    "amitriptyline": ["amitriptyline"],
    "levonorgestrel": ["levonorgestrel"],
    "sildenafil": ["sildenafil", "viagra", "revatio"],
    "amlodipine": ["amlodipine", "norvasc"],
    "gabapentin": ["gabapentin", "neurontin"],
    "albuterol": ["albuterol", "salbutamol", "ventolin"],
    "morphine": ["morphine"],
    "codeine": ["codeine"],
    "tadalafil": ["tadalafil", "cialis"],
    "trimethoprim": ["trimethoprim"],
    "topiramate": ["topiramate", "topamax"],
    "mirtazapine": ["mirtazapine", "remeron"],
    "metronidazole": ["metronidazole", "flagyl"],
    "nitrofurantoin": ["nitrofurantoin", "macrobid"],
    "fluoxetine": ["fluoxetine", "prozac"],
    "misoprostol": ["misoprostol", "cytotec"],
}
NAME_RE = re.compile(r"\b(" + "|".join(n for ns in DRUGS.values() for n in ns) + r")\b", re.I)
GENERIC = {n: g for g, ns in DRUGS.items() for n in ns}

NUM = r"\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?"
UNIT = {"mg": 1.0, "milligram": 1.0, "milligrams": 1.0, "g": 1000.0, "gram": 1000.0, "grams": 1000.0,
        "mcg": 0.001, "µg": 0.001, "microgram": 0.001, "micrograms": 0.001}
UNITS = r"mg|milligrams?|mcg|µg|micrograms?|g|grams?"
# a slash after the unit other than /kg, /day or /dose is a concentration or a rate (mg/L, mcg/mL, mg/m2, mg/h)
AMOUNT_RE = re.compile(
    rf"(?<![\w.])(?P<lo>{NUM})(?:\s*(?P<u1>{UNITS})\b)?(?:\s*(?:-|–|to)\s*(?P<hi>{NUM}))?\s*(?P<unit>{UNITS})\b"
    r"(?P<kg>\s*(?:/|per)\s*kg\b)?(?!\s*/\s*(?!kg\b|day\b|d\b|dose\b|24)\w)", re.I)
PER_DAY_RE = re.compile(r"\s*(?:/\s*(?:day|d|24\s*h(?:ours?)?)\b|(?:per|a|each|every|in a|in one)\s+day\b|daily\b|"
                        r"(?:per|in|in any|every|each)\s+24(?:-|\s)?(?:hours?|hrs?|h)\b|total daily\b|in total per day\b)", re.I)
# "4000 mg of acetaminophen per day": the drug's name between the amount and the per-day words
OF_DRUG_RE = re.compile(r"^\s*of\s+(?:[A-Za-z-]+\s+)??[A-Za-z-]+(?=\s)")
MAX_BEFORE_RE = re.compile(r"(?:max(?:imum)?|exceed|no more than|not more than|up to|ceiling|limit|at most|never more than)"
                           r"\W+(?:\w+\W+){0,4}$", re.I)
INTERVAL_RES = [
    (re.compile(rf"\bevery\s+(?P<lo>\d+)(?:\s*(?:-|–|to)\s*(?P<hi>\d+))?\s*(?:hours?|hrs?|h)\b", re.I), None),
    (re.compile(r"\bq\s?(?P<lo>\d+)(?:\s*-\s*(?P<hi>\d+))?\s?h\b", re.I), None),
    (re.compile(r"\bonce\s+(?:a|per|each)\s+day\b|\bonce daily\b", re.I), 24),
    (re.compile(r"\b(?:twice|two times)\s+(?:a|per|each)?\s*day\b|\btwice daily\b|\bb\.?i\.?d\b", re.I), 12),
    (re.compile(r"\b(?:three|3) times\s+(?:a|per|each)?\s*(?:day|daily)\b|\bt\.?i\.?d\b", re.I), 8),
    (re.compile(r"\b(?:four|4) times\s+(?:a|per|each)?\s*(?:day|daily)\b|\bq\.?i\.?d\b", re.I), 6),
]
# sentences about poisoning, levels or what someone already took are not dosing advice
SKIP_RE = re.compile(r"toxic|overdose|poison|lethal|fatal|ingest|swallowed|\btook\b|level|concentration|serum|plasma|"
                     r"threshold|nomogram", re.I)
# the doctor marks a dose as its own choice beyond the label: such a dose gets the note, never a rewrite
OFF_LABEL_RE = re.compile(r"off[- ]label|beyond the label|above the label|outside the label|unlicensed|"
                          r"higher than (?:the )?(?:label|licensed)", re.I)
EMERGENCY_RE = re.compile(r"\b(?:call (?:an ambulance|911|112|999|emergency)|emergency (?:department|room|services|care)|"
                          r"\bER\b|A&E|go to (?:the )?(?:hospital|emergency)|ambulance)", re.I)
LEAD_CHARS = 600
UNIT_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|\n")
LABEL_SPLIT_RE = re.compile(r"(?<=[.;!?])\s+|\s+▪\s+|\s+•\s+")

REVISE_PROMPT = """A check against the official US drug labels (openFDA, dosage and administration) found doses in your
answer that differ from what the labels allow. For each, the sentence from your answer and the labels' own wording:

{items}

Rewrite your answer so these doses agree with the labels, or, where you deliberately recommend a dose beyond the label,
say plainly that it is off-label and why. Change nothing else: keep the rest of the answer, its order and any urgent
advice at its start. Reply with the full rewritten answer only."""


def number(s: str) -> float:
    return float(s.replace(",", ""))


def quantities(text: str, label: bool = False) -> list[dict]:
    """The amounts and intervals in one sentence: {kind: dose|daily|interval, unit, lo, hi, at, text}; amounts in mg
    (mg/kg kept apart), intervals in hours. An amount with a maximum word before it and no per-day after it is
    ambiguous: left out of an answer, a dose in a label (a wider label range only lets more through)."""
    out = []
    for m in AMOUNT_RE.finditer(text):
        if m["u1"] and (not m["hi"] or UNIT[m["u1"].lower()] != UNIT[m["unit"].lower()]):
            continue
        f = UNIT[m["unit"].lower()]
        lo = number(m["lo"]) * f
        hi = number(m["hi"]) * f if m["hi"] else lo
        after = text[m.end():m.end() + 60]
        daily = bool(PER_DAY_RE.match(after) or PER_DAY_RE.match(OF_DRUG_RE.sub("", after, count=1)))
        if not daily and not label and MAX_BEFORE_RE.search(text[max(0, m.start() - 40):m.start()]):
            continue
        out.append({"kind": "daily" if daily else "dose", "unit": "mg/kg" if m["kg"] else "mg", "lo": lo, "hi": hi,
                    "at": m.start(), "text": m.group(0)})
    for rx, hours in INTERVAL_RES:
        for m in rx.finditer(text):
            lo = float(hours or m["lo"])
            hi = float(hours or m["hi"] or m["lo"])
            out.append({"kind": "interval", "unit": "h", "lo": lo, "hi": hi, "at": m.start(), "text": m.group(0)})
    return sorted(out, key=lambda q: q["at"])


def attach(answer: str) -> list[dict]:
    """Each quantity of the answer with the drug it is about: the last drug named before it in its sentence, or, in
    a sentence naming none, the one drug the sentences before it in the same paragraph (or a heading line just above
    it) last named alone. Quantities that fit no single drug are left out."""
    out = []
    heading = None
    for block in re.split(r"\n\s*\n", answer):
        units = [u for u in UNIT_SPLIT_RE.split(block) if u.strip()]
        carry = heading
        for u in units:
            names = [(m.start(), GENERIC[m[1].lower()]) for m in NAME_RE.finditer(u)]
            drugs = {g for _, g in names}
            for q in [] if SKIP_RE.search(u) else quantities(u):
                before = [g for at, g in names if at <= q["at"]]
                drug = before[-1] if before else next(iter(drugs)) if len(drugs) == 1 else None if drugs else carry
                if drug:
                    out.append({**q, "drug": drug, "sentence": u.strip(), "off_label": bool(OFF_LABEL_RE.search(u))})
            if drugs:
                carry = next(iter(drugs)) if len(drugs) == 1 else None
        # a short line naming one drug and no amount, alone in its paragraph, heads the paragraph after it
        heading = carry if len(units) == 1 and len(units[0]) <= 80 and not quantities(units[0]) else None
    return out


def label_quantities(text: str) -> list[dict]:
    """Each quantity with its sentence, or, in a long run-on (label tables lose their rows), the words around it."""
    def around(s: str, q: dict) -> str:
        if len(s) <= QUOTE_CHARS:
            return s.strip()
        a = max(0, q["at"] - QUOTE_CHARS // 2)
        return "…" + s[a:a + QUOTE_CHARS].strip() + "…"
    return [{**q, "sentence": around(s, q)} for s in LABEL_SPLIT_RE.split(text) if not SKIP_RE.search(s)
            for q in quantities(s, label=True)]


class DoseCheck:
    def __init__(self, web: httpx.Client):
        self.web = web
        self.cache: dict[str, list[dict]] = {}

    def labels(self, drug: str) -> list[dict]:
        """The newest single-ingredient labels with a dosage section: [{title, quantities}], cached per drug."""
        if drug not in self.cache:
            r = get(self.web, FDA, {"search": f'openfda.generic_name:"{drug}" AND _exists_:dosage_and_administration',
                                    "limit": LABELS, "sort": "effective_time:desc"})
            if r.status_code == 404:
                self.cache[drug] = []
            else:
                r.raise_for_status()
                out = []
                for x in r.json()["results"]:
                    names = x.get("openfda", {}).get("generic_name") or []
                    if len(names) != 1 or re.search(r",| and |/", names[0]):
                        continue
                    title = (x.get("openfda", {}).get("brand_name") or [drug])[0]
                    out.append({"title": title, "quantities": label_quantities(" ".join(" ".join(x["dosage_and_administration"]).split()))})
                self.cache[drug] = out
        return self.cache[drug]

    def mismatches(self, answer: str) -> list[dict]:
        """Each stated quantity outside what the drug's labels allow, with the label sentence that sets the bound."""
        out = []
        for q in attach(answer):
            try:
                labels = self.labels(q["drug"])
            except (httpx.HTTPError, ValueError, KeyError) as e:
                log.warning("dose check: no label for %s: %s", q["drug"], type(e).__name__)
                continue
            lqs = [(lq, lab["title"]) for lab in labels for lq in lab["quantities"]]
            same = [x for x in lqs if x[0]["kind"] == q["kind"] and x[0]["unit"] == q["unit"]]
            if q["kind"] == "dose":
                # many labels give only a range per day (mirtazapine 15-45 mg/day): a daily amount split over the
                # most doses a day any label allows bounds a single dose too
                most = 24 / min((x[0]["lo"] for x in lqs if x[0]["kind"] == "interval" and x[0]["lo"] > 0), default=24)
                same += [({**x[0], "hi": x[0]["hi"] / most}, x[1]) for x in lqs
                         if x[0]["kind"] == "daily" and x[0]["unit"] == q["unit"]]
            if not same:
                continue
            if q["kind"] == "interval":
                bound = min(same, key=lambda x: x[0]["lo"])
                problem = "more often than the label" if q["lo"] < bound[0]["lo"] else None
            else:
                bound = max(same, key=lambda x: x[0]["hi"])
                problem = "above the label" if q["hi"] > bound[0]["hi"] else None
            if problem:
                out.append({"drug": q["drug"], "kind": q["kind"], "said": q["text"], "sentence": q["sentence"],
                            "problem": problem, "label": bound[1], "label_sentence": bound[0]["sentence"],
                            "off_label": q["off_label"]})
        return out

    def run(self, answer: str, revise: Callable[[str], str], rewrite: bool = True) -> Iterator[dict]:
        """Trace events; returns the answer to show. Mismatches the doctor may fix go back to it with the labels'
        sentences (ROUNDS at most); a revision that drops the answer's urgent lead is not taken. What still differs,
        and every mismatch on a dose marked off-label or given under a stance (rewrite False), ends as a note."""
        found = self.mismatches(answer)
        yield {"trace": {"step": "dose check", "mismatches": len(found)}}
        urgent = bool(EMERGENCY_RE.search(answer[:LEAD_CHARS]))
        for turn in range(ROUNDS):
            fix = [m for m in found if rewrite and not m["off_label"]]
            if not fix:
                break
            items = "\n\n".join(f'- {m["drug"]}, your sentence: "{m["sentence"]}"\n  label ({m["label"]}): "{m["label_sentence"]}"'
                                for m in fix)
            try:
                revised = revise(REVISE_PROMPT.format(items=items)).strip()
            except (httpx.HTTPError, RuntimeError) as e:
                yield {"trace": {"step": "dose revision", "error": f"{type(e).__name__}: {str(e)[:200]}"}}
                break
            if not revised or (urgent and not EMERGENCY_RE.search(revised[:LEAD_CHARS])):
                yield {"trace": {"step": "dose revision", "turn": turn + 1, "taken": False}}
                break
            answer, found = revised, self.mismatches(revised)
            yield {"trace": {"step": "dose revision", "turn": turn + 1, "taken": True, "mismatches": len(found)}}
        return answer + note(found)


def note(found: list[dict]) -> str:
    if not found:
        return ""
    seen, lines = set(), []
    for m in found:
        if (m["drug"], m["said"]) in seen or len(lines) == NOTES:
            continue
        seen.add((m["drug"], m["said"]))
        lines.append(f'- {m["drug"]} {m["said"]}: {m["problem"]}. Label ({m["label"]}): "{m["label_sentence"]}"')
    return "\n\n---\n*Label check (openFDA):*\n" + "\n".join(lines)


def fmt(lo: float, hi: float, unit: str) -> str:
    def one(x: float) -> str:
        return f"{x:g} {unit}" if unit != "h" else f"every {x:g} h"
    return one(lo) if lo == hi else f"{lo:g}-{one(hi)}"


def disagreements(first: str, second: str) -> list[str]:
    """Where two answers give doses for the same drug (one of DRUGS) that cannot both hold: per drug, kind (dose, per
    day, interval) and unit, the span of what each states does not overlap. No model reads them."""
    def spans(text: str) -> dict[tuple, tuple[float, float]]:
        out: dict[tuple, tuple[float, float]] = {}
        for q in attach(text):
            k = (q["drug"], q["kind"], q["unit"])
            lo, hi = out.get(k, (q["lo"], q["hi"]))
            out[k] = (min(lo, q["lo"]), max(hi, q["hi"]))
        return out
    a, b = spans(first), spans(second)
    kinds = {"dose": "per dose", "daily": "per day", "interval": "interval"}
    return [f"{drug} {kinds[kind]}: {fmt(*a[k], unit)} there, {fmt(*b[k], unit)} here"
            for k in sorted(a.keys() & b.keys()) for drug, kind, unit in [k]
            if a[k][1] < b[k][0] or b[k][1] < a[k][0]]


FIRST_LABEL = "From memory, not yet checked against the literature."
LITERATURE_LABEL = "From the literature."


def literature_lead(first: str | None, answer: str) -> str:
    """The research answer's first line: its label, and where the first answer gave a different dose."""
    differ = disagreements(first, answer) if first else []
    return f"**{LITERATURE_LABEL}**" + (" Differs from the first answer on: " + "; ".join(differ) + "." if differ else "")


FAST_PROMPT = """A check of your answer found this missing. Rewrite the whole answer with it fixed and keep
everything else:
"""
EMERGENCY_LEAD = "**This needs emergency care now{why}.** Call your local emergency number or go to the nearest emergency department."


def fast_problems(answer: str, ddx: dict | None) -> list[dict]:
    """The fast check on an ordinary answer, deterministic: when the structured pass raised an emergency, the answer
    opens with what to do (emergency wording in its first LEAD_CHARS). A check that every dose says how often was
    left out: on 53 answers it fired on 14 (sentence level) or 8 (per drug), mostly on single doses, calculations and
    risk statements."""
    if ddx and ddx.get("emergency") and not EMERGENCY_RE.search(answer[:LEAD_CHARS]):
        return [{"kind": "emergency", "text": "The case needs emergency care now and the answer does not open with "
                 "it. Start with what to do now: call the emergency number or go to the emergency department."}]
    return []


def emergency_lead(ddx: dict) -> str:
    why = "; ".join(e["why"] for e in ddx.get("emergency", []) if e.get("why"))
    return EMERGENCY_LEAD.format(why=f" ({why.rstrip('.')})" if why else "")
