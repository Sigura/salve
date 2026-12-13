"""Usage examples shown on the chat page's start screen, in the bot's /start, /help and /clear replies, and in the
README (a test keeps the README in step)."""

EXAMPLES = [
    {"title": "A case, then follow-ups in the same chat",
     "text": "58-year-old man, type 2 diabetes on metformin 1 g twice daily and lisinopril 20 mg. eGFR fell from 62 to 41 "
             "over a year, HbA1c 7.4%. Should anything change?",
     "then": "Potassium came back 5.6 mmol/L. What now, and when to recheck?"},
    {"title": "A work-up: differential and the test that separates it",
     "text": "34-year-old woman: 3 weeks of palpitations, fine tremor, 4 kg weight loss and a tender neck after a cold. "
             "TSH < 0.01, free T4 high. Likely causes, and which test tells them apart?"},
    {"title": "Second opinions from the panel (consilium)", "panel": True,
     "text": "72-year-old with atrial fibrillation, not anticoagulated: sudden painless loss of vision in the right eye "
             "2 hours ago. What is it and what should happen now?"},
    {"title": "A patient's own project with their documents", "project": "Mom - cardiology",
     "text": "Going by her discharge letter, which of her drugs interact with clarithromycin, and what could be used "
             "instead?"},
    {"title": "The same facts under another stance", "role": "evidence", "other": "practice",
     "text": "46-year-old woman, healthy, non-smoker: LDL 3.1 mmol/L, triglycerides 1.4 mmol/L, blood pressure 122/78. "
             "Should I take omega-3 fish oil to protect my heart?"},
]


def telegram_text() -> str:
    lines = ["Examples:"]
    for i, e in enumerate(EXAMPLES, 1):
        how = []
        if e.get("project"):
            how.append(f"/project {e['project']} (add the documents on the chat page), then in that topic:")
        if e.get("role"):
            how.append(f"/role {e['role']}, then:")
        how.append(("/consilium " if e.get("panel") else "") + e["text"])
        if e.get("then"):
            how.append(f"then: {e['then']}")
        if e.get("other"):
            how.append(f"then 🔀 Other view → {e['other']}: the same question under that stance, as a reply")
        lines.append(f"{i}. {e['title']}\n" + "\n".join(how))
    return "\n\n".join(lines)
