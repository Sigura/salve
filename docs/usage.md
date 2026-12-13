# Usage examples

The same examples are on the chat page's start screen (a click puts one in the box) and in the bot's `/start`,
`/help` and `/clear` replies (`src/salve/examples.py`). Each states age, the problem, since when and what the
person takes, as the doctor asks; follow-ups stay in the same chat.

1. **A case, then follow-ups in the same chat.** Ask:
   > 58-year-old man, type 2 diabetes on metformin 1 g twice daily and lisinopril 20 mg. eGFR fell from 62 to 41 over a year, HbA1c 7.4%. Should anything change?

   then, when a result comes in:
   > Potassium came back 5.6 mmol/L. What now, and when to recheck?

   The second answer keeps the first in view (the metformin dose for that eGFR, the ACE inhibitor and the potassium).
2. **A work-up: differential and the test that separates it.**
   > 34-year-old woman: 3 weeks of palpitations, fine tremor, 4 kg weight loss and a tender neck after a cold. TSH < 0.01, free T4 high. Likely causes, and which test tells them apart?

   On the page, "Differential" above the answer shows the candidates, their scores and the separating question.
3. **Second opinions from the panel (consilium).** Turn on ⚖ Consilium on the page, or in Telegram:
   > /consilium 72-year-old with atrial fibrillation, not anticoagulated: sudden painless loss of vision in the right eye 2 hours ago. What is it and what should happen now?

   Every loaded panel model gives its differential; the answer says who voted, and an emergency raised by any model
   leads it.
4. **A patient's own project with their documents.** In Telegram, `/project Mom - cardiology` in General opens a
   topic for it; on the page, pick or make the project and add her discharge letter with 📎. Then, in that topic or
   project:
   > Going by her discharge letter, which of her drugs interact with clarithromycin, and what could be used instead?

   Her documents go into every chat of the project; `/resume` lists its earlier chats and `/resume N` continues one.
5. **The same facts under another stance.** In Telegram, `/role evidence` (or pick it on the stance buttons), then:
   > 46-year-old woman, healthy, non-smoker: LDL 3.1 mmol/L, triglycerides 1.4 mmol/L, blood pressure 122/78. Should I take omega-3 fish oil to protect my heart?

   Then 🔀 Other view → practice under the answer: the same question answered under that stance, as a reply, without
   changing the topic's stance or the saved chat. Each answer ends with the stance it used and says when its
   recommendation follows from the stance rather than from the facts. Over HTTP it is `"role": "evidence"`.

Over HTTP, the first example with its follow-up:

```bash
curl -s localhost:8766/consult -H 'Content-Type: application/json' \
  -d '{"conversation": "dad", "text": "58-year-old man, type 2 diabetes on metformin 1 g twice daily and lisinopril 20 mg. eGFR fell from 62 to 41 over a year, HbA1c 7.4%. Should anything change?"}'
curl -s localhost:8766/consult -H 'Content-Type: application/json' \
  -d '{"conversation": "dad", "text": "Potassium came back 5.6 mmol/L. What now, and when to recheck?"}'
curl -s localhost:8766/forget -H 'Content-Type: application/json' -d '{"conversation": "dad"}'
curl -s localhost:8766/consult -H 'Content-Type: application/json' \
  -d '{"conversation": "fish", "role": "evidence", "text": "46-year-old woman, healthy, non-smoker: LDL 3.1 mmol/L, triglycerides 1.4 mmol/L, blood pressure 122/78. Should I take omega-3 fish oil to protect my heart?"}'
```
