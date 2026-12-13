# Telegram bot

With `TG_BOT_TOKEN` set (environment or the repo's `.env`), salve-server also long-polls a Telegram bot.

## Who may use it

- Only user ids in `SALVE_TG_USERS` (comma-separated, also read from `.env`) are answered; anyone else is told
  their id. Adding a person is one more id and a restart.
- Every `/start` is reported (name, @username, id) to `SALVE_TG_ADMIN` (default: the first id of `SALVE_TG_USERS`),
  in a "Users" topic of that chat. A report on someone not allowed carries ✅ Allow and ❌ Deny. Allow lets them in at
  once and keeps them in `<data>/telegram.json` across restarts. The sender is told the request went to the owner;
  a repeated `/start` is not reported again until the admin decides.
- `/users` in the admin's chat lists the users let in that way, with 🚫 Remove.
- Users let in with ✅ Allow use the bot only in their private chat and see only the projects they made there (outside
  topics they write to their own `General <id>`). Users in `SALVE_TG_USERS` see every project.

## Topics are projects

Turn on topics in @BotFather: `/mybots`, the bot, Bot Settings, Threaded Mode, Turn on.

- A topic is the chat page's project of the same name, made when missing. Its documents go into the context; its
  chats are saved under `SALVE_DATA_DIR`, survive restarts, show on the page and are searchable.
  `<data>/telegram.json` keeps which project and chat each topic is on.
- Messages outside topics (General, or a chat without Threaded Mode) go to the `general` project.
- One topic per patient or subject (e.g. "Mom - cardiology") keeps contexts apart.
- A `.md` or `.txt` file sent in a topic is added to that project's documents.
- The page's project panel links to the bot (`t.me/<bot>?start=<project>`): it posts in that project's topic, or
  opens one.

## Answers

- Answers are rich messages: Telegram renders their Markdown (headings, lists, tables). Research answers keep their
  sources in a collapsed "Sources" block.
- A question gets 👀 when it arrives and 👌 when answered; "typing…" stays on meanwhile. In a private chat the answer
  streams as a draft (`sendRichMessageDraft`), in a group by edits. While the model loads, a progress bar shows.
- Under each answer: 🇷🇺 Русский (the doctor translates it), 🔀 Other view (the same question under another stance,
  as a reply, outside the saved chat), 🗑 Remove (takes the exchange out of the chat and the context) and, on an
  answer cut at the length limit, ▶️ Continue.
- A new topic, `/start` and `/new` show the topic's stance with a button per stance. An answer under a stance ends
  with a line naming it; the stance is saved with the turn.
- The bot's answers and its replies to commands are replies to your message (still sent if you deleted it); in a
  private chat the draft becomes that reply when the answer ends.
- Reply to a message, or quote part of it, to ask about exactly that: the quoted text goes in front of the question
  (plain questions and `/consilium`; not `/research` or `/polish`).
- 👍 or 👎 on an answer is saved as its `rating` in the chat file; taking the reaction back removes it.
- A message mostly in Russian is translated first and shown in English with 📋 Copy (up to 256 characters),
  ▶️ Run (asks the doctor with it) and ✖️ Close. Previews live in memory: after a restart their buttons say they
  expired.

## Commands

| command | what |
|---|---|
| `/project NAME` | in General: open a new topic for project NAME (made if missing); in a topic: move the topic to it |
| `/project` | which project and chat this topic is on |
| `/new`, `/clear` | start a new chat in the topic's project; the old one stays saved |
| `/resume`, `/resume N` | list the project's last 10 chats; continue chat N of that list |
| `/context` | how full the model's context is (≈ tokens and %, with what that means: room left, oldest messages left out, documents in parts), then what the next question is sent with: system prompt and stance, project documents, chat history; 🔄 Refresh and 🗑 Remove |
| `/consilium QUESTION` | answer with second opinions from the panel (`SALVE_PANEL`) |
| `/research QUESTION` | an answer from the medical literature (Europe PMC, openFDA) with its sources; takes minutes, not saved in the chat |
| `/polish QUESTION`, `/po` | the doctor rewrites the question for a clearer answer; then 📋 Copy, 🔬 Research, ▶️ Ask or ✖️ Close |
| `/role`, `/role NAME` | the topic's stance (`evidence`, `practice`, `conservative`, `standard`; `practice` by default), kept per topic |
| `/help`, `/start` | the overview in the chat |

The bot sets this list as its command menu at start (`setMyCommands`, also in Russian, with `/users` in the admin's
chat).
