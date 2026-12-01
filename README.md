# Healthcare Chatbot with Symptom Analysis

AI-powered pre-assessment (triage) chatbot — term project by **Baran & Göktuğ**.

The patient describes a complaint, the bot asks follow-up questions (age, sex, duration,
severity 1-10, accompanying symptoms, chronic diseases, medication), and finally produces a
structured triage result: possible conditions (not a diagnosis), urgency level, suggested
hospital department and home-care advice. Life-threatening symptoms are detected by a
**rule-based red-flag module that is independent of the AI** and immediately show a
"Call 112" warning.

> ⚠️ **This is not a medical diagnosis tool.** It is an educational prototype.

## Features

- Chat interface in **Turkish and English** (language switch in the sidebar)
- **Clickable body map**: the start screen shows a body silhouette; clicking a region (head, chest,
  abdomen, ...) starts the interview for that region
- **Live probability panel**: during the interview the possible causes are shown with an estimated
  percentage that updates after every answer (▲ / ▼ when it changes). It is an estimate, not a diagnosis
- **History on the user's own device**: finished assessments are kept in the browser's `localStorage`
  (no server, no account, last 20). The assistant uses them as context ("last week you also mentioned a
  headache"); **My history** lists them and can delete them all
- **Reasoning-driven interview** with **Google Gemini** (`gemini-2.5-flash`, free tier): before each question
  the model writes a hidden reasoning step and a list of what is still unknown, so questions follow from the
  patient's answers instead of a fixed checklist
- **Automatic model fallback**: when the free daily quota of one model is used up (HTTP 429),
  or a model is too slow, the app switches to `gemini-flash-lite-latest`, ... (each model has its
  own free quota)
- **Optional NVIDIA backup**: if all Gemini models are out of quota and `NVIDIA_API_KEY` is set,
  the same questions and the JSON triage are answered by NVIDIA's free API (`nemotron-3-ultra`)
- **Voice chat**: one button starts a hands-free conversation. The browser's own speech recognition
  turns speech into text while the patient talks (live transcript, no waiting); a short silence sends the
  answer. If the browser cannot recognise speech, the recording is transcribed by Gemini instead. Replies
  are read with a natural neural voice (Microsoft Edge read-aloud voices via `edge-tts`: free, no key,
  about one second per reply, the same voice all session), in a shorter, more natural spoken wording;
  the browser's own voice is the fallback. Buttons mute the voice or the microphone. If transcription fails, voice chat closes
  and the chat box returns. Text mode can also read replies aloud.
- **Doctor report (PDF)**: a clinical-style summary for the doctor — patient data, chief complaint,
  history of present illness, anamnesis, positive / negative findings, assessment, plan and the full
  conversation transcript
- **Nearby healthcare map**: after the result, the nearest emergency departments, hospitals, clinics and
  pharmacies are shown on a map (hover a point for name, type and distance) with distance, phone and Google Maps directions. The location comes from the
  browser (with permission) or a typed city / district; data is from OpenStreetMap (Nominatim, with the
  Overpass API as fallback) — free, no API key. The list is ordered by urgency (emergency → ER first,
  home care → pharmacy first)
- **Structured interview and differential-style result**: supporting / contradicting findings,
  serious conditions to exclude and tests a doctor may order
- **Red-flag detection** (chest pain, shortness of breath, loss of consciousness, stroke signs,
  severe bleeding) with regular expressions — works even without an API key
- **Structured JSON triage** via Gemini's response schema:
  `EMERGENCY / DOCTOR_24H / ROUTINE / HOME_CARE`
- Rules override the AI: if a red flag was seen, urgency is always `EMERGENCY`
- Result card with **PDF and TXT download**
- "Not a medical diagnosis tool" disclaimer on every screen
- Conversation kept for the session; **New assessment** button resets it

## Project structure

```
code/
├── app.py             # Streamlit user interface
├── llm.py             # Gemini client: follow-up chat + JSON triage
├── red_flags.py       # Rule-based emergency detection (LLM-independent)
├── report_export.py   # PDF / TXT export of the result + doctor report
├── voice.py           # Browser voice-chat component (play, listen, detect silence)
├── widgets.py         # Body map + browser-history components (st.components.v2)
├── places.py          # Nearby hospitals / pharmacies (OpenStreetMap) + browser location button
├── i18n.py            # Turkish / English UI texts
├── fonts/             # DejaVu fonts (Turkish characters in PDF)
├── tests/
│   ├── test_red_flags.py   # 28 unit tests for the red-flag module
│   ├── test_places.py      # offline tests for distance, parsing and urgency ordering
│   ├── test_llm_fallback.py # offline tests for the Gemini fallback and NVIDIA backup
│   ├── test_features.py    # offline tests for the probability panel and history context
│   └── test_scenarios.py   # 6 end-to-end triage scenarios
├── screenshots/       # screenshots used in the report / slides
├── .streamlit/        # config + secrets.toml.example (for Streamlit Cloud)
├── requirements.txt
├── pytest.ini
├── .gitignore
└── .env.example
```

## Installation

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

Get a **free** Gemini API key from <https://aistudio.google.com/apikey>, then copy
`.env.example` to `.env` and paste the key:

```
GEMINI_API_KEY=your-key-here
# GEMINI_MODEL=gemini-2.5-flash   (optional)
# NVIDIA_API_KEY=nvapi-...        (optional free backup, key at build.nvidia.com)
```

## Running

```bash
streamlit run app.py
```

The app opens at <http://localhost:8501>.

## Deploying online (Streamlit Community Cloud, free)

1. Push this `code/` folder to a GitHub repository (`app.py` at the repository root).
   `.gitignore` keeps `.env` and `.streamlit/secrets.toml` out of git — never commit your key.
2. Go to <https://share.streamlit.io>, sign in with GitHub and choose **Create app**.
3. Select the repository, branch `main` and main file `app.py`.
   Under **Advanced settings** choose Python 3.12 and paste into **Secrets**:
   ```toml
   GEMINI_API_KEY = "your-key-here"
   NVIDIA_API_KEY = "optional-backup-key"
   ```
4. Press **Deploy**. The app gets a public `https://<name>.streamlit.app` address.

The key is read from the environment, `.env`, or Streamlit secrets (in that order).
Note: everyone who opens the public link uses the same free Gemini quota.

## Tests

```bash
pytest -v
```

71 tests: 28 red-flag unit tests, 21 offline tests of the model fallback and interview checks, 4 probability-panel / history tests, 6 map-helper tests, 6 offline and 6 live scenarios.
Live demo: <https://triaij.streamlit.app>

- `test_red_flags.py`, `test_llm_fallback.py` and the `test_red_flag_layer` scenarios run **offline**.
- `test_full_pipeline` calls Gemini and is **skipped automatically** if no API key is set.

| Scenario | Expected | Result |
|---|---|---|
| Crushing chest pain → left arm (EN) | Emergency | ✅ Emergency |
| Stroke signs: facial droop, slurred speech (TR) | Emergency | ✅ Emergency |
| Common cold (EN) | Home care | ✅ Home care |
| 3 days sore throat + 39 °C fever (TR) | Doctor within 24 h | ✅ Doctor within 24 h |
| Chronic low back pain, 2 months (EN) | Routine | ✅ Routine |
| Mild headache after poor sleep (TR) | Home care / Routine | ✅ Home care |

## Screenshots

| | |
|---|---|
| Home screen | ![home](screenshots/01_home.jpg) |
| Interview | ![chat](screenshots/02_chat.jpg) |
| Result card | ![result](screenshots/03_result_card.jpg) |
| Result details and downloads | ![details](screenshots/04_result_details.jpg) |
| Red-flag emergency warning | ![red flag](screenshots/05_red_flag.jpg) |

## How it works

1. Every user message is first checked by `red_flags.check()`. If a red flag is found, a red
   "Call 112" banner is shown at once and the AI is not consulted for that message.
2. Otherwise the conversation is sent to Gemini, which proposes the next question as a structured turn
   (`thought`, `facts`, `asking`, `answer`, `reply`, `done`). The code keeps the interview state and rejects
   repeated, already-answered or premature-finish proposals before anything is shown.
3. "Finish assessment" sends the whole conversation to Gemini with a JSON schema and gets
   the triage result. `red_flags.enforce()` raises urgency to `EMERGENCY` if needed.
4. The result is shown as a card and can be downloaded as PDF or TXT.

## Privacy

No data is stored on disk: the conversation lives only in the Streamlit session and is
deleted with **New assessment** or when the browser tab is closed. Messages and voice recordings are sent to
the Google Gemini API (and to NVIDIA when the backup is active); do not enter real personal identifiers.
Earlier assessments (date, complaint, urgency, department) are stored only in the user's browser
(`localStorage`); they are sent to Gemini as context only while that user is chatting, and **My history →
Delete history** removes them. In voice chat the browser's speech recognition (in Chrome, a Google service) hears the
patient, and only the assistant's own questions are sent to Microsoft's read-aloud service to be spoken. For the map only the coordinates (or the typed place name) are sent to OpenStreetMap, never the conversation.
