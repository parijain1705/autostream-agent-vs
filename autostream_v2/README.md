#  AutoStream Conversational AI Agent

A LangGraph-powered agentic chatbot for AutoStream — an AI video editing SaaS.
Built for the ServiceHive / Inflx ML Intern Assignment.

---

## Features

| Feature | Details |
|---------|---------|
| Intent Detection | Classifies every message: `greeting`, `product_inquiry`, `high_intent` |
| RAG | Retrieves pricing & policies from `knowledge_base.json` |
| Lead Capture | Collects Name → Email → Platform step by step |
| Tool Execution | `mock_lead_capture()` fires only after all 3 fields collected |
| Memory | Full conversation history retained across turns via LangGraph state |

---

##  Project Structure

```
autostream_agent/
├── agent.py              ← Main agent (run this)
├── knowledge_base.json   ← Local knowledge base (RAG source)
├── requirements.txt      ← Python dependencies
├── .env                  ← added API key
└── README.md             ← This file
```

---

##  Step 1 — Get an OpenAI API Key

1. Go to **https://platform.openai.com/signup** and create a free account
2. After signing in, go to **https://platform.openai.com/api-keys**
3. Click **"Create new secret key"**
4. Give it a name (e.g. `autostream`) and click **Create**
5. **Copy the key immediately** — it starts with `sk-` and you won't see it again

> 💡 You'll need to add a small amount of credit (even $5 works) at  
> https://platform.openai.com/account/billing to use the API.  
> `gpt-4o-mini` is very cheap — a full test conversation costs less than $0.01.

or we can use gemini or claude, here i used groq as it is free of cost and gave a smoother experience 

---

##  Step 2 — Run the Project

### 1. Open a terminal in the project folder

On Windows: right-click the folder → "Open in Terminal"  
On Mac/Linux: `cd path/to/autostream_agent`

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

```bash
# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

You should see `(venv)` appear in your terminal prompt.

### 4. Install dependencies

```bash
pip install -r requirements.txt
```


Now open `.env` in any text editor (Notepad, VS Code) and replace the placeholder:

```
OPENAI_API_KEY=sk-proj-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

Save the file.

### 6. Run the agent!

```bash
python agent.py
```

---

##  Example Conversation

```
============================================================
     AutoStream AI Assistant
   Type 'exit' to quit.
============================================================

AutoStream > Hi there!  I'm Pari from AutoStream. How can I help you today?

You > Hi, what are your pricing plans?

AutoStream > AutoStream offers two plans:
  • Basic – $29/month: 10 videos/month, 720p resolution, email support
  • Pro – $79/month: Unlimited videos, 4K, AI captions, 24/7 support
Which sounds right for you?

You > The Pro plan sounds perfect for my YouTube channel, I want to sign up

AutoStream > Awesome! Let's get you signed up. Could you start with your full name?

You > John Doe

AutoStream > Thanks, John Doe! What email address should we use to reach you?

You > john@example.com

AutoStream > Almost there! Which platform do you mainly create content on?

You > YouTube

===================================================
    LEAD CAPTURED SUCCESSFULLY!
      Name     : John Doe
      Email    : john@example.com
      Platform : YouTube
===================================================

AutoStream > 🎉 You're all set, John Doe! Our team will reach out to john@example.com
shortly. Welcome to AutoStream! 
```

---

## 🧠 Architecture Explanation (~200 words)

### Why LangGraph?

LangGraph was chosen over AutoGen because it offers **explicit, inspectable state management** using a typed `State` dictionary and a directed graph of nodes. Every turn flows through defined nodes with clear conditional edges — making the control flow transparent, debuggable, and easy to extend. AutoGen's conversation loops are more opaque; LangGraph gives full control over what happens at each step.

### How State is Managed

The `State` TypedDict is the single source of truth across all turns:

- **`messages`** — the full conversation history, merged using LangGraph's built-in `add_messages` reducer. The LLM sees the last 10 messages as a sliding memory window.
- **`intent`** — the LLM-classified intent for the current turn, used to route the graph to the correct node.
- **`collecting` + `awaiting`** — track whether we're mid lead-collection and which field we're waiting for. When `collecting=True`, the graph bypasses intent detection and routes directly to `parse_field`.
- **`lead_name / lead_email / lead_platform`** — accumulate one field per turn. `mock_lead_capture()` is called only when all three are populated.
- **`lead_done`** — a guard flag that prevents the lead tool from firing more than once.

### Graph Flow

```
User message
     │
  [router]  ──── mid-collection? ──→ [parse_field] ──→ [collect] ──→ END
     │
     ├── greeting / product_inquiry ──→ [respond] ──→ END
     │
     └── high_intent ──────────────→ [collect]  ──→ END
```

---

##  WhatsApp Deployment via Webhooks

### Architecture Overview

```
WhatsApp User
     │
     ▼
Meta WhatsApp Business API
     │  Webhook POST
     ▼
FastAPI Server (your backend, public HTTPS URL)
     │
     ├── Load user session state from Redis (keyed by phone number)
     ├── Run LangGraph app.invoke(state)
     ├── Save updated state back to Redis
     └── Send reply via Meta Graph API
```

### Key Steps

1. **Create a Meta Developer App** at https://developers.facebook.com and enable WhatsApp Business API.
2. **Register a webhook URL** (your server) in the Meta dashboard. Meta sends a `GET` to verify and a `POST` for each incoming message.
3. **Persist state per user** in Redis or a database, keyed by the sender's phone number. This replaces the in-memory state used in the CLI version.
4. **Send replies** by calling `POST https://graph.facebook.com/v19.0/{phone_id}/messages` with your auth token.
5. **Deploy** the FastAPI server on any cloud platform (Railway, Render, AWS EC2) with a public HTTPS URL.

### Minimal Webhook Handler

```python
from fastapi import FastAPI, Request
import redis, json
from agent import build_graph, State
from langchain_core.messages import HumanMessage, AIMessage

app_web = FastAPI()
db = redis.Redis(decode_responses=True)
graph = build_graph()

@app_web.get("/webhook")
def verify(hub_mode, hub_verify_token, hub_challenge):
    if hub_verify_token == "MY_SECRET":
        return int(hub_challenge)

@app_web.post("/webhook")
async def receive(request: Request):
    body = await request.json()
    msg  = body["entry"][0]["changes"][0]["value"]["messages"][0]
    phone = msg["from"]
    text  = msg["text"]["body"]

    raw   = db.get(f"state:{phone}")
    state = json.loads(raw) if raw else State(
        messages=[], intent=None, lead_name=None, lead_email=None,
        lead_platform=None, lead_done=False, collecting=False, awaiting=None
    )

    state["messages"].append(HumanMessage(content=text))
    state = graph.invoke(state)
    db.set(f"state:{phone}", json.dumps(state, default=str))

    reply = next(m.content for m in reversed(state["messages"]) if isinstance(m, AIMessage))
    # send reply via requests.post to Meta Graph API
    return {"status": "ok"}
```

---

## 🛠 Troubleshooting

| Problem | Fix |
|---------|-----|
| `OPENAI_API_KEY not found` | Make sure `.env` file exists in the same folder as `agent.py` |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` with venv activated |
| `AuthenticationError` | Your API key is wrong or has no credits — check platform.openai.com |
| `RateLimitError` | Add billing credit at platform.openai.com/account/billing |
