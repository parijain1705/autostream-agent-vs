"""
AutoStream Conversational AI Agent
===================================
LangGraph-powered agent with:
  - Intent detection (greeting / product_inquiry / high_intent)
  - RAG from local knowledge_base.json
  - Step-by-step lead capture (name → email → platform)
  - mock_lead_capture() tool fires only after all 3 fields are collected
"""

import json
import os
import re
from typing import TypedDict, Optional, Annotated
from dotenv import load_dotenv

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

# Load .env file automatically
load_dotenv()

# ─────────────────────────────────────────────────────────
# KNOWLEDGE BASE  (RAG)
# ─────────────────────────────────────────────────────────

KB_PATH = os.path.join(os.path.dirname(__file__), "knowledge_base.json")

with open(KB_PATH, "r") as _f:
    KB = json.load(_f)


def retrieve(query: str) -> str:
    """Keyword-based retrieval from the local knowledge base."""
    q = query.lower()
    chunks = []

    if any(w in q for w in ["price", "pricing", "plan", "cost", "basic", "pro",
                              "how much", "subscription", "pay", "month", "package"]):
        b, p = KB["plans"]["basic"], KB["plans"]["pro"]
        chunks.append(
            "PRICING:\n"
            f"  Basic Plan  – {b['price']}: {', '.join(b['features'])}\n"
            f"  Pro Plan    – {p['price']}: {', '.join(p['features'])}"
        )

    if any(w in q for w in ["refund", "cancel", "money back", "return", "policy"]):
        chunks.append(f"REFUND POLICY: {KB['policies']['refund']}")

    if any(w in q for w in ["support", "help", "24/7", "contact", "customer service"]):
        chunks.append(f"SUPPORT POLICY: {KB['policies']['support']}")

    if any(w in q for w in ["trial", "free", "try"]):
        chunks.append(f"FREE TRIAL: {KB['policies']['trial']}")

    if any(w in q for w in ["autostream", "what is", "about", "video", "editing", "feature", "tool"]):
        chunks.append(f"ABOUT AUTOSTREAM: {KB['company']['description']}")

    if not chunks:
        chunks.append(
            f"ABOUT: {KB['company']['description']}\n"
            f"Plans: Basic ({KB['plans']['basic']['price']}) | "
            f"Pro ({KB['plans']['pro']['price']})"
        )

    return "\n\n".join(chunks)


# ─────────────────────────────────────────────────────────
# MOCK LEAD CAPTURE TOOL
# ─────────────────────────────────────────────────────────

def mock_lead_capture(name: str, email: str, platform: str) -> None:
    print("\n" + "=" * 55)
    print("    LEAD CAPTURED SUCCESSFULLY!")
    print(f"      Name     : {name}")
    print(f"      Email    : {email}")
    print(f"      Platform : {platform}")
    print("=" * 55 + "\n")

    # Save to leads.json
    leads_path = os.path.join(os.path.dirname(__file__), "leads.json")

    # Load existing leads if file exists
    if os.path.exists(leads_path):
        with open(leads_path, "r") as f:
            leads = json.load(f)
    else:
        leads = []

    # Append new lead with timestamp
    from datetime import datetime
    leads.append({
        "name": name,
        "email": email,
        "platform": platform,
        "captured_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })

    # Save back to file
    with open(leads_path, "w") as f:
        json.dump(leads, f, indent=2)

    print(f" Lead saved to leads.json\n")


# ─────────────────────────────────────────────────────────
# STATE
# ─────────────────────────────────────────────────────────

class State(TypedDict):
    # Annotated with add_messages so LangGraph merges lists correctly
    messages: Annotated[list, add_messages]
    intent: Optional[str]
    lead_name: Optional[str]
    lead_email: Optional[str]
    lead_platform: Optional[str]
    lead_done: bool
    collecting: bool
    awaiting: Optional[str]   # "name" | "email" | "platform" | None


# ─────────────────────────────────────────────────────────
# LLM
# ─────────────────────────────────────────────────────────

#def llm():
#    api_key = os.getenv("OPENAI_API_KEY")
#    if not api_key:
#        raise EnvironmentError(
#            "\n\n❌  OPENAI_API_KEY not found!\n"
#            "    Create a .env file in this folder with:\n"
#            "    OPENAI_API_KEY=sk-...\n"
#        )
#    return ChatOpenAI(model="gpt-4o-mini", temperature=0.3, api_key=api_key)



#def llm():
#    api_key = os.getenv("GOOGLE_API_KEY")
#    if not api_key:
#        raise EnvironmentError("\n\n❌ GOOGLE_API_KEY not found!\nAdd it to your .env file.\n")
#    return ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.3, google_api_key=api_key)


def llm():
    return ChatGroq(model="llama-3.1-8b-instant", temperature=0.3,
                    api_key=os.getenv("GROQ_API_KEY"))

# ─────────────────────────────────────────────────────────
# NODE 1 – ROUTER  (decides what to do this turn)
# ─────────────────────────────────────────────────────────

def router_node(state: State) -> State:
    """
    Determines the flow for this turn.
    Sets state["intent"] based on whether we're collecting or need LLM classification.
    """
    # If we're mid lead-collection, skip intent detection
    if state.get("collecting") and state.get("awaiting"):
        state["intent"] = "_collecting"
        return state

    # Otherwise classify the latest user message
    last_msg = _last_human(state)
    result = llm().invoke([
        SystemMessage(content=(
            "Classify the user message into EXACTLY one label:\n"
            "  greeting        – hi, hello, hey, how are you\n"
            "  product_inquiry – questions about features, price, plans, refunds, support\n"
            "  high_intent     – wants to sign up, buy, try, subscribe, get started\n\n"
            "Reply with ONLY the label, nothing else."
        )),
        HumanMessage(content=last_msg)
    ])
    intent = result.content.strip().lower()
    if intent not in {"greeting", "product_inquiry", "high_intent"}:
        intent = "product_inquiry"
    state["intent"] = intent
    return state


def _last_human(state: State) -> str:
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            return m.content
    return ""


# ─────────────────────────────────────────────────────────
# NODE 2 – GENERATE RESPONSE  (greeting / product_inquiry)
# ─────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are Alex, a friendly sales assistant for AutoStream – an AI video editing SaaS.
Be warm, helpful, and concise (max 4 sentences unless explaining pricing).
Use ONLY the knowledge base context below for facts. Never invent prices or features."""


def respond_node(state: State) -> State:
    last = _last_human(state)
    context = retrieve(last)
    history = state["messages"][-10:]

    reply = llm().invoke(
        [SystemMessage(content=f"{SYSTEM_PROMPT}\n\nKNOWLEDGE BASE:\n{context}")]
        + history
    )
    return {"messages": [AIMessage(content=reply.content.strip())]}


# ─────────────────────────────────────────────────────────
# NODE 3 – PARSE FIELD  (store user's answer to a lead question)
# ─────────────────────────────────────────────────────────

def parse_field_node(state: State) -> State:
    value = _last_human(state).strip()
    field = state.get("awaiting")

    if field == "name":
        return {"lead_name": value, "awaiting": None}

    elif field == "email":
        if re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", value):
            return {"lead_email": value, "awaiting": None}
        else:
            return {
                "messages": [AIMessage(
                    content="That doesn't look like a valid email address. "
                            "Could you re-enter it? (e.g. you@example.com)"
                )],
                "awaiting": "email",   # ask again
            }

    elif field == "platform":
        return {"lead_platform": value, "awaiting": None}

    return {}


# ─────────────────────────────────────────────────────────
# NODE 4 – COLLECT LEAD  (ask for next missing field or fire tool)
# ─────────────────────────────────────────────────────────

def collect_node(state: State) -> State:
    name     = state.get("lead_name")
    email    = state.get("lead_email")
    platform = state.get("lead_platform")

    if not name:
        return {
            "collecting": True,
            "awaiting": "name",
            "messages": [AIMessage(
                content="Awesome! Let's get you signed up. "
                        "Could you start with your **full name**?"
            )],
        }

    if not email:
        return {
            "collecting": True,
            "awaiting": "email",
            "messages": [AIMessage(
                content=f"Thanks, {name}! What **email address** should we use to reach you?"
            )],
        }

    if not platform:
        return {
            "collecting": True,
            "awaiting": "platform",
            "messages": [AIMessage(
                content="Almost there! Which **platform** do you mainly create content on? "
                        "(e.g. YouTube, Instagram, TikTok, LinkedIn…)"
            )],
        }

    # ✅ All fields collected — fire the tool
    mock_lead_capture(name, email, platform)
    return {
        "lead_done": True,
        "collecting": False,
        "awaiting": None,
        "messages": [AIMessage(
            content=f"🎉 You're all set, {name}! "
                    f"Our team will reach out to **{email}** shortly with everything "
                    f"you need to start creating amazing videos on {platform}. "
                    f"Welcome to AutoStream! 🎬"
        )],
    }


# ─────────────────────────────────────────────────────────
# EDGE CONDITIONS
# ─────────────────────────────────────────────────────────

def after_router(state: State) -> str:
    intent = state.get("intent", "product_inquiry")
    if intent == "_collecting":
        return "parse_field"
    if intent == "high_intent" and not state.get("lead_done"):
        return "collect"
    return "respond"


def after_parse(state: State) -> str:
    # If email was invalid we already pushed a re-ask message; stay in collect
    if state.get("awaiting") == "email":
        return "end"   # The re-ask message was added; wait for next user turn
    if state.get("lead_done"):
        return "end"
    return "collect"


# ─────────────────────────────────────────────────────────
# BUILD GRAPH
# ─────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(State)

    g.add_node("router",      router_node)
    g.add_node("respond",     respond_node)
    g.add_node("collect",     collect_node)
    g.add_node("parse_field", parse_field_node)

    g.set_entry_point("router")

    g.add_conditional_edges("router", after_router, {
        "respond":     "respond",
        "collect":     "collect",
        "parse_field": "parse_field",
    })

    g.add_edge("respond",  END)
    g.add_edge("collect",  END)

    g.add_conditional_edges("parse_field", after_parse, {
        "collect": "collect",
        "end":     END,
    })

    return g.compile()


# ─────────────────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────────────────

def run():
    print("\n" + "=" * 60)
    print("     AutoStream AI Assistant")
    print("   Type 'exit' to quit.")
    print("=" * 60 + "\n")

    app = build_graph()

    state: State = {
        "messages":    [],
        "intent":      None,
        "lead_name":   None,
        "lead_email":  None,
        "lead_platform": None,
        "lead_done":   False,
        "collecting":  False,
        "awaiting":    None,
    }

    welcome = "Hi there!  I'm Pari from AutoStream. How can I help you today?"
    print(f"AutoStream > {welcome}\n")
    state["messages"].append(AIMessage(content=welcome))

    while True:
        try:
            user_input = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAutoStream > Goodbye! 👋\n")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "bye"}:
            print("\nAutoStream > Thanks for chatting! Have a great day. \n")
            break

        state["messages"].append(HumanMessage(content=user_input))

        try:
            state = app.invoke(state)
        except Exception as e:
            print(f"\n⚠️  Error: {e}\n")
            continue

        # Print the latest AI reply
        for msg in reversed(state["messages"]):
            if isinstance(msg, AIMessage):
                print(f"\nAutoStream > {msg.content}\n")
                break


if __name__ == "__main__":
    run()
