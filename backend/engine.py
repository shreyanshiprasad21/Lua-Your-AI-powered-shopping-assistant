
"""Lua AI shopping assistant: conversation, product search, FAQs,
order lookup, and session memory."""

import os
import re
import json
import threading
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from groq import Groq

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    String,
    create_engine,
)
from sqlalchemy.orm import declarative_base, sessionmaker


# =========================================================
# CONFIGURATION
# =========================================================

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent

DB_URL = os.getenv(
    "DATABASE_URL",
    f"sqlite:///{ROOT / 'customer_service.db'}"
)

db_kwargs = (
    {"connect_args": {"check_same_thread": False}}
    if DB_URL.startswith("sqlite")
    else {}
)

db_engine = create_engine(DB_URL, **db_kwargs)

SessionLocal = sessionmaker(
    bind=db_engine,
    expire_on_commit=False
)

Base = declarative_base()


# =========================================================
# DATABASE AND ORDERS
# =========================================================

class Order(Base):
    __tablename__ = "orders"

    id = Column(Integer, primary_key=True)
    customer_name = Column(String(100), nullable=False)
    product = Column(String(200), nullable=False)
    status = Column(String(50), nullable=False)
    price = Column(Float, nullable=False)
    order_date = Column(DateTime, default=datetime.utcnow)


Base.metadata.create_all(db_engine)


def seed_demo_orders():
    """Add demo orders only when the database is empty."""

    if os.getenv("SEED_DEMO_ORDERS", "true").lower() != "true":
        return

    with SessionLocal() as db:

        if db.query(Order).count() == 0:

            db.add_all([
                Order(
                    customer_name="Alice Johnson",
                    product="Laptop Pro 15",
                    status="Delivered",
                    price=1299.99
                ),
                Order(
                    customer_name="Bob Smith",
                    product="Wireless Mouse",
                    status="Shipped",
                    price=29.99
                ),
                Order(
                    customer_name="Alice Johnson",
                    product="USB-C Hub",
                    status="Processing",
                    price=49.99
                ),
                Order(
                    customer_name="Charlie Brown",
                    product="Mechanical Keyboard",
                    status="Delivered",
                    price=159.99
                ),
                Order(
                    customer_name="Diana Prince",
                    product="Monitor 27 inch",
                    status="Shipped",
                    price=399.99
                ),
                Order(
                    customer_name="Bob Smith",
                    product="Laptop Stand",
                    status="Delivered",
                    price=79.99
                ),
            ])

            db.commit()


seed_demo_orders()


# =========================================================
# FAQ DATA
# =========================================================

FAQS = [
    (
        "Who are you?",
        "I'm Lua, your AI-powered shopping assistant. "
        "I answer FAQs, help check order status, and suggest products."
    ),
    (
        "What is your return policy?",
        "You can return any item within 30 days for a full refund. "
        "Items must be in original condition with packaging."
    ),
    (
        "How long does shipping take?",
        "Standard shipping takes 5-7 business days. "
        "Express shipping takes 2-3 business days. "
        "Free shipping is available over $50."
    ),
    (
        "Do you offer international shipping?",
        "Yes, we ship to over 100 countries. "
        "International shipping typically takes 10-15 business days."
    ),
    (
        "How can I track my order?",
        "Once your order ships, you'll receive a tracking number "
        "by email to track your package."
    ),
    (
        "What payment methods do you accept?",
        "We accept major credit cards, PayPal, and Apple Pay."
    ),
    (
        "Can I cancel my order?",
        "You can cancel within 24 hours of placing an order. "
        "After that it may have been processed or shipped."
    ),
    (
        "What if I receive a damaged item?",
        "Contact support within 48 hours with photos. "
        "We'll arrange a replacement or refund."
    ),
    (
        "Do you offer warranty on products?",
        "Electronic products come with a 1-year manufacturer warranty."
    ),
    (
        "How do I contact customer support?",
        "Contact support at support@example.com or through the website live chat."
    ),
    (
        "Are there student discounts?",
        "Students get 15% off with a valid student ID. "
        "Verify your student status during checkout."
    ),
]


# =========================================================
# SESSION MEMORY
# =========================================================

_llm = None
_llm_lock = threading.Lock()

_sessions = defaultdict(dict)
_sessions_lock = threading.Lock()

MAX_HISTORY = 12


def get_history(session_id):
    """Get recent conversation history for a session."""

    with _sessions_lock:
        return list(
            _sessions[session_id].get("history", [])
        )


def remember_message(session_id, role, content):
    """Save a conversation message."""

    with _sessions_lock:

        if "history" not in _sessions[session_id]:
            _sessions[session_id]["history"] = []

        _sessions[session_id]["history"].append({
            "role": role,
            "content": content
        })

        _sessions[session_id]["history"] = (
            _sessions[session_id]["history"][-MAX_HISTORY:]
        )


# =========================================================
# GROQ LANGUAGE MODEL
# =========================================================

def get_llm():
    """Create the language model only when needed."""

    global _llm

    if _llm is None:

        with _llm_lock:

            if _llm is None:

                key = os.getenv("GROQ_API_KEY")

                if not key:
                    raise RuntimeError(
                        "GROQ_API_KEY is not configured."
                    )

                _llm = ChatGroq(
                    model=os.getenv(
                        "GROQ_MODEL",
                        "openai/gpt-oss-120b"
                    ),
                    temperature=0.2,
                    api_key=key
                )

    return _llm


# =========================================================
# FAQ SEARCH
# =========================================================

def search_faq(query):
    """Find the most relevant FAQ entries."""

    terms = set(
        re.findall(r"[a-z0-9]+", query.lower())
    )

    ranked = []

    for question, answer in FAQS:

        words = set(
            re.findall(
                r"[a-z0-9]+",
                (question + " " + answer).lower()
            )
        )

        score = len(terms & words)

        ranked.append((score, question, answer))

    ranked.sort(
        reverse=True,
        key=lambda item: item[0]
    )

    hits = [
        f"{question}\n{answer}"
        for score, question, answer in ranked[:3]
        if score > 0
    ]

    return (
        "\n\n".join(hits)
        if hits
        else "No directly matching FAQ was found."
    )


# =========================================================
# ORDER LOOKUP
# =========================================================

def lookup_order(name):
    """Look up orders using the customer's name."""

    if not name:

        return (
            "The customer's name is required. "
            "Ask for the full name used when placing the order."
        )

    with SessionLocal() as db:

        orders = (
            db.query(Order)
            .filter(
                Order.customer_name.ilike(f"%{name}%")
            )
            .all()
        )

        if not orders:
            return f"No orders found for customer: {name}"

        return "\n".join(
            f"Order #{o.id}: {o.product} - {o.status} "
            f"(USD {o.price:.2f}, {o.order_date:%Y-%m-%d})"
            for o in orders
        )


# =========================================================
# CUSTOMER NAME EXTRACTION
# =========================================================

def extract_name(query, remembered):

    match = re.search(
        r"(?:my name is|for|customer name is)\s+"
        r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})",
        query
    )

    return match.group(1) if match else remembered or ""


# =========================================================
# LIVE INTERNET PRODUCT SEARCH
# =========================================================

def recommend_products(query, customer_name="", history=None):
    """Search the internet for real products."""

    if not query.strip():
        return "Please describe the product you need."

    with SessionLocal() as db:

        orders = (
            db.query(Order)
            .filter(
                Order.customer_name.ilike(
                    f"%{customer_name}%"
                )
            )
            .all()
            if customer_name
            else []
        )

        bought = [o.product for o in orders]

    purchase_context = (
        ", ".join(bought)
        if bought
        else "No purchase history available."
    )

    conversation_context = ""

    if history:

        conversation_context = "\n".join(
            f"{item['role']}: {item['content']}"
            for item in history[-6:]
        )

    key = os.getenv("GROQ_API_KEY")

    if not key:
        return "Product search is unavailable because the API key is not configured."

    try:

        client = Groq(api_key=key)

        response = client.chat.completions.create(

            model=os.getenv(
                "GROQ_MODEL",
                "openai/gpt-oss-120b"
            ),

            messages=[
                {
                    "role": "user",
                    "content": f"""
You are Lua, an intelligent AI shopping assistant.

Search the internet for real products matching the customer's
latest request.

Latest customer message:
{query}

Previous conversation:
{conversation_context}

Previous purchases:
{purchase_context}

Instructions:

- Prioritize products available in India.
- Respect the customer's budget and preferences.
- Understand follow-up requests using conversation context.
- Recommend up to three relevant products.
- Include product name, advertised price, store,
  important features, and direct product link.
- Include source citations when available.
- Never invent products, prices, features, or links.
- If information cannot be verified, clearly say so.
- Mention that prices and availability may change.
- If the customer's request is unclear, ask a useful question.
"""
                }
            ],

            tools=[
                {"type": "browser_search"}
            ],

            tool_choice="required",
            temperature=0.2,
            max_completion_tokens=2048
        )

        return (
            response.choices[0].message.content
            or "I couldn't retrieve product recommendations. Please try again."
        )

    except Exception as error:

        print(f"Lua product search error: {error}")

        return (
            "I'm having trouble searching for products right now. "
            "Please try again shortly."
        )


# =========================================================
# AI INTENT UNDERSTANDING
# =========================================================

def fallback_classify(query, history=None):
    """
    Basic fallback classification if the AI service is unavailable.
    """

    q = query.lower()

    # Order-related requests

    if any(w in q for w in [
        "order status",
        "track my order",
        "where is my order",
        "my shipment",
        "my delivery",
        "tracking number",
        "order number"
    ]):
        return "order_status"

    # Product-related requests

    if any(w in q for w in [
        "recommend",
        "suggest",
        "looking for",
        "i need",
        "i want to buy",
        "find me",
        "compare products",
        "which should i buy",
        "show me another",
        "something cheaper",
        "something better"
    ]):
        return "recommendation"

    # FAQ requests

    if any(w in q for w in [
        "return policy",
        "refund policy",
        "payment methods",
        "exchange policy",
        "shipping policy",
        "student discount"
    ]):
        return "faq"

    # Follow-up context

    if history and any(w in q for w in [
        "those",
        "them",
        "another",
        "cheaper",
        "better",
        "different",
        "more options"
    ]):
        return "recommendation"

    # Never force general messages into FAQ.

    return "general"


def understand_message(query, history=None):
    """
    Understand the customer's intent using AI.

    The AI also creates a response for general conversation,
    avoiding an additional AI request for ordinary messages.
    """

    history = history or []

    history_text = "\n".join(
        f"{item['role']}: {item['content']}"
        for item in history[-8:]
    )

    try:

        response = get_llm().invoke(f"""
You are Lua's conversation understanding system.

Read the customer's latest message and previous conversation.

Understand the actual meaning and choose one category:

recommendation:
The customer wants to discover, find, compare, evaluate,
or purchase products.

order_status:
The customer wants information about an existing order,
delivery, shipment, or tracking.

faq:
The customer asks about store policies, returns, refunds,
payments, warranties, or customer support.

general:
Greetings, casual conversation, explanations, general questions,
follow-up conversation, and anything that does not clearly
belong to the other categories.

IMPORTANT:

- Understand meaning, not just keywords.
- "I need something for travelling" is recommendation.
- "Show me something cheaper" may be recommendation
  when previous messages discuss products.
- "I don't like those options" is a product-search follow-up
  when previous messages contain recommendations.
- "How are you?" is general.
- "What is the difference between Bluetooth and Wi-Fi?" is general.
- Do not classify every unfamiliar message as FAQ.

Return a JSON object in this exact format:

{{
    "intent": "recommendation",
    "reply": ""
}}

For general messages, write a friendly and helpful response
in the reply field.

For recommendation, order_status, and faq, leave reply empty.

Allowed intent values:
recommendation, order_status, faq, general.

Previous conversation:
{history_text}

Latest customer message:
{query}

Return ONLY valid JSON.
""")

        result = str(response.content).strip()

        # Remove optional Markdown code fences.

        result = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            result,
            flags=re.IGNORECASE
        )

        data = json.loads(result)

        intent = data.get("intent", "").lower()

        if intent not in [
            "recommendation",
            "order_status",
            "faq",
            "general"
        ]:
            raise ValueError("Invalid intent returned by AI.")

        return {
            "intent": intent,
            "reply": str(data.get("reply", "")).strip()
        }

    except Exception as error:

        print(f"Lua intent understanding error: {error}")

        return {
            "intent": fallback_classify(query, history),
            "reply": ""
        }


def classify(query, history=None):
    """Return the detected customer intent."""

    result = understand_message(query, history)

    return result["intent"]


# =========================================================
# MAIN LUA CHAT ENGINE
# =========================================================

def chat_with_lua(
    message: str,
    session_id: str = "web-session"
) -> str:

    """Main conversation engine for Lua."""

    if not message or not message.strip():
        return "Please enter a message so I can help."

    # Get previous conversation before saving this message.

    history = get_history(session_id)

    # Remember customer name.

    with _sessions_lock:

        name = extract_name(
            message,
            _sessions[session_id].get("customer_name")
        )

        if name:
            _sessions[session_id]["customer_name"] = name

    # Understand the customer's intent.

    understanding = understand_message(
        message,
        history
    )

    intent = understanding["intent"]

    print(f"Lua detected intent: {intent}")

    try:

        # -------------------------------------------------
        # PRODUCT RECOMMENDATIONS
        # -------------------------------------------------

        if intent == "recommendation":

            reply = recommend_products(
                message,
                name,
                history
            )

        # -------------------------------------------------
        # ORDER TRACKING
        # -------------------------------------------------

        elif intent == "order_status":

            tool_data = lookup_order(name)

            prompt = f"""
You are Lua's order support specialist.

Customer message:
{message}

Order information:
{tool_data}

Previous conversation:
{history}

Instructions:

- Explain the order information clearly.
- Never invent order details or tracking numbers.
- If the customer has not provided their name,
  politely ask for their full name.
- If no order is found, explain this honestly.
- Do not claim an order has shipped or been delivered
  unless the database confirms it.
"""

            reply = str(
                get_llm().invoke(prompt).content
            ).strip()

        # -------------------------------------------------
        # FAQ SUPPORT
        # -------------------------------------------------

        elif intent == "faq":

            tool_data = search_faq(message)

            prompt = f"""
You are Lua, a friendly customer support assistant.

Customer message:
{message}

Relevant FAQ information:
{tool_data}

Previous conversation:
{history}

Instructions:

- Use FAQ information when it is relevant.
- Do not invent official store policies.
- If the FAQ does not contain the answer,
  explain that you cannot confirm the official policy.
- Offer helpful general guidance where appropriate.
- Do not automatically say that you have no information.
- Keep the response friendly and useful.
"""

            reply = str(
                get_llm().invoke(prompt).content
            ).strip()

        # -------------------------------------------------
        # GENERAL CONVERSATION
        # -------------------------------------------------

        else:

            reply = understanding["reply"]

            # Fallback if the AI returned no general response.

            if not reply:

                prompt = f"""
You are Lua, a friendly and intelligent AI shopping assistant.

Previous conversation:
{history}

Customer message:
{message}

Respond naturally and helpfully.

You can answer general questions, explain concepts,
have casual conversations, and help with shopping decisions.

Do not force every message into an FAQ or product search.

Never invent order information or pretend to have searched
the internet when you have not.
"""

                reply = str(
                    get_llm().invoke(prompt).content
                ).strip()

    except Exception as error:

        print(f"Lua conversation error: {error}")

        reply = (
            "I'm having a little trouble processing that right now. "
            "Please try again in a moment."
        )

    # Save the complete conversation turn.

    remember_message(
        session_id,
        "user",
        message
    )

    remember_message(
        session_id,
        "assistant",
        reply
    )

    return reply
