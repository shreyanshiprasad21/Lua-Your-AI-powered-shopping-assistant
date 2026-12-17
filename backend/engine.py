"""Lua chat engine with FAQ, order lookup, recommendations and session memory."""
import os, re, threading
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from sqlalchemy import Column, DateTime, Float, Integer, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()
Base = declarative_base()
ROOT = Path(__file__).resolve().parent.parent
DB_URL = os.getenv("DATABASE_URL", f"sqlite:///{ROOT / 'customer_service.db'}")
kwargs = {"connect_args": {"check_same_thread": False}} if DB_URL.startswith("sqlite") else {}
db_engine = create_engine(DB_URL, **kwargs)
SessionLocal = sessionmaker(bind=db_engine, expire_on_commit=False)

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
    # Only seed an empty database. Existing orders are never deleted.
    if os.getenv("SEED_DEMO_ORDERS", "true").lower() != "true":
        return
    with SessionLocal() as db:
        if db.query(Order).count() == 0:
            db.add_all([
                Order(customer_name="Alice Johnson", product="Laptop Pro 15", status="Delivered", price=1299.99),
                Order(customer_name="Bob Smith", product="Wireless Mouse", status="Shipped", price=29.99),
                Order(customer_name="Alice Johnson", product="USB-C Hub", status="Processing", price=49.99),
                Order(customer_name="Charlie Brown", product="Mechanical Keyboard", status="Delivered", price=159.99),
                Order(customer_name="Diana Prince", product="Monitor 27 inch", status="Shipped", price=399.99),
                Order(customer_name="Bob Smith", product="Laptop Stand", status="Delivered", price=79.99),
            ])
            db.commit()
seed_demo_orders()

FAQS = [
    ("Who are you?", "I'm Lua, your AI-powered shopping assistant. I answer FAQs, help check order status, and suggest products."),
    ("What is your return policy?", "You can return any item within 30 days for a full refund. Items must be in original condition with packaging."),
    ("How long does shipping take?", "Standard shipping takes 5-7 business days. Express shipping takes 2-3 business days. Free shipping is available over $50."),
    ("Do you offer international shipping?", "Yes, we ship to over 100 countries. International shipping typically takes 10-15 business days."),
    ("How can I track my order?", "Once your order ships, you'll receive a tracking number by email to track your package."),
    ("What payment methods do you accept?", "We accept major credit cards, PayPal, and Apple Pay."),
    ("Can I cancel my order?", "You can cancel within 24 hours of placing an order. After that it may have been processed or shipped."),
    ("What if I receive a damaged item?", "Contact support within 48 hours with photos. We'll arrange a replacement or refund."),
    ("Do you offer warranty on products?", "Electronic products come with a 1-year manufacturer warranty."),
    ("How do I contact customer support?", "Contact support at support@example.com or through the website live chat."),
    ("Are there student discounts?", "Students get 15% off with a valid student ID. Verify your student status during checkout."),
]
_llm = None
_llm_lock = threading.Lock()
_sessions = defaultdict(dict)
_sessions_lock = threading.Lock()

def get_llm():
    global _llm
    if _llm is None:
        with _llm_lock:
            if _llm is None:
                key = os.getenv("GROQ_API_KEY")
                if not key:
                    raise RuntimeError("GROQ_API_KEY is not configured on the server.")
                _llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0, api_key=key)
    return _llm

def search_faq(query):
    terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    ranked = []
    for question, answer in FAQS:
        words = set(re.findall(r"[a-z0-9]+", (question + " " + answer).lower()))
        ranked.append((len(terms & words), question, answer))
    ranked.sort(reverse=True, key=lambda item: item[0])
    hits = [f"{q} {a}" for score, q, a in ranked[:2] if score]
    return "\n".join(hits) if hits else "No directly matching FAQ was found."

def lookup_order(name):
    if not name:
        return "Please ask the customer for the name on the order before looking it up."
    with SessionLocal() as db:
        orders = db.query(Order).filter(Order.customer_name.ilike(f"%{name}%")).all()
        if not orders:
            return f"No orders found for customer: {name}"
        return "\n".join(f"Order #{o.id}: {o.product} - {o.status} (USD {o.price:.2f}, {o.order_date:%Y-%m-%d})" for o in orders)

def recommend_products(name):
    with SessionLocal() as db:
        orders = db.query(Order).filter(Order.customer_name.ilike(f"%{name}%")).all() if name else []
        bought = [o.product.lower() for o in orders]
    picks = []
    if not bought:
        picks = ["Laptop Pro 15 ($1299.99)", "Mechanical Keyboard ($159.99)", "Monitor 27 inch ($399.99)"]
    else:
        if any("laptop" in p for p in bought):
            picks += ["Laptop Stand ($79.99) - ergonomic workspace", "USB-C Hub ($49.99) - more connectivity"]
        if any("mouse" in p or "keyboard" in p for p in bought):
            picks.append("Ergonomic Mouse Pad ($19.99)")
        if any("monitor" in p for p in bought):
            picks.append("Monitor Arm ($89.99)")
        if not picks:
            picks = ["Wireless Mouse ($29.99)", "USB-C Hub ($49.99)", "Laptop Stand ($79.99)"]
    return "\n".join(picks[:3])

def classify(query):
    q = query.lower()
    if any(w in q for w in ["recommend", "suggest", "should i buy", "what product", "looking for"]):
        return "recommendation"
    if any(w in q for w in ["order", "track", "shipping", "delivery", "shipped", "where is my"]):
        return "order_status"
    return "faq"

def extract_name(query, remembered):
    match = re.search(r"(?:my name is|for|customer name is)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})", query)
    return match.group(1) if match else remembered or ""

def chat_with_lua(message: str, session_id: str = "web-session") -> str:
    """Route a message to Lua's FAQ, order, or product recommendation capability."""
    if not message.strip():
        return "Please enter a message so I can help."
    with _sessions_lock:
        name = extract_name(message, _sessions[session_id].get("customer_name"))
        if name:
            _sessions[session_id]["customer_name"] = name
    intent = classify(message)
    if intent == "order_status":
        tool_data = lookup_order(name)
        role = "You are Lua's order support specialist. Explain supplied order data. Never invent order details."
    elif intent == "recommendation":
        tool_data = recommend_products(name)
        role = "You are Lua, a thoughtful shopping assistant. Explain suggestions briefly and without pressure."
    else:
        tool_data = search_faq(message)
        role = "You are Lua's FAQ specialist. Answer only from supplied FAQ data. If it does not answer the question, say so."
    prompt = f"""You are Lua, an AI-powered shopping assistant.
{role}
Customer message: {message}
Relevant information from Lua's tools:
{tool_data}
Respond in a friendly, concise way. Do not claim an action was completed unless the data confirms it."""
    return str(get_llm().invoke(prompt).content).strip()
