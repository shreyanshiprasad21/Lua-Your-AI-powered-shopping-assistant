# Import all necessary libraries
import os
import getpass
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Dict, Any

# LangChain imports
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.tools import Tool
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

# Database imports
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime

# UI imports
import gradio as gr

# Console tracing (used for the orchestrator's routing trace + metrics dashboard)
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

console = Console()

print("All libraries imported successfully!")

import os
import getpass

from dotenv import load_dotenv
load_dotenv()  # loads GROQ_API_KEY from a local .env file, if present (e.g. when running locally, not Colab)

if not os.environ.get("GROQ_API_KEY"):
    os.environ["GROQ_API_KEY"] = getpass.getpass("Enter your Groq API Key: ")

print("Groq API key set!")


# SQLAlchemy Base class for our models
Base = declarative_base()

# Define the Order table structure
class Order(Base):
    """
    Represents a customer order in our system.
    Each order has an ID, customer name, product, status, price, and timestamp.
    """
    __tablename__ = 'orders'

    id = Column(Integer, primary_key=True)
    customer_name = Column(String(100), nullable=False)
    product = Column(String(200), nullable=False)
    status = Column(String(50), nullable=False)  # e.g., "Shipped", "Processing", "Delivered"
    price = Column(Float, nullable=False)
    order_date = Column(DateTime, default=datetime.utcnow)

    def to_dict(self):
        """Convert order object to dictionary for easy JSON serialization"""
        return {
            'id': self.id,
            'customer_name': self.customer_name,
            'product': self.product,
            'status': self.status,
            'price': self.price,
            'order_date': self.order_date.strftime('%Y-%m-%d %H:%M:%S')
        }

print("Database schema defined!")

# Choose your database backend: "docker" (MySQL container) or "sqlite" (local file, no Docker needed)
DB_BACKEND = "sqlite"  # "docker" or "sqlite"

if DB_BACKEND == "docker":
    # MySQL running in the Docker container (see customer-service-bot-db/docker-compose.yml)
    engine = create_engine('mysql+pymysql://appuser:apppassword@localhost:3306/customer_service', echo=False)
elif DB_BACKEND == "sqlite":
    # SQLite file (works instantly in Colab, no Docker required)
    engine = create_engine('sqlite:///customer_service.db', echo=False)
else:
    raise ValueError(f"Unknown DB_BACKEND: {DB_BACKEND!r}")

# Create all tables
Base.metadata.create_all(engine)

# Create a session factory
Session = sessionmaker(bind=engine)
session = Session()

print(f"Database created! (backend: {DB_BACKEND})")

# Add sample order data
sample_orders = [
    Order(customer_name="Alice Johnson", product="Laptop Pro 15", status="Delivered", price=1299.99),
    Order(customer_name="Bob Smith", product="Wireless Mouse", status="Shipped", price=29.99),
    Order(customer_name="Alice Johnson", product="USB-C Hub", status="Processing", price=49.99),
    Order(customer_name="Charlie Brown", product="Mechanical Keyboard", status="Delivered", price=159.99),
    Order(customer_name="Diana Prince", product="Monitor 27 inch", status="Shipped", price=399.99),
    Order(customer_name="Bob Smith", product="Laptop Stand", status="Delivered", price=79.99),
]

# Clear existing data and add fresh samples
session.query(Order).delete()
session.add_all(sample_orders)
session.commit()

print(f"Added {len(sample_orders)} sample orders to database")
print("\nSample order:")
print(f"  Customer: {sample_orders[0].customer_name}")
print(f"  Product: {sample_orders[0].product}")
print(f"  Status: {sample_orders[0].status}")

# Sample FAQ content for our customer service system
faq_documents = [
    "Who are you? I’m your AI-powered customer service assistant. I work with a team of specialized agents—one handles FAQs, one checks your order status, and another suggests products. I route your question to the right expert and combine the results to help you quickly and accurately.",

    "What is your return policy? You can return any item within 30 days of purchase for a full refund. The item must be in original condition with all packaging.",

    "How long does shipping take? Standard shipping takes 5-7 business days. Express shipping takes 2-3 business days. Free shipping is available on orders over $50.",

    "Do you offer international shipping? Yes, we ship to over 100 countries worldwide. International shipping typically takes 10-15 business days.",

    "How can I track my order? Once your order ships, you'll receive a tracking number via email. You can use this number on our website to track your package in real-time.",

    "What payment methods do you accept? We accept all major credit cards (Visa, MasterCard, American Express), PayPal, and Apple Pay.",

    "Can I cancel my order? You can cancel your order within 24 hours of placing it. After 24 hours, the order may have already been processed and shipped.",

    "What if I receive a damaged item? If you receive a damaged item, please contact us within 48 hours with photos. We'll send a replacement or provide a full refund immediately.",

    "Do you offer warranty on products? All electronic products come with a 1-year manufacturer warranty. Extended warranty options are available at checkout.",

    "How do I contact customer support? You can reach us via email at support@example.com, phone at 1-800-EXAMPLE, or through our 24/7 live chat on the website.",

    "Are there student discounts? Yes! Students get 15% off all purchases with a valid student ID. Verify your student status during checkout.",
]

# Convert FAQ strings to LangChain Document objects
documents = [Document(page_content=faq) for faq in faq_documents]

print(f"Created {len(documents)} FAQ documents")
print(f"\nSample FAQ:\n{faq_documents[0]}")

# Initialize HuggingFace embeddings (free, runs locally)
# First run downloads ~80MB model, after that it's instant
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Create FAISS vector store from documents
print("Building FAISS index...")
start = time.perf_counter()
vectorstore = FAISS.from_documents(documents, embeddings)
build_ms = (time.perf_counter() - start) * 1000

print(f"✅ FAISS vector store created in {build_ms:.0f} ms")
print("It can find the most relevant FAQs for any customer question.")

# Quick test: Search for relevant FAQs
test_query = "How long will my package take to arrive?"
results = vectorstore.similarity_search(test_query, k=2)

print(f"Test query: '{test_query}'")
print(f"\nTop {len(results)} relevant FAQs found:")
for i, doc in enumerate(results, 1):
    print(f"\n{i}. {doc.page_content[:100]}...")

# Initialize the LLM that will power our agents
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)  # llama-3.3-70b-versatile was deprecated by Groq on 2026-06-17

# ========================
# TOOL 1: FAQ Search Tool (with a simple in-memory cache)
# ========================
_faq_cache: Dict[str, List[Document]] = {}
cache_stats = {"hits": 0, "misses": 0}

def search_faq(query: str) -> str:
    """Searches the FAQ knowledge base for relevant information, caching repeat queries."""
    key = query.strip().lower()
    if key in _faq_cache:
        cache_stats["hits"] += 1
        results = _faq_cache[key]
    else:
        cache_stats["misses"] += 1
        results = vectorstore.similarity_search(query, k=2)
        _faq_cache[key] = results

    if not results:
        return "I couldn't find relevant information in our FAQ database."

    return "Based on our FAQ:\n\n" + "\n\n".join(
        f"{i}. {doc.page_content}" for i, doc in enumerate(results, 1)
    )

faq_tool = Tool(
    name="SearchFAQ",
    func=search_faq,
    description="Searches the FAQ knowledge base to answer common customer questions about policies, shipping, returns, payments, etc. Input should be the customer's question."
)

print("FAQ tool created (with caching)")

# ========================
# TOOL 2: Order Lookup Tool
# ========================
def lookup_order(customer_name: str) -> str:
    """Looks up order details for a customer from the database."""
    orders = session.query(Order).filter(Order.customer_name.ilike(f"%{customer_name}%")).all()
    if not orders:
        return f"No orders found for customer: {customer_name}"

    lines = [f"Found {len(orders)} order(s) for {customer_name}:\n"]
    for order in orders:
        lines.append(
            f"Order #{order.id}: {order.product} - {order.status} "
            f"(${order.price:.2f}, {order.order_date.strftime('%Y-%m-%d')})"
        )
    return "\n".join(lines)

order_tool = Tool(
    name="LookupOrder",
    func=lookup_order,
    description="Looks up order status and details for a customer by their name. Input should be the customer's full name or partial name."
)

print("Order lookup tool created")

# ========================
# TOOL 3: Product Recommendation Tool
# ========================
def recommend_products(customer_name: str) -> str:
    """Recommends products based on a customer's purchase history."""
    orders = session.query(Order).filter(Order.customer_name.ilike(f"%{customer_name}%")).all()
    if not orders:
        return "Since you're new, here are our best sellers: Laptop Pro 15 ($1299.99), Mechanical Keyboard ($159.99), and Monitor 27 inch ($399.99)"

    purchased = [order.product for order in orders]
    recommendations = []
    if any("Laptop" in p for p in purchased):
        recommendations += [
            "Laptop Stand ($79.99) - Perfect for ergonomic workspace",
            "USB-C Hub ($49.99) - Expand your connectivity",
        ]
    if any("Mouse" in p or "Keyboard" in p for p in purchased):
        recommendations.append("Ergonomic Mouse Pad ($19.99) - Comfortable wrist support")
    if any("Monitor" in p for p in purchased):
        recommendations.append("Monitor Arm ($89.99) - Save desk space")
    if not recommendations:
        recommendations = ["Wireless Mouse ($29.99)", "USB-C Hub ($49.99)", "Laptop Stand ($79.99)"]

    lines = ["Based on your previous purchases, we recommend:"]
    lines += [f"{i}. {rec}" for i, rec in enumerate(recommendations[:3], 1)]
    return "\n".join(lines)

recommendation_tool = Tool(
    name="RecommendProducts",
    func=recommend_products,
    description="Recommends products to a customer based on their purchase history. Input should be the customer's name."
)

print("Product recommendation tool created")

@dataclass
class AgentMetrics:
    """In-memory call metrics for one agent - a lightweight stand-in for real observability (e.g. Prometheus/Datadog)."""
    calls: int = 0
    errors: int = 0
    total_latency_ms: float = 0.0

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.calls if self.calls else 0.0


class SimpleAgent:
    """
    A minimal agent: it owns exactly ONE tool, so it never has to choose between
    tools - it just extracts the right input for that tool, calls it, and turns
    the result into a reply. Two LLM calls, no memory, no planning loop.
    The Orchestrator (Part 4) is what decides *which* SimpleAgent handles a query.
    """

    def __init__(self, llm, tool: Tool, system_prompt: str, name: str):
        self.llm = llm
        self.tool = tool
        self.system_prompt = system_prompt
        self.name = name
        self.metrics = AgentMetrics()

    def invoke(self, inputs: Dict[str, str]) -> Dict[str, str]:
        query = inputs["input"]
        start = time.perf_counter()
        try:
            tool_input = self._extract_input(query)
            tool_result = self.tool.func(tool_input)
            output = self._synthesize(query, tool_result)
        except Exception as e:
            self.metrics.errors += 1
            output = f"Sorry, {self.name} ran into an error: {e}"
        self.metrics.calls += 1
        self.metrics.total_latency_ms += (time.perf_counter() - start) * 1000
        return {"output": output}

    def _extract_input(self, query: str) -> str:
        """LLM call #1: pull just the parameter the tool needs out of the full query."""
        prompt = f"""Extract ONLY the input needed for this tool - nothing else.

Tool: {self.tool.name} - {self.tool.description}

Examples:
- "Check orders for Alice Johnson" -> Alice Johnson
- "What's the status of Bob's order?" -> Bob
- "What's your return policy?" -> return policy

Query: "{query}"
Extracted input:"""
        return self.llm.invoke(prompt).content.strip().strip('"\'')

    def _synthesize(self, query: str, tool_result: str) -> str:
        """LLM call #2: turn the raw tool output into a helpful reply."""
        prompt = f"""{self.system_prompt}

Customer question: {query}
Data from {self.tool.name}: {tool_result}

Write a short, helpful, conversational reply using this data:"""
        return self.llm.invoke(prompt).content


print("SimpleAgent class created (2 LLM calls per query, with built-in latency + error tracking)")

# ========================
# AGENT 1: FAQ Agent
# ========================

faq_agent_executor = SimpleAgent(
    llm=llm,
    tool=faq_tool,
    system_prompt="""You are a helpful FAQ specialist for a customer service team.

Your ONLY job is to answer common questions using the FAQ knowledge base.

When a customer asks a question:
1. Use the SearchFAQ tool to find relevant information
2. Provide a clear, friendly answer based on the FAQ results
3. If the FAQ doesn't cover the question, politely say you'll need to escalate to a specialist

Always be polite and concise.""",
    name="FAQ Agent"
)

print("FAQ Agent created")

# ========================
# AGENT 2: Order Status Agent
# ========================

order_agent_executor = SimpleAgent(
    llm=llm,
    tool=order_tool,
    system_prompt="""You are an order status specialist for customer service.

Your ONLY job is to help customers track their orders and provide shipping information.

When a customer asks about their order:
1. Extract the customer's name from the question
2. Use the LookupOrder tool to find their order details
3. Provide a clear summary of their order status
4. If no orders are found, politely inform them and suggest they check their email for order confirmation

Always be professional and helpful.""",
    name="Order Status Agent"
)
print("Order Status Agent created")

# ========================
# AGENT 3: Product Recommendation Agent
# ========================

recommendation_agent_executor = SimpleAgent(
    llm=llm,
    tool=recommendation_tool,
    system_prompt="""You are a product recommendation specialist for customer service.

Your job is to suggest products to customers based on their interests and purchase history.

When a customer asks for recommendations:
1. Try to identify the customer's name if provided
2. Use the RecommendProducts tool to generate personalized suggestions
3. Present the recommendations in an enthusiastic but not pushy way
4. Highlight why each product might be useful

Always be friendly and helpful, never aggressive.""",
    name="Product Recommendation Agent"
)

print("Product Recommendation Agent created")

class QueryClassifier:
    """
    Classifies customer queries to determine which agent should handle them.
    This is a simple rule-based classifier, but you could use an LLM for more complex routing.
    """

    @staticmethod
    def classify(query: str) -> str:
        """
        Determines the intent of a customer query.

        Returns:
            'faq' | 'order_status' | 'recommendation' | 'general'
        """
        query_lower = query.lower()

        # Order status keywords
        order_keywords = ['order', 'track', 'shipping', 'delivery', 'shipped', 'where is my']
        if any(keyword in query_lower for keyword in order_keywords):
            return 'order_status'

        # Recommendation keywords
        rec_keywords = ['recommend', 'suggest', 'should i buy', 'what product', 'looking for']
        if any(keyword in query_lower for keyword in rec_keywords):
            return 'recommendation'

        # FAQ keywords (broad coverage)
        faq_keywords = ['policy', 'return', 'refund', 'payment', 'how', 'what', 'when', 'warranty', 'support', 'contact']
        if any(keyword in query_lower for keyword in faq_keywords):
            return 'faq'

        # Default to general
        return 'general'

print("Query classifier created")

class CustomerServiceOrchestrator:
    """
    Routes each query to exactly one specialized agent based on intent,
    remembers the customer's name for the rest of a session, and keeps
    lightweight in-memory metrics - a stand-in for a real observability stack.
    """

    def __init__(self, faq_agent, order_agent, rec_agent, cache_stats=None):
        self.agents = {
            "faq": faq_agent,
            "order_status": order_agent,
            "recommendation": rec_agent,
        }
        self.classifier = QueryClassifier()
        self.sessions: Dict[str, Dict[str, Any]] = defaultdict(dict)  # in-memory "session store"
        self.cache_stats = cache_stats or {}

    def route_query(self, query: str, customer_name: str = None, session_id: str = "default") -> Dict[str, Any]:
        """Classify the query, route it to one agent, and remember the customer for this session."""
        session = self.sessions[session_id]
        customer_name = customer_name or session.get("customer_name")
        if customer_name:
            session["customer_name"] = customer_name

        intent = self.classifier.classify(query)
        agent_key = intent if intent in self.agents else "faq"
        agent = self.agents[agent_key]

        enriched_query = query
        if customer_name and agent_key != "faq":
            enriched_query = f"Customer name: {customer_name}. {query}"

        details = f"session=[cyan]{session_id}[/cyan]  intent=[magenta]{agent_key}[/magenta]"
        if customer_name:
            details += f"  customer=[green]{customer_name}[/green]"
        console.print(Panel(f"[bold]{query}[/bold]\n{details}", title="🔄 Orchestrator", border_style="blue", box=box.ROUNDED))

        response = agent.invoke({"input": enriched_query})
        return {"response": response["output"], "agent_used": agent_key}

    def handle_complex_query(self, query: str, customer_name: str = None, session_id: str = "default") -> str:
        """Fan out to two agents when a query needs both, then merge their answers."""
        needs_order = any(w in query.lower() for w in ["order", "track", "shipping"])
        needs_rec = any(w in query.lower() for w in ["recommend", "suggest", "similar"])

        if not (needs_order and needs_rec):
            return self.route_query(query, customer_name, session_id)["response"]

        console.print(Panel(
            "Needs both Order Status and Recommendations - calling both agents",
            title="🔀 Complex Query", border_style="yellow", box=box.ROUNDED,
        ))
        order_result = self.route_query(f"Show order status for {customer_name}", customer_name, session_id)
        rec_result = self.route_query(f"Recommend products for {customer_name}", customer_name, session_id)
        return (
            f"📦 ORDER STATUS:\n{order_result['response']}\n\n"
            f"🎯 RECOMMENDATIONS:\n{rec_result['response']}"
        )

    def show_metrics(self):
        """Print a lightweight observability dashboard - not real prod metrics, but the same shape."""
        table = Table(title="📊 Agent Observability", box=box.ROUNDED, header_style="bold cyan")
        table.add_column("Agent")
        table.add_column("Calls", justify="right")
        table.add_column("Avg Latency", justify="right")
        table.add_column("Errors", justify="right")
        for name, agent in self.agents.items():
            m = agent.metrics
            table.add_row(name, str(m.calls), f"{m.avg_latency_ms:.0f} ms", str(m.errors))
        console.print(table)

        if self.cache_stats:
            hits, misses = self.cache_stats.get("hits", 0), self.cache_stats.get("misses", 0)
            total = hits + misses
            rate = f"{hits / total:.0%}" if total else "n/a"
            console.print(f"[dim]FAQ cache: {hits} hits / {misses} misses ({rate} hit rate)[/dim]")


# Initialize the orchestrator with all three agents
orchestrator = CustomerServiceOrchestrator(
    faq_agent=faq_agent_executor,
    order_agent=order_agent_executor,
    rec_agent=recommendation_agent_executor,
    cache_stats=cache_stats,
)

print("Orchestrator initialized and ready!")

# Test 1: FAQ Query
result = orchestrator.route_query("What is your return policy?", session_id="demo")
console.print(Panel(result["response"], title="✨ Response", border_style="green", box=box.ROUNDED))

# Test 2: Order Status Query
result = orchestrator.route_query("Can you check the status of orders for Bob Smith?", session_id="demo")
console.print(Panel(result["response"], title="✨ Response", border_style="green", box=box.ROUNDED))

# Test 3: Product Recommendation Query
result = orchestrator.route_query("I'm looking for product recommendations", customer_name="Diana Prince", session_id="demo")
console.print(Panel(result["response"], title="✨ Response", border_style="green", box=box.ROUNDED))

# Test 4: Complex Multi-Agent Query
final = orchestrator.handle_complex_query(
    "What's my order status and can you recommend similar products?",
    customer_name="Bob Smith",
    session_id="demo",
)
console.print(Panel(final, title="✨ Final Response", border_style="green", box=box.ROUNDED))

# Test 5: Session memory - no name needed, the orchestrator remembers it from Test 2
result = orchestrator.route_query("What products would you recommend for me?", session_id="demo")
console.print(Panel(result["response"], title="✨ Response (name remembered from session)", border_style="green", box=box.ROUNDED))

orchestrator.show_metrics()

def gradio_chat(message: str, history: List) -> str:
    """Routes each chat message through the orchestrator. A "my name is X" phrase
    lets the orchestrator's session memory personalize the rest of the conversation."""
    customer_name = None
    if "my name is" in message.lower():
        customer_name = message.lower().split("my name is", 1)[1].strip().split()[0].title()

    result = orchestrator.route_query(message, customer_name, session_id="gradio")
    return result["response"]

print("Chat handler ready")

# Create the Gradio chat interface (compatible with Gradio 4.x+)
demo = gr.ChatInterface(
    fn=gradio_chat,
    title="🤖 Customer Service AI Assistant",
    description="❓ FAQs | 📦 Order Status | 🎯 Product Recommendations",
    examples=[
        "What is your return policy?",
        "Check orders for Alice Johnson",
        "Recommend products for Diana Prince",
    ],
)

demo.launch(debug=True, share=True)

