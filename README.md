# Lua--Your-AI-powered-shopping-assistant
An intelligent customer support system built using Python, LLMs, LangChain, FAISS, and SQLAlchemy. The application uses a multi-agent architecture to understand customer queries, classify user intent, and delegate tasks to specialized AI agents.


### Key Features

- **FAQ Assistant:** Uses semantic search and a FAISS vector store to retrieve relevant answers from a knowledge base.
- **Order Status Tracking:** Retrieves customer order information, including product details, order status, dates, and prices from an SQLite database.
- **Product Recommendations:** Suggests personalized products based on customers' previous purchases and preferences.
- **Intelligent Query Classification:** Automatically identifies whether a query relates to FAQs, order tracking, or product recommendations.
- **Multi-Agent Orchestration:** Coordinates multiple specialized agents and combines their responses when a query requires multiple services.
- **Session Memory:** Maintains customer context across conversations, allowing users to ask follow-up questions without repeatedly providing their details.
- **Caching:** Implements caching for FAQ retrieval to improve efficiency.
- **Performance Monitoring:** Includes built-in latency and error tracking for agent execution.

### Architecture

The system consists of three specialized agents:

1. **FAQ Agent** – Handles general customer questions using retrieval-augmented generation (RAG).
2. **Order Status Agent** – Fetches and presents order information from the database.
3. **Product Recommendation Agent** – Generates contextual product suggestions.

An orchestrator classifies incoming queries and routes them to the appropriate agent. For complex queries, it invokes multiple agents and combines their outputs into a single response.

### Tech Stack

- **Language:** Python
- **AI/LLM:** Large Language Models (LLMs)
- **Framework:** LangChain
- **Vector Database:** FAISS
- **Embeddings:** Hugging Face Sentence Transformers
- **Database:** SQLite
- **ORM:** SQLAlchemy

### Example Use Cases

- Asking about company policies, shipping, and returns.
- Checking the delivery status of customer orders.
- Receiving personalized product recommendations.
- Asking multiple questions in a single conversation and receiving a combined response.

### Project Objective

The goal of this project is to demonstrate how multi-agent AI architectures can automate customer support workflows by combining LLM-powered reasoning, semantic search, database integration, and intelligent task orchestration.
