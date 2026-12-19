import { useEffect, useRef, useState } from "react";
import {
  ArrowUp,
  Bot,
  Menu,
  Plus,
  ShoppingBag,
  Sparkles,
  User,
  X,
} from "lucide-react";

const API = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(
  /\/+$/,
  "",
);

const suggestions = [
  ["↗", "Track an order", "Find out where your order is"],
  ["✳", "Product recommendations", "Find something you'll love"],
  ["?", "Ask Lua anything", "Shipping, returns and more"],
];

export default function App() {
  const [sessionId] = useState(
    () => window.crypto?.randomUUID?.() || "lua-" + Date.now(),
  );

  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("checking");
  const [menu, setMenu] = useState(false);

  const inputRef = useRef(null);
  const bottomRef = useRef(null);

  useEffect(() => {
    let cancelled = false;

    fetch(API + "/health")
      .then((response) => {
        if (!response.ok) {
          throw new Error("Backend unavailable");
        }

        if (!cancelled) setStatus("online");
      })
      .catch(() => {
        if (!cancelled) setStatus("offline");
      });

    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView?.({
      behavior: "smooth",
      block: "end",
    });
  }, [messages, busy]);

  async function send(text) {
    const message = String(text ?? input).trim();

    if (!message || busy) return;

    setInput("");
    setMessages((old) => [...old, { role: "user", content: message }]);
    setBusy(true);

    try {
      const response = await fetch(API + "/api/chat", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          message,
          session_id: sessionId,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Lua couldn't respond. Please try again.",
        );
      }

      const reply =
        typeof data.reply === "string"
          ? data.reply
          : data.reply != null
            ? JSON.stringify(data.reply)
            : "Lua received your message but returned an empty response.";

      setMessages((old) => [...old, { role: "assistant", content: reply }]);

      setStatus("online");
    } catch (error) {
      console.error("Lua chat error:", error);

      setMessages((old) => [
        ...old,
        {
          role: "assistant",
          content:
            error.message ||
            "Couldn't connect to Lua. Please check the server.",
        },
      ]);
    } finally {
      setBusy(false);
      inputRef.current?.focus?.();
    }
  }

  return (
    <div className="app-shell">
      {menu && (
        <button
          className="scrim"
          aria-label="Close menu"
          onClick={() => setMenu(false)}
        />
      )}

      <aside className={"sidebar " + (menu ? "sidebar-open" : "")}>
        <div className="brand">
          <div className="brand-mark">
            <ShoppingBag size={19} />
          </div>

          <span>
            lua<span className="brand-period">.</span>
          </span>

          <button
            className="icon-button mobile-close"
            onClick={() => setMenu(false)}
          >
            <X size={18} />
          </button>
        </div>

        <button
          className="new-chat"
          onClick={() => {
            setMessages([]);
            setInput("");
            setMenu(false);
          }}
        >
          <Plus size={17} /> New chat <span>⌘ K</span>
        </button>

        <div className="sidebar-label">YOUR SPACE</div>

        <div className="sidebar-note">
          <div className="note-icon">
            <Sparkles size={15} />
          </div>

          <div>
            <strong>Your shopping sidekick</strong>
            <p>Thoughtful help, minus the endless searching.</p>
          </div>
        </div>

        <div className="sidebar-bottom">
          <div className="profile-avatar">L</div>

          <div className="profile-copy">
            <strong>Lua assistant</strong>
            <span>Personal shopping AI</span>
          </div>

          <span
            className={"status-dot " + (status === "online" ? "online" : "")}
          />
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="icon-button menu-button"
              onClick={() => setMenu(true)}
            >
              <Menu size={19} />
            </button>

            <div className="breadcrumb">
              Workspace <span>/</span> <strong>New conversation</strong>
            </div>
          </div>

          <div className="topbar-right">
            <span className={"connection-label " + status}>
              <i />
              {status === "online"
                ? "Connected"
                : status === "offline"
                  ? "Server offline"
                  : "Connecting"}
            </span>

            <div className="top-avatar">S</div>
          </div>
        </header>

        <section className="conversation">
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-orb">
                <div className="orb-core">
                  <ShoppingBag size={27} />
                </div>

                <span className="orb-spark spark-one">✳</span>
                <span className="orb-spark spark-two">✦</span>
              </div>

              <div className="eyebrow">
                <span /> YOUR PERSONAL SHOPPING ASSISTANT
              </div>

              <h1>
                Good things start
                <br />
                with <em>a conversation.</em>
              </h1>

              <p className="welcome-copy">
                I'm Lua. Tell me what you're looking for, what you're curious
                about, or what you need help with. We'll figure it out together.
              </p>

              <div className="prompt-grid">
                {suggestions.map(([icon, title, detail]) => (
                  <button
                    className="prompt-card"
                    key={title}
                    onClick={() =>
                      send(
                        title === "Track an order"
                          ? "Can you help me track my order?"
                          : title === "Product recommendations"
                            ? "Can you recommend some products for me?"
                            : "What is your return policy?",
                      )
                    }
                  >
                    <span className="prompt-icon">{icon}</span>

                    <span>
                      <strong>{title}</strong>
                      <small>{detail}</small>
                    </span>

                    <span className="prompt-arrow">↗</span>
                  </button>
                ))}
              </div>

              <div className="privacy-note">
                <Sparkles size={13} />A little more helpful with every
                conversation.
              </div>
            </div>
          ) : (
            <div className="message-list">
              {messages.map((message, index) => (
                <div className={"message-row " + message.role} key={index}>
                  <div className="message-avatar">
                    {message.role === "assistant" ? (
                      <ShoppingBag size={15} />
                    ) : (
                      <User size={15} />
                    )}
                  </div>

                  <div className="message-body">
                    <div className="message-name">
                      {message.role === "assistant" ? "Lua" : "You"}
                      <span>
                        {message.role === "assistant" ? "AI ASSISTANT" : ""}
                      </span>
                    </div>

                    <div className="message-content">{message.content}</div>
                  </div>
                </div>
              ))}

              {busy && (
                <div className="message-row assistant">
                  <div className="message-avatar">
                    <Bot size={15} />
                  </div>

                  <div className="message-body">
                    <div className="message-name">
                      Lua <span>THINKING</span>
                    </div>

                    <div className="typing">
                      <i />
                      <i />
                      <i />
                    </div>
                  </div>
                </div>
              )}

              <div ref={bottomRef} />
            </div>
          )}
        </section>

        <footer className="composer-area">
          <form
            className="composer"
            onSubmit={(event) => {
              event.preventDefault();
              send();
            }}
          >
            <input
              ref={inputRef}
              value={input}
              onChange={(event) => setInput(event.target.value)}
              placeholder="Ask Lua anything..."
              aria-label="Message Lua"
              disabled={busy}
            />

            <div className="composer-bottom">
              <span>
                <Sparkles size={13} />
                Made for your next great find
              </span>

              <button
                className="send-button"
                type="submit"
                disabled={!input.trim() || busy}
                aria-label="Send message"
              >
                <ArrowUp size={18} />
              </button>
            </div>
          </form>

          <p className="disclaimer">
            Lua can make mistakes. Double-check important order and product
            details.
          </p>
        </footer>
      </main>
    </div>
  );
}
