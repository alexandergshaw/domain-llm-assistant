"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import ChatInput from "@/components/ChatInput";
import ChatMessage from "@/components/ChatMessage";
import ModelControls from "@/components/ModelControls";
import RetrievedContext from "@/components/RetrievedContext";
import Sidebar from "@/components/Sidebar";
import { sendMessage } from "@/lib/api";
import { Conversation, Message, ModelParams } from "@/lib/types";

const STORAGE_KEY = "domain-llm-conversations";

function generateId() {
  return Date.now().toString(36) + Math.random().toString(36).slice(2);
}

function makeTitle(firstMessage: string) {
  return firstMessage.slice(0, 40) + (firstMessage.length > 40 ? "…" : "");
}

function loadConversations(): Conversation[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? (JSON.parse(raw) as Conversation[]) : [];
  } catch {
    return [];
  }
}

function saveConversations(conversations: Conversation[]) {
  if (typeof window === "undefined") return;
  localStorage.setItem(STORAGE_KEY, JSON.stringify(conversations));
}

const DEFAULT_PARAMS: ModelParams = {
  temperature: 0.8,
  top_k: 50,
  max_new_tokens: 256,
};

export default function Home() {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastContext, setLastContext] = useState<string[] | null>(null);
  const [params, setParams] = useState<ModelParams>(DEFAULT_PARAMS);
  const [useRetrieval, setUseRetrieval] = useState(true);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const bottomRef = useRef<HTMLDivElement>(null);

  // Load conversations from localStorage on mount
  useEffect(() => {
    const stored = loadConversations();
    setConversations(stored);
  }, []);

  // Persist conversations whenever they change
  useEffect(() => {
    saveConversations(conversations);
  }, [conversations]);

  // Scroll to bottom when messages change
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, lastContext]);

  // Sync active conversation messages
  useEffect(() => {
    if (activeId) {
      const conv = conversations.find((c) => c.id === activeId);
      if (conv) setMessages(conv.messages);
    }
  }, [activeId, conversations]);

  const upsertConversation = useCallback(
    (id: string, updatedMessages: Message[]) => {
      setConversations((prev) => {
        const existing = prev.find((c) => c.id === id);
        if (existing) {
          return prev.map((c) =>
            c.id === id ? { ...c, messages: updatedMessages } : c
          );
        }
        const title = makeTitle(updatedMessages[0]?.content ?? "New Chat");
        const newConv: Conversation = {
          id,
          title,
          messages: updatedMessages,
          createdAt: Date.now(),
        };
        return [newConv, ...prev];
      });
    },
    []
  );

  function handleNew() {
    const id = generateId();
    setActiveId(id);
    setMessages([]);
    setLastContext(null);
    setError(null);
  }

  function handleSelect(id: string) {
    const conv = conversations.find((c) => c.id === id);
    if (!conv) return;
    setActiveId(id);
    setMessages(conv.messages);
    setLastContext(null);
    setError(null);
  }

  function handleDelete(id: string) {
    setConversations((prev) => prev.filter((c) => c.id !== id));
    if (activeId === id) {
      setActiveId(null);
      setMessages([]);
      setLastContext(null);
    }
  }

  function handleClear() {
    setMessages([]);
    setLastContext(null);
    setError(null);
    if (activeId) {
      upsertConversation(activeId, []);
    }
  }

  async function handleSubmit() {
    const text = input.trim();
    if (!text || loading) return;

    const currentId = activeId ?? generateId();
    if (!activeId) setActiveId(currentId);

    const userMsg: Message = { role: "user", content: text };
    const nextMessages: Message[] = [...messages, userMsg];
    setMessages(nextMessages);
    setInput("");
    setLoading(true);
    setError(null);
    setLastContext(null);

    try {
      const res = await sendMessage({
        message: text,
        history: messages,
        use_retrieval: useRetrieval,
        ...params,
      });

      const assistantMsg: Message = { role: "assistant", content: res.response };
      const finalMessages: Message[] = [...nextMessages, assistantMsg];
      setMessages(finalMessages);
      setLastContext(res.retrieved_context ?? null);
      upsertConversation(currentId, finalMessages);
    } catch (err) {
      setError(err instanceof Error ? err.message : "An error occurred.");
    } finally {
      setLoading(false);
    }
  }

  const activeConversation = conversations.find((c) => c.id === activeId);

  return (
    <div className="flex h-screen bg-gray-100 overflow-hidden">
      {/* Sidebar */}
      {sidebarOpen && (
        <Sidebar
          conversations={conversations}
          activeId={activeId}
          onSelect={handleSelect}
          onNew={handleNew}
          onDelete={handleDelete}
        />
      )}

      {/* Main content */}
      <div className="flex flex-1 flex-col min-w-0">
        {/* Header */}
        <header className="flex items-center gap-3 border-b border-gray-200 bg-white px-4 py-3 shrink-0">
          <button
            onClick={() => setSidebarOpen((v) => !v)}
            className="rounded-md p-1.5 text-gray-500 hover:bg-gray-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
            aria-label={sidebarOpen ? "Close sidebar" : "Open sidebar"}
          >
            <svg className="h-5 w-5" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 6h16M4 12h16M4 18h16" />
            </svg>
          </button>
          <h1 className="text-sm font-semibold text-gray-800 flex-1">
            {activeConversation ? activeConversation.title : "domain-llm-assistant"}
          </h1>
          <button
            onClick={handleClear}
            disabled={messages.length === 0}
            className="rounded-md px-3 py-1.5 text-xs text-gray-500 border border-gray-200 hover:bg-gray-100 focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:opacity-40 disabled:cursor-not-allowed"
            aria-label="Clear current chat"
          >
            Clear chat
          </button>
        </header>

        {/* Content area */}
        <div className="flex flex-1 overflow-hidden">
          {/* Chat panel */}
          <main className="flex flex-1 flex-col min-w-0 overflow-hidden">
            {/* Messages */}
            <div
              className="flex-1 overflow-y-auto px-4 py-6 space-y-4"
              aria-live="polite"
              aria-label="Chat messages"
            >
              {messages.length === 0 && !loading && (
                <div className="flex flex-col items-center justify-center h-full text-center text-gray-400 select-none">
                  <svg
                    className="h-12 w-12 mb-3 opacity-30"
                    fill="none"
                    stroke="currentColor"
                    viewBox="0 0 24 24"
                    aria-hidden="true"
                  >
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeWidth={1.5}
                      d="M8 10h.01M12 10h.01M16 10h.01M9 16H5a2 2 0 01-2-2V6a2 2 0 012-2h14a2 2 0 012 2v8a2 2 0 01-2 2h-5l-5 5v-5z"
                    />
                  </svg>
                  <p className="text-sm font-medium">Start a conversation</p>
                  <p className="text-xs mt-1">Ask anything — your local model is ready.</p>
                </div>
              )}

              {messages.map((msg, i) => (
                <ChatMessage key={i} message={msg} />
              ))}

              {loading && (
                <div className="flex justify-start" aria-label="Assistant is thinking">
                  <div className="rounded-2xl rounded-bl-sm bg-white border border-gray-200 px-4 py-3 shadow-sm">
                    <span className="flex gap-1 items-center text-gray-400 text-xs">
                      <span className="animate-bounce" style={{ animationDelay: "0ms" }}>●</span>
                      <span className="animate-bounce" style={{ animationDelay: "150ms" }}>●</span>
                      <span className="animate-bounce" style={{ animationDelay: "300ms" }}>●</span>
                    </span>
                  </div>
                </div>
              )}

              {error && (
                <div
                  role="alert"
                  className="rounded-xl bg-red-50 border border-red-200 px-4 py-3 text-sm text-red-700"
                >
                  <strong>Error: </strong>{error}
                </div>
              )}

              {lastContext && lastContext.length > 0 && (
                <RetrievedContext chunks={lastContext} />
              )}

              <div ref={bottomRef} />
            </div>

            {/* Input */}
            <div className="border-t border-gray-200 bg-white px-4 py-3 shrink-0">
              <ChatInput
                value={input}
                onChange={setInput}
                onSubmit={handleSubmit}
                disabled={loading}
              />
            </div>
          </main>

          {/* Controls panel */}
          <aside className="hidden lg:flex flex-col w-72 shrink-0 border-l border-gray-200 bg-white p-4 overflow-y-auto">
            <ModelControls
              params={params}
              onChange={setParams}
              useRetrieval={useRetrieval}
              onToggleRetrieval={setUseRetrieval}
            />
          </aside>
        </div>
      </div>
    </div>
  );
}
