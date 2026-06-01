"use client";

import { Conversation } from "@/lib/types";

interface SidebarProps {
  conversations: Conversation[];
  activeId: string | null;
  onSelect: (id: string) => void;
  onNew: () => void;
  onDelete: (id: string) => void;
}

export default function Sidebar({
  conversations,
  activeId,
  onSelect,
  onNew,
  onDelete,
}: SidebarProps) {
  return (
    <aside className="flex flex-col w-64 shrink-0 border-r border-gray-200 bg-gray-50 h-full">
      <div className="p-4 border-b border-gray-200">
        <button
          onClick={onNew}
          className="w-full rounded-md bg-blue-600 px-3 py-2 text-sm font-medium text-white hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500"
          aria-label="Start a new conversation"
        >
          + New Chat
        </button>
      </div>

      <nav className="flex-1 overflow-y-auto p-2" aria-label="Saved conversations">
        {conversations.length === 0 && (
          <p className="px-2 py-4 text-xs text-gray-400 text-center">
            No saved conversations yet.
          </p>
        )}
        <ul className="space-y-1">
          {conversations.map((conv) => (
            <li key={conv.id}>
              <button
                onClick={() => onSelect(conv.id)}
                className={`group flex w-full items-center justify-between rounded-md px-3 py-2 text-left text-sm transition-colors ${
                  conv.id === activeId
                    ? "bg-blue-100 text-blue-800 font-medium"
                    : "text-gray-700 hover:bg-gray-200"
                }`}
                aria-current={conv.id === activeId ? "page" : undefined}
              >
                <span className="truncate flex-1">{conv.title}</span>
              <button
                  className="ml-2 hidden shrink-0 rounded text-gray-400 hover:text-red-500 group-hover:inline focus:outline-none focus:ring-2 focus:ring-red-400"
                  aria-label={`Delete conversation: ${conv.title}`}
                  onClick={(e) => {
                    e.stopPropagation();
                    onDelete(conv.id);
                  }}
                >
                  ✕
                </button>
              </button>
            </li>
          ))}
        </ul>
      </nav>
    </aside>
  );
}
