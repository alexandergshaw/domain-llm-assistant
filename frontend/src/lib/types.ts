export interface Message {
  role: "user" | "assistant";
  content: string;
}

export interface Conversation {
  id: string;
  title: string;
  messages: Message[];
  createdAt: number;
}

export interface ModelParams {
  temperature: number;
  top_k: number;
  max_new_tokens: number;
}

export interface ChatRequest {
  message: string;
  history: Message[];
  use_retrieval: boolean;
  temperature: number;
  top_k: number;
  max_new_tokens: number;
}

export interface ChatResponse {
  response: string;
  retrieved_context: string[] | null;
}
