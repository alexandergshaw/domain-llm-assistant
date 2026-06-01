# domain-llm-assistant

A local-first chat interface for your custom domain language model.

The assistant pairs a **FastAPI** backend (Python) with a **Next.js** frontend. All inference runs on your machine — no cloud API calls, no data leaving your computer.

---

## Architecture

```
backend/
  app/
    main.py           – FastAPI app, /chat and /health endpoints
    model_service.py  – PyTorch model loader & text generation
    retrieval.py      – BM25 keyword search over local .txt files
    schemas.py        – Pydantic request/response models
  knowledge_base/     – Drop .txt files here for retrieval
  requirements.txt

frontend/
  src/
    app/              – Next.js App Router pages
    components/       – Reusable UI components
    lib/              – API client and TypeScript types
  package.json
```

---

## Running the Backend

### 1. Install dependencies

```bash
cd backend
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set environment variables

Create a `.env` file in `backend/` (or export variables in your shell):

```env
MODEL_CHECKPOINT_PATH=/path/to/checkpoint.pt
TOKENIZER_PATH=/path/to/tokenizer.json
MODEL_CONFIG_PATH=/path/to/model_config.yaml
```

| Variable | Description |
|---|---|
| `MODEL_CHECKPOINT_PATH` | Path to the `.pt` PyTorch checkpoint produced by `domain-llm-core` |
| `TOKENIZER_PATH` | Path to `tokenizer.json` (HuggingFace tokenizers format) |
| `MODEL_CONFIG_PATH` | Path to the YAML config describing the model architecture |

### 3. Start the server

```bash
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`. Visit `/docs` for the interactive Swagger UI.

---

## Running the Frontend

### 1. Install dependencies

```bash
cd frontend
npm install
```

### 2. Configure the API URL (optional)

Copy the example env file:

```bash
cp .env.local.example .env.local
```

Edit `.env.local` if your backend runs on a different host or port:

```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

### 3. Start the dev server

```bash
cd frontend
npm run dev
```

Open `http://localhost:3000` in your browser.

---

## Adding Documents to the Knowledge Base

Drop plain-text (`.txt`) files into `backend/knowledge_base/`. The retrieval system uses a BM25-style algorithm to find the most relevant passages and includes them as context when answering questions.

```bash
cp my_domain_notes.txt backend/knowledge_base/
```

No restart needed — files are read on each request.

---

## Connecting a Trained Model

### Model config YAML

The model architecture is described by a YAML file. Example:

```yaml
vocab_size: 8000
d_model: 512
n_layers: 6
n_heads: 8
ffn_dim: 2048
max_seq_len: 1024
dropout: 0.0
```

### Checkpoint format

The `.pt` file may be either:

- A raw `state_dict` (the output of `model.state_dict()`)
- A dict with a `"model"` key: `{"model": state_dict, "epoch": ..., ...}`

Both formats are detected automatically.

### Tokenizer

The tokenizer must be in the HuggingFace `tokenizers` library format (`tokenizer.json`).  
If you trained with `domain-llm-core`, the tokenizer file is saved automatically.

---

## UI Features

- **Sidebar** – saved conversations persist in `localStorage`
- **New / Delete** conversations
- **Clear chat** button
- **Retrieval toggle** – enable/disable BM25 document search
- **Model controls** – temperature, top-k, and max new tokens sliders
- **Retrieved context panel** – shows which documents informed the response
- **Markdown rendering** – assistant replies support headings, code blocks, tables, etc.
- **Responsive layout** – sidebar collapses on small screens

---

## API Reference

### `POST /chat`

Request body:

```json
{
  "message": "What is the training objective?",
  "history": [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi! How can I help?"}
  ],
  "use_retrieval": true,
  "temperature": 0.8,
  "top_k": 50,
  "max_new_tokens": 256
}
```

Response:

```json
{
  "response": "The training objective is …",
  "retrieved_context": ["…passage from knowledge_base…"]
}
```

### `GET /health`

```json
{"status": "ok", "model_loaded": true}
```
