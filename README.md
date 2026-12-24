# LLM From Scratch

A character-level GPT Transformer model built in PyTorch, with a training pipeline and a FastAPI inference service.

## Project Structure

```text
.
├── config/
│   └── settings.py          # Hyperparameters and device configuration
├── data/
│   └── input.txt            # Training text corpus (gitignored)
├── src/
│   ├── apps/
│   │   └── api.py           # FastAPI inference server
│   ├── core/
│   │   ├── engine.py        # Causal Transformer architecture (CustomGPTModel)
│   │   └── providers.py     # Training pipeline (consider renaming to train.py)
│   └── services/
│       └── tokenizer.py     # CharacterTokenizer and TextDataset (renamed from embeddings.py)
├── tests/                   # Unit and integration tests
├── weights/
│   └── custom_gpt_model.pt  # Trained model checkpoint (gitignored)
├── .env.example             # Environment variable template
├── .gitignore
└── requirements.txt         # Python dependencies
```

## Setup

1. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**
   ```bash
   cp .env.example .env
   ```

## Training the Model

Place your training corpus at `data/input.txt`, then run:

```bash
python -m src.core.providers
```

This saves the trained checkpoint and vocabulary to `weights/custom_gpt_model.pt` and prints a 200-token sample.

## Running the API

```bash
uvicorn src.apps.api:app --reload
```

Interactive docs are available at `http://127.0.0.1:8000/docs`.

## Endpoints

### `GET /health`
Returns service status, active device, and whether the model checkpoint is loaded.

### `POST /generate`
Generates text auto-regressively from a seed prompt.

**Request body:**
```json
{
  "prompt": "Once upon a time",
  "max_tokens": 100
}
```
(`max_tokens` must be between `1` and `500`.)

**Response:**
```json
{
  "prompt": "Once upon a time",
  "generated_text": "...",
  "total_tokens": 116
}
```

## Running Tests

```bash
pytest
```