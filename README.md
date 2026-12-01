# basic-learn-embeddings

A small "hello world" project I built **to learn** how embeddings and vector databases work, using an example close to my day job: finding the right moment in a video archive by describing it in plain English.

It's deliberately tiny (one script, eight fake video clips) so every step is easy to see and change.

## Why

Media archives hold thousands of hours of video. Finding "the bit where the keeper saves the penalty" usually means relying on someone having typed the right keywords into the metadata. If they wrote *"goalkeeper dives and stops spot kick"*, a keyword search for "penalty save" may miss it.

**Semantic search** fixes that: it searches by *meaning*, not by exact words. Embeddings and vector databases are the building blocks behind it, and they're also at the core of RAG (retrieval-augmented generation) systems used with LLMs. I wanted a hands-on feel for them before using them in anything real.

## Key ideas

### Embeddings

An **embedding** turns a piece of text into a list of numbers (a **vector**). The model used here turns any sentence into 384 numbers.

The trick is that the model has been trained so that **sentences with similar meanings get similar numbers**. So:

- "Striker scores and team mates pile on"
- "players celebrating after scoring"

end up close together, even though they share almost no words. "Heavy rain over Westminster" ends up far away from both.

Think of each vector as a point on a map with 384 directions instead of 2. Similar meanings sit near each other on that map.

### Similarity

To compare two vectors we measure the angle between them (**cosine similarity**). The score runs roughly from 0 to 1 in practice: higher means "more similar in meaning". You'll see these scores in the output.

### Vector database

A **vector database** stores vectors and finds the nearest ones to a query very quickly, even across millions of items. Alongside each vector it keeps a **payload**: any extra data you want back. Here, that's the asset ID and timecodes, so a search result points to an exact spot in a video.

This project uses [Qdrant](https://qdrant.tech/) in local mode: it just saves to a folder (`./vector_db`), with no server to run.

## How it works

The script `test-embed.py` runs these steps:

1. **Load the model.** [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), a small (~90 MB) model that runs fine on a laptop CPU.
2. **Define some video segments.** Eight made-up clips, each with an `asset_id`, a timecode in/out, and a text description. In a real system the descriptions would be generated automatically, for example by a vision model (like Qwen3-VL) describing the pictures and Whisper transcribing the speech.
3. **Embed.** Turn every description into a vector.
4. **Store.** Save each vector plus its payload (asset ID, timecodes, description) in Qdrant.
5. **Search.** Turn the question into a vector *with the same model*, then ask Qdrant for the 3 closest vectors.
6. **Try your own.** The script then lets you type your own questions.

```
 description ──► model ──► vector ──┐
                                    ├──► Qdrant ──► nearest matches ──► asset_id + timecodes
 question ─────► model ──► vector ──┘
```

## Run it

Needs Python 3.9+.

### 1. Create a virtual environment (once)

A virtual environment is a private folder of Python packages just for this project, so nothing gets installed system-wide or clashes with other projects.

```bash
python3 -m venv .venv
```

### 2. Activate it (every new terminal)

macOS / Linux:

```bash
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Your prompt should now start with `(.venv)`.

### 3. Install the packages (once)

```bash
pip install -r requirements.txt
```

### 4. Run

```bash
python test-embed.py
```

The model downloads on the first run, after that it works offline.

When you're done, type `deactivate` to leave the virtual environment. The `.venv/` folder is in `.gitignore`, so it won't be committed.

## Example output

The built-in questions deliberately avoid the words in the best answer:

```
Q: "a package being delivered"
   <score>  MAM-1003  10:00:30:00 -> 10:00:41:15  Courier rings the doorbell and hands over a box
   ...
```

The top hit should be the courier clip, even though "package" and "delivered" never appear in its description.

## Things to try

- Ask your own questions, including vague ones ("something exciting at night").
- Add your own segments to the `segments` list.
- Swap in a different model and compare results (remember: descriptions and questions must use the same model).
- Add a filter, e.g. only search inside one `asset_id`.

## What's not here (yet)

- Real video: generating descriptions automatically from frames and audio.
- Scale: running Qdrant as a server with thousands of segments.
- Answering in sentences: feeding the matches to an LLM (that would make it a RAG system).
