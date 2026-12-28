<div align="center">
  <img src="core/static/owl1.png" alt="Athena owl logo" width="112">
  <h1>Athena</h1>
  <p><strong>A local, evidence-grounded assistant for private files, documents and code.</strong></p>
</div>

Athena is a local AI assistant built with FastAPI, Ollama and a
custom browser interface. It can discuss ordinary questions, find and read
documents on the computer, extract text from document images, run controlled
public research, and show the processing route used for each answer.

Current release: **0.1.0-beta**. See the [changelog](CHANGELOG.md).

## Why Athena?

Most AI assistants are designed around cloud chat. Athena is for work that
begins on your own computer.

- **Work with private local files** using local model inference and keeping everything private rather than
  sending the document to a hosted AI service.
- **Trace answers back to evidence** instead of accepting unsupported
  summaries.
- **Read difficult documents**, including PDFs, Office files, scans and images
  through OCR.
- **Combine local documents with current public research** while keeping local
  and public evidence distinguishable.
- **See how a request is handled** through Athena's visible routing and
  capability pipeline.
- **Keep conversations and model inference local** while retaining optional
  web research when current information is required.
- **Talk to it** and hear the answer, with speech handled on this computer.
- **Inspect and modify everything** because the project is fully open source.

Athena is particularly useful for students, developers, researchers and anyone
working with documents they would prefer not to upload to a cloud chatbot.

## What works

- Persistent local conversations with bounded history and older-message summaries
- Exact and meaning-based document search
- PDF, Word, PowerPoint, Excel, source-code, text and image extraction
- OCR for scans and images embedded in documents when Tesseract is installed
- Evidence IDs and grounding checks for file and web answers
- Current weather, market-price and exchange-rate lookups through keyless APIs
- General web research with visible sources
- Image understanding through a multimodal Ollama model
- General code generation and Python execution
- Fast, Balanced and Max response modes, and an experimental Ultra mode
- Focuses that tell Athena what kind of task a message is
- Find: searching your folders and images for a file by what is in it
- Voice questions and spoken answers
- Approval before running generated code that does more than compute
- A benchmark that tunes Athena's resource use to the machine
- Stop, redo, editing the last message, history deletion/undo, export to
  Markdown or PDF, token accounting and a live pipeline trace

## How it works

```mermaid
flowchart TD
    U[User message] --> R[Understand and route]
    R -->|ordinary conversation| C[Direct response]
    R -->|capability needed| P[Plan one step]
    P --> X[Execute a deterministic capability]
    X -->|more work needed| P
    X --> G[Compose from evidence]
    C --> A[Answer]
    G --> V[Verify claims against evidence]
    V --> A
```

Deterministic services gather facts and perform actions. The model is used for
interpretation, planning and explanation. See [Architecture](docs/architecture.md)
for the complete runtime flow.

## Modes

| Mode | Models | Intended use |
| --- | --- | --- |
| Fast | `qwen3:8b`, with `gemma3:4b` for images | Lowest latency and VRAM use |
| Balanced | `gemma3:12b` | Default balance of quality and waiting time |
| Max | `gemma3:12b` plus computation and self-checking | Important answers where quality matters more than speed |

Only the models needed by the selected mode are kept resident. Model names can
be overridden in `.env`.

### Focuses

A mode decides which model answers. A focus says what the message is about, so
Athena skips the guess and uses only the tools that fit. Pick one beside the
mode, or start a single message with its command.

| Focus | Command | What it does |
| --- | --- | --- |
| General | | Athena decides what each message needs (the default) |
| Files | `/files` | Read, compare and describe your files |
| Files: all | `/fileall` | One answer across up to 15 matching files, such as a total of receipts |
| Code | `/code` | Write and run programs, and show their real output |
| Web search | `/web` | Current information from the web, with sources |
| Live data | `/live` | Time, weather, share prices and exchange rates |
| Writing | `/write` | Writing and conversation, with no lookups |
| Find a file | `/find` | Offers its best match and asks if it is the one |
| Find all | `/findall` | Lists every match, or every copy of the open file |

### Find

"Find the file with my fees data" searches Documents, Desktop, Downloads,
Pictures and OneDrive, or the folders you choose. It looks at file names, then
the text inside documents, then images, and keeps going until something matches
or everything has been checked. It shows why a file matched and asks whether it
is the right one: "no" carries on, "stop" ends the search. Find always uses the
small model (`gemma3:4b`), whatever mode is selected.

What Find reads is remembered, so a later search does not read it again. On
Windows that cache is encrypted with your login (DPAPI). On other systems it is
kept in memory only.

### Voice

The speaker button reads answers aloud using the voices installed on the
computer. The microphone button records a question and transcribes it with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) on the CPU; the text
appears in the message box for you to check before sending. No audio leaves the
machine.

Microphone input is optional. To install it, with `.venv` active:

```powershell
pip install -r requirements-voice.txt
pip install --no-deps faster-whisper==1.2.1
```

The Whisper model (about 0.5 GB for `small`) downloads the first time you use
the microphone.

### Benchmark

**Run benchmark** in the Limits panel finds the lowest CPU threads, GPU layers,
cores and RAM at which each mode still runs within 5% of full speed, so the rest
stays free for other programs. Nothing changes until you press **Apply**. It
takes about 15 minutes for Fast, Balanced and Max, and every run is logged under
`workspace/benchmark_runs/`.

### Ultra mode (experimental)

Ultra mode removes the hand-built router and planner. Instead it splits the
work between two models of very different sizes:

1. **A gatherer** (`gpt-oss:20b` in Ollama) is given Athena's capabilities as
   native tools. It decides on its own whether the question needs your files,
   the web or live data, and runs as many steps as it needs, or none.
2. **A writer** (Qwen3-235B-A22B, a 235-billion-parameter mixture-of-experts
   model) reads what was gathered and writes the answer. If something
   essential is missing, it writes the gatherer an instruction describing
   exactly what it needs. The gatherer goes back out and the writer tries
   again, up to `ATHENA_ULTRA_MORE_ROUNDS` times.

The writer is far larger than the RAM in a typical PC. llama.cpp
memory-maps the model, so expert weights are paged in from the SSD as each
token needs them. Only one model is loaded at a time: the gatherer is
unloaded before the writer's server starts, and the server stops once the
answer is written. Every answer still goes through the same deterministic
grounding checks as the other modes.

**It is slow.** On 16 GB RAM, an 8 GB RTX 4060 and an NVMe SSD, expect roughly
an hour or more per answer. The interface shows load, prefill and per-token
progress, and Stop interrupts the writer mid-answer. Code generation and
execution tools are not given to the gatherer, because generated code is not
sandboxed.

Setup:

1. `ollama pull gpt-oss:20b`
2. Download a Windows CUDA build of llama.cpp (`llama-server.exe`) from
   [its releases](https://github.com/ggml-org/llama.cpp/releases).
3. Download the Qwen3-235B-A22B `Q4_K_M` GGUF shards (about 142 GB) to an SSD.
4. In `.env`, set `ATHENA_ULTRA_SERVER_EXE` and `ATHENA_ULTRA_MODEL_PATH` (the
   first shard). Ultra then appears in the mode picker.

`tests/ultra_benchmark.py` runs the same questions through Balanced and Ultra
and writes a comparison table to `workspace/ultra_benchmark.md`.

### Resource limits

The **Limits** button in the header caps how much of the machine Athena's
models may use. Caps are saved to `workspace/resource_limits.json` and apply
the next time a model loads.

The panel reads the CPU, RAM and every GPU automatically on Windows, Linux and
macOS. It uses `nvidia-smi` for NVIDIA cards, the display-adapter registry on
Windows, `/sys/class/drm` and `lspci` on Linux, and `system_profiler` and
`sysctl` on macOS. Apple Silicon and integrated graphics are shown as shared
memory. On a Mac, the GPU's figure is the share of unified memory macOS lets
the GPU use.

| Cap | Ultra writer (llama.cpp) | Ollama models |
| --- | --- | --- |
| GPU memory | `--fit` with a margin that leaves the rest of the free VRAM unused | `num_gpu`, the number of layers kept in VRAM |
| CPU threads | `-t` / `-tb` | `num_thread` |
| CPU cores | `-Cr` / `-Crb`, pinning to the first N logical cores | not supported |
| RAM | a hard Windows working-set cap on the server process, applied straight away if it is running | not supported: weights need their full size in RAM and VRAM |
| Low priority | `--prio -1` | not supported |

How the writer divides work between the GPU and the CPU depends on the phase:

- **Writing**, one token at a time: each processor computes with the weights
  in its own memory. Attention and shared tensors run on the GPU from VRAM.
  The experts run on the CPU from RAM, memory-mapped from the SSD. Only the
  small activations between layers cross PCIe. For a single token, the CPU
  reading its own RAM is faster than copying the same weights to the GPU.
- **Reading the prompt and evidence**, thousands of tokens per batch:
  llama.cpp streams CPU-side expert weights to the GPU and computes them
  there. One copy then serves the whole batch.

Both are llama.cpp's defaults and always the faster choice, so they are not
settings. Each setting in the panel has an "i" button that explains it.
Ollama models split by layer. Flags that the installed llama.cpp
build does not support are skipped and listed in the panel.

Lower caps make answers slower. In particular, a RAM cap forces more of the
model to be re-read from the SSD.

## Requirements

- Windows 10 or 11 (the primary tested platform)
- Python 3.11 or newer; developed and tested on Python 3.15. On 3.15, `brotli`
  (pulled in by web search) has no prebuilt Windows wheel yet, so pip compiles
  it: install the Visual Studio Build Tools with "Desktop development with
  C++" first, or use Python 3.14.
- [Ollama](https://ollama.com/) running locally
- Approximately 8 GB VRAM for the supplied model configuration; Balanced and
  Max may partially offload `gemma3:12b` to system memory on an 8 GB GPU
- Tesseract OCR is optional but strongly recommended for scans

## Installation

### One command

Clone the repository, then from PowerShell in its folder:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

It checks Python and Ollama (offering to install Ollama with winget if it is
missing), creates `.venv`, installs the packages, creates `.env`, pulls the
models every mode uses and checks the GPU. Already-done steps are skipped, so
it is safe to run again. Options: `-Minimal` pulls only Balanced's model,
`-Ultra` adds Ultra's gatherer model and lists Ultra's manual downloads, and
`-DryRun` shows what would be done without changing anything.

### By hand

Clone the repository, then from PowerShell:

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Install the default model:

```powershell
ollama pull gemma3:12b
```

To use every mode and meaning-based document search, also install:

```powershell
ollama pull qwen3:8b
ollama pull gemma3:4b
ollama pull nomic-embed-text
```

Start Athena:

```powershell
python main.py
```

Athena binds to `127.0.0.1:8000` and opens the browser automatically. Press
Ctrl+C in the terminal to stop the server and unload its Ollama models.

### Optional OCR

Install Tesseract and either add it to `PATH` or set `TESSERACT_CMD` in `.env`:

```dotenv
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
```

Without Tesseract, normal document text still works, but scans and text inside
images may not be readable.

## Configuration

Copy `.env.example` to `.env`. Available settings:

| Variable | Default | Purpose |
| --- | --- | --- |
| `ATHENA_HOST` | `127.0.0.1` | Local server interface |
| `ATHENA_PORT` | `8000` | Local server port |
| `ATHENA_DATA_DIR` | repository directory | Conversations and generated workspace |
| `ATHENA_BALANCED_MODEL` | `gemma3:12b` | Balanced/Max model |
| `ATHENA_FAST_MODEL` | `qwen3:8b` | Fast text model |
| `ATHENA_FAST_VISION_MODEL` | `gemma3:4b` | Fast image model |
| `ATHENA_EMBED_MODEL` | `nomic-embed-text` | Semantic-search embedding model |
| `ATHENA_FIND_MODEL` | the Fast image model | Model Find uses |
| `ATHENA_WHISPER_MODEL` | `small` | Speech-to-text model |
| `ATHENA_WHISPER_DEVICE` | `cpu` | Where speech-to-text runs |
| `ATHENA_ALLOW_NETWORK` | unset | Set to `1` to listen on an address other than this computer |
| `ATHENA_MAX_FILE_SIZE` | `10485760` | Maximum readable file size in bytes |
| `TESSERACT_CMD` | auto-detected | Full OCR executable path |
| `ATHENA_ULTRA_MODEL_PATH` | unset | First GGUF shard of Ultra mode's writer; Ultra is hidden while unset |
| `ATHENA_ULTRA_SERVER_EXE` | `llama-server` | llama.cpp server executable |
| `ATHENA_ULTRA_GATHER_MODEL` | `gpt-oss:20b` | Ultra mode's tool-calling gatherer |
| `ATHENA_ULTRA_SERVER_ARGS` | see `.env.example` | GPU offload, context and batch flags for llama.cpp |
| `ATHENA_ULTRA_MORE_ROUNDS` | `2` | Times the writer may send the gatherer back for more |

Keep `ATHENA_HOST=127.0.0.1`. Athena has no authentication and is not designed
to be exposed to a LAN or the public internet, so it refuses to start on any
other address unless `ATHENA_ALLOW_NETWORK=1` is set.

## Privacy and safety boundaries

- Document extraction, conversation storage and model inference are local.
- Weather, finance and web-research capabilities make public internet requests.
  Athena does not yet provide a hard network-off Private Mode.
- Conversations are plain JSON files under `conversations/` by default. They
  are ignored by Git but are not encrypted.
- Common credentials and private-key files are refused by the filesystem reader.
- Text read by Find is cached encrypted (Windows) and the meaning-based search
  index is kept in memory only.
- Speech is transcribed and read aloud on this computer.
- Athena's static prompts and architecture are public repository content and may
  be explained by the model. Private conversation state, document text,
  credentials and dynamically assembled evidence remain private runtime data.
- Generated Python runs in a subprocess with a timeout. **It is not sandboxed**
  and can access files and the network with the current user's permissions.
  Athena runs it straight away only if you asked for code to be run or it is
  plain computation; otherwise it shows the code and waits for your approval.
  Environment variables that look like secrets are not passed to it.
- Athena is not legal, medical, financial or compliance advice and should not
  be used to make unattended high-stakes decisions.

Read [SECURITY.md](SECURITY.md) before using Athena with sensitive material.

## Testing

Install development dependencies:

```powershell
pip install -r requirements-dev.txt
```

Run the deterministic suite (no Ollama or internet required):

```powershell
python tests/test_regressions.py
```

Run real-model quality checks manually before a release:

```powershell
python tests/eval_quality.py
python tests/deep_test.py
```

The real-model tests are slow and some cases require internet access. They test
answer properties rather than exact wording because local model output varies.

## Project layout

```text
core/       routing, planning, orchestration, prompts and web interface
models/     Ollama model adapter and token accounting
services/   filesystem, search, OCR, web, live data, code, speech, benchmark and
            conversation services
tests/      deterministic regressions and optional real-model evaluations
workspace/  generated scripts and semantic index (ignored by Git)
```

## Contributing

Bug reports should include the exact conversation that failed, the selected
mode, capabilities shown in the pipeline, and sanitized logs. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE) © 2026 Parth Singhal.
