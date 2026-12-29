# Changelog

All notable changes to Athena are documented here.

## Unreleased

### Added

- Ultra mode: a gatherer model collects evidence and a 235B model served by
  llama.cpp writes the answer
- Focuses (Files, Files: all, Code, Web search, Live data, Writing, Find, Find
  all), chosen from a picker or with a slash command
- Find: searches folders, documents and images, with an encrypted cache of what
  it has read
- Voice input with local Whisper, and answers read aloud
- Editing the last message
- Resource limits panel and a benchmark that tunes them

### Security

- Generated code that does more than compute needs approval before it runs
- Listening beyond this computer requires `ATHENA_ALLOW_NETWORK=1`
- The meaning-based search index is kept in memory only
- Secrets are removed from the environment of scripts Athena runs
- Closed ways round the computation check that let code run without approval:
  modules carried by allowed modules, lookups by text, frame objects, encoding
  declarations, byte order marks and local files shadowing library modules

## 0.1.0-beta - 2026-08-25

Initial public learning-project release.

### Included

- Local Ollama chat with Fast, Balanced and Max modes
- Persistent conversation history, summarization, stop and redo
- File search, document extraction, OCR and semantic document search
- Evidence-grounded file, system, code and web answers
- Keyless weather, finance and exchange-rate lookups
- General web research with source display
- Image understanding and generated-code execution
- Live processing pipeline, token accounting and responsive browser UI
- Deterministic regression suite and real-model evaluation scripts

### Known limitations

- Web research quality depends on public search results and site availability
- Generated Python is not sandboxed
- Conversations are local but unencrypted
- No enforced network-off mode or folder allowlist yet
- Small local models can still misunderstand or answer incorrectly
