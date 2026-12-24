# Changelog

## 0.1.2

Written again from the beginning. The window of 0.1.1 did not open when installed from PyPI; this one is opened from the finished package before every release.

- **Build your own model**: text, tokens, network, training and writing as five stages with a live picture of each. BPE learned step by step and replayed with a slider, a network diagram whose parts can be clicked, exact parameter counts, two recipes (today's: RoPE, RMSNorm, SwiGLU, shared keys; and GPT-2's), training that can be stopped, saved and continued.
- **X-ray**: who looks at whom in every head, what each layer would write if it were the last, surprise at each token, neighbours in the token table. Works on your own models and on downloaded Llama, Qwen2, Qwen3 and GPT-2 files, which are poured into the same transformer.
- **Run ready-made models**: search Hugging Face, see what fits this computer, look inside a file without downloading it, download with resume and checksum, and chat with saved conversations. llama.cpp is fetched for you.
- **OpenAI-compatible server** for chat, completions and embeddings, with streaming, API key, network access and loading by name. Your own models answer there too.
- **Export** a model you trained as a GGUF file that LM Studio, Ollama and llama.cpp open.
- **Side by side**: a downloaded model's layers next to your own network, and a button that builds a small network by its recipe.
- **Academy**: 17 lessons in two depths, with something to try, the lines of this program that do it, and the original papers.
- The command line does the same things: `train`, `generate`, `chat`, `search`, `pull`, `serve`, `export`, `models`, `learn`.
- Turkish and English, four appearances, four text sizes.
- PyTorch is no longer installed with the package. It goes into the program's own folder when it is first needed.
- A project keeps its tokenizer with its weights. Checkpoints made by 0.1.1 cannot be opened.

## 0.1.1

Seven screens and the GGUF header reader.

## 0.1.0

First version.
