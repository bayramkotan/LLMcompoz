# Changelog

## 0.1.4

- Fixed: the Windows application could not install PyTorch, because the pip inside it did not find its own files. Every application is now checked for this before a release.
- Fixed: on Windows the Tokens page was a little wider than its place in the window. Tokens and Network are narrower.
- On Windows, an installation waits for a virus scanner that still holds its files.

## 0.1.3

- **A new look.** Deep and light grounds with real colour, cards, icons, and tokens in five colours so that neighbours can be told apart. Building, running and learning have a colour each. Eight themes, chosen from small pictures of themselves (bottom left, or View, Theme).
- **Fine-tune**: teach a model you made to answer questions, with a ready set or your own file; its loss, and the same question before and after, are shown as it learns. A downloaded Llama, Qwen or GPT-2 model can be taught with LoRA and is written back as a GGUF file that LM Studio, Ollama and llama.cpp open. On the command line: `llmcompoz tune`.
- A model that was taught to answer does so in the chat, in the server and, once exported, in other programs.
- **Pictures in the chat**: add, drop or paste one for models that see. Discover marks them and fetches the part they see with.
- **Applications that need no Python** for Windows, Linux and macOS (Apple silicon). They install PyTorch and llama.cpp into the program's own folder themselves. With a folder named `llmcompoz-data` beside it, everything stays there.
- Two new lessons: LoRA, and models that see pictures.
- Fixed: in Turkish, a download that lost its connection gave up at once in place of trying again.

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
