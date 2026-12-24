# LLMcompoz

Build a language model from nothing and see what every part does. Or download one that others have trained, chat with it, and turn your computer into a language model server.

![The first page](https://raw.githubusercontent.com/bayramkotan/LLMcompoz/main/docs/home.png)

## Install

**Without Python:** take the file for your system from the [latest release](https://github.com/bayramkotan/LLMcompoz/releases/latest): a portable `.exe`, an `.AppImage` or a zip for Macs with Apple silicon. They are not signed, so Windows and macOS ask before the first start.

**With Python:**

```bash
pipx install llmcompoz        # or: pip install llmcompoz, inside a virtual environment
llmcompoz                     # opens the window
```

Python 3.10 or newer on Linux, Windows or macOS. The first install is small. Two larger things are fetched only when you first need them, into the program's own folder:

| | needed for | size |
|---|---|---|
| PyTorch | building, training, X-ray | about 200 MB (processor) or 3 GB (NVIDIA) |
| llama.cpp | running downloaded models | 30 to 60 MB |

## Build your own

![The training page: loss falling, and what the model writes at each step](https://raw.githubusercontent.com/bayramkotan/LLMcompoz/main/docs/training.png)

1. **Text.** Start with one of five ready texts or give it your own.
2. **Tokens.** Watch byte-pair encoding learn the pieces, and replay it merge by merge.
3. **Network.** Set layers, heads, width and context. Take today's recipe (RoPE, RMSNorm, SwiGLU, grouped-query attention) or GPT-2's, or mix them. Click a part to read what it does.
4. **Training.** See the loss on text it was taught and text it was never shown, and read what the model writes as it learns. The smallest story model takes a minute or two on a laptop processor.
5. **Write.** Every token is a tile. Click one to see what could have stood in its place.
6. **Fine-tune.** Teach it to answer questions, and see the same question answered before and after. A downloaded model can be taught your own way with LoRA and is written back as GGUF.

Everything is plain, readable PyTorch written for this program: the tokenizer, the transformer, the training loop and the sampler. A finished model can be exported as a GGUF file that LM Studio, Ollama and llama.cpp open.

![X-ray of a downloaded model: what each layer would write next](https://raw.githubusercontent.com/bayramkotan/LLMcompoz/main/docs/xray.png)

![Fine-tuning: the same questions before and after](https://raw.githubusercontent.com/bayramkotan/LLMcompoz/main/docs/tune.png)

**X-ray** opens a model up: attention head by head, the logit lens layer by layer, the surprise at each token. It works on your own models and on downloaded Llama, Qwen2, Qwen3 and GPT-2 files.

## Run ready-made ones

- **Discover** searches Hugging Face and says which files fit your computer. It can look inside a model without downloading it.
- **Chat** runs entirely on your computer and keeps the conversations there. Models that see take pictures too.
- **Library** also finds the models LM Studio, Jan and the Hugging Face tools have already downloaded.
- **Server** speaks OpenAI's protocol at `http://localhost:1234/v1`:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:1234/v1", api_key="anything")
print(client.chat.completions.create(model="qwen3-0-6b-q4-k-m",
      messages=[{"role": "user", "content": "Hello"}]).choices[0].message.content)
```

## Learn

The Academy has 19 lessons, from "what does a language model do" to quantization, LoRA and the logit lens. Each comes in a plain and an in-depth version, with a small thing to try, the lines of this program that do it, and the original papers. The **Side by side** page sets a downloaded model's layers next to the network you are building.

## Without the window

```bash
llmcompoz train stories-en --steps 300        # or a text file of your own
llmcompoz generate compoz/my-model "One day"
llmcompoz tune compoz/my-model                 # teach it to answer; or give a .jsonl of your own
llmcompoz export compoz/my-model -o my-model.gguf
llmcompoz search qwen3
llmcompoz pull unsloth/Qwen3-0.6B-GGUF
llmcompoz chat qwen3-0-6b-q4-k-m
llmcompoz serve --port 1234
llmcompoz learn attention
```

## Good to know

- The interface is in Turkish and English and follows your system; change it in Tools, Settings. There are eight themes.
- The server answers only to your own computer unless you open it to the network. Set a key when you do.
- Models trained here are small and raw. They continue a text; on the Fine-tune page they learn to answer simple questions.
- Nothing is sent anywhere, except requests to Hugging Face, GitHub, PyTorch and PyPI for downloads and the version check, which can be turned off.

MIT licence. Typefaces: Archivo and JetBrains Mono (SIL Open Font License), included under changed names.
