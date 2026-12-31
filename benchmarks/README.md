# Benchmarks

`compare.py` asks the same model the same 48 questions twice: once alone and once with CGRM.

To compare a model with and without each of the six backpacks, with Gemini, Ollama or OpenCode, see [`cloud/`](cloud/README.md).

## Run it

You need Python 3.10 or later, this package installed (`pip install -e .`), and a model behind any OpenAI-compatible server.

A model on your computer:

```bash
python benchmarks/compare.py --url http://localhost:1337/v1/chat/completions --model qwen3.5-9b-generic-gpu
```

A model from a provider, with its key in `CGRM_BENCH_KEY`:

```bash
export CGRM_BENCH_KEY=...
python benchmarks/compare.py --url https://api.example.com/v1/chat/completions --model provider/model-name
```

Add `--every 8` for a quick try with 6 questions. A full run makes 48 calls for the model alone and from 48 to 144 with CGRM, which may retry twice per question. Each side can write up to 4,000 tokens per question (`--max-tokens`), so the most a full run can write is 384,000 tokens.

## What it asks

| Kind | Questions | Example |
| :--- | ---: | :--- |
| Long sums | 8 | Several operations in one expression |
| Cancellation | 8 | Two huge numbers that nearly cancel |
| Growth | 8 | Interest over many periods |
| Units | 8 | Kinetic energy with the speed in km/h |
| Limits | 8 | Is this product greater than that number? They are close |
| Claims | 8 | Is this answer right? Yes or no |

`questions.py` builds them from a fixed seed, so every model gets the same ones. It also works out the right answers, without using CGRM.

## How it grades

- Both sides have the same tokens per question, retries included, and the same settings.
- `grading.py` reads both sides. It accepts fractions, repeating decimals, scientific notation and numbers inside LaTeX. An answer is right when it is within one part in 100,000 of the exact value.
- An answer that ran out of tokens is **cut off**, a server failure is an **error** and an answer with no result is **unreadable**. None of the three is counted as wrong.
- Every reply goes to `benchmarks/results/`, one line per question, with the grade and the value that was read. Anyone can check them.

When you publish totals, publish that file too, and say which model, which commit and how many questions.

## The older scripts

`benchmark_stress.py` and `benchmark_opencode_models.py` produced the first 20 runs. Don't compare new results with theirs:

- They read the last number in the reply, so `-27/7` was read as `7`.
- The model alone had 450 tokens in the Qwen runs. With CGRM it had 600 per try, and up to three tries.
- They didn't save the replies, so the grades can't be checked.
