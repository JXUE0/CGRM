# With and without the backpacks

`run.py` asks one model the same 78 questions twice: alone, and with the CGRM backpack that fits each question. It works with Gemini, with the models of Ollama on your computer, with the ones that OpenCode reaches, and with any OpenAI-style server, such as the ones of Atomic Chat and LM Studio.

## Run it

On Windows, take the `cloud-benchmark-windows` file from the last run of the [Cloud benchmark workflow](../../.github/workflows/cloud-benchmark.yml), unpack it and open `START.bat`. It has Python and the six programs inside and installs nothing.

Anywhere else you need Python 3.10 or later and Rust:

```bash
python benchmarks/cloud/source/build_programs.py
python benchmarks/cloud/run.py
```

It asks what it needs. The same thing without questions:

```bash
python benchmarks/cloud/run.py --provider ollama --model qwen3:8b --yes
python benchmarks/cloud/run.py --provider gemini --model gemini-3.8-flash --limit 8 --yes
```

The Gemini key goes in `GEMINI_API_KEY`, in `benchmarks/cloud/gemini-key.txt` (git ignores it), or is pasted when the program asks. It travels only in the header of each call. It is taken out of everything that is written, and the ZIP with the results is not made if a file holds it.

## What it asks

There are 13 questions for each backpack: 12 hard ones and an easy one that needs no backpack.

| Backpack | Examples |
| :--- | :--- |
| CGRM | A weighted fit and its error, Welch's test, an integral of Planck's law, 32-bit operations |
| CGRM-Canvas | Readings with error bars: draw them, fit them and give one number |
| CGRM-Logic | Who lies, how many orders are possible, the shortest route, a loop in a list of dependencies |
| CGRM-Audio | The level of a mix, a false frequency after sampling, the length of a score |
| CGRM-3D | The volume and center of mass of a part with holes, the mass of an assembly |
| CGRM-Inverse | An angle, a distance or an area in a picture |

`source/` holds the text of every question and works out its answer in plain Python, without the engines. `source/check_programs.py` then asks each engine and compares, so each answer comes from two calculations made apart.

## What keeps it fair

- Both sides get the same question, the same settings and up to 16,384 tokens per question, or 4,096 when it answers without thinking. What the model thinks counts, and so does every call of a question.
- With the backpack, the model reads the instructions that the program itself gives to agents, and can send it 5 requests. A refused request counts as one.
- `grade.py` reads both sides from the line `ANSWER:` and doesn't know which one it reads. Drawings are compared with the data: every reading, error bar and curve has to be where it belongs.
- An answer that ran out of tokens is **cut off**, a failed call is an **error** and an answer with no result is **unreadable**. They are listed apart. When there are any, the summary also gives the count of only the questions that were answered on both sides.
- A model of your own computer answers without thinking, on both sides, because a small one can think until its tokens run out and say nothing. Before the first question, the test asks it something small and looks at whether it stopped for real. If it goes on, the test tries two other ways to ask for it, and then stops and says what to change. Each side can then write up to 4,096 tokens per question. The results say how the thinking was turned off and never mix with those of a model that thinks. `--think` lets it think. Gemini thinks at its medium level on every side.
- If a server cuts a reply before the limit of the test, or has no room for the conversation, the fault is of its settings: the question is not counted and is asked again on the next start.
- A model that can't see is asked about pictures only with the backpack. Those questions stay out of the comparison.
- The side that goes first changes, and the backpacks take turns, so a run that stops early is still balanced.
- With `--code` there is a third side: Gemini alone with its own Python tool. It answers a fair question, whether a backpack gives more than the tool that the model already has.

## What it costs

Before the first call, the program shows the likely cost and the highest possible one, and asks for a limit. No call is made that could go over it. After 6 questions it stops, says what they cost and what the rest would cost at that rate, and asks again. A call that got lost is counted in full, because nobody knows whether it was charged.

`run.py --estimate` shows the cost for each known model without a key. Prices are in `prices.json`, with the day on which they were read. If a model is not there, give its price with `--price IN OUT`, in dollars per million tokens.

A Gemini key of the free tier costs nothing, but [Google may use what it is sent](https://ai.google.dev/gemini-api/terms), and people may read it. The free tier also has a daily limit. When it is reached, the run stops, and starting it again another day goes on from there.

## Limits of each way

- **Ollama** runs with a memory of 32,768 tokens, a temperature of 0 and a fixed seed. On a small graphics card that memory can make a model slow.
- **Atomic Chat, LM Studio and others** decide the memory and the temperature of the model themselves. Give it at least 16,000 tokens of memory. Models of the cloud that Atomic Chat also lists are left out, because they can cost money. If it is not enough, the run says so and stops.
- **OpenCode** is a program for agents, and here all its tools are denied. It adds a few lines of its own on both sides and version 2 doesn't take a limit of tokens for each question. A reply over the limit is counted as cut off. Compare its results only with others of OpenCode.
- Several free models of OpenCode keep or use what they are asked. Its [page of models](https://opencode.ai/docs/zen/) says which.

## The results

`results/<date>-<model>/` has `answers.jsonl` (every word of both sides, with each request and its result), the drawings, `run.json` (the settings and the SHA-256 of each program), `summary.md` and `summary.json`. The ZIP beside it holds all of them.

When you publish totals, publish that ZIP too.

## Check the test itself

```bash
python benchmarks/cloud/source/make_questions.py --check   # the questions are the ones that source/ gives
python benchmarks/cloud/source/check_programs.py           # the engines agree with the answers
python benchmarks/cloud/rehearse.py                        # a whole run with a made-up model, with no key and no cost
```
