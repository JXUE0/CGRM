# Does the library of laws help a small model?

`run.mjs` asks a local model the same questions with and without the [library of laws](../../LAWS.md). Both sides have the same instructions, engine and tries. With the library, the instructions also have what `cgrm::guide::laws_for` finds for the question: at most three laws.

```bash
node worker/build.mjs
node benchmarks/laws/run.mjs --url http://127.0.0.1:8080/v1 --groups library,fresh --out answers.jsonl
```

The server has to be compatible with OpenAI's. A question has 3 tries, and CGRM's errors go back to the model. `make_questions.py` calculates the right answers in plain Python, without CGRM, and an answer is right within 1 % (2 % for a line).

## Results

Right answers, each model with its weights cut to 4 bits (Q4_K_M), on January 1, 2027:

| Questions | | Qwen2.5 Coder 7B | | Qwen3.5 4B | |
| :--- | ---: | ---: | ---: | ---: | ---: |
| | | without | with | without | with |
| `library`: about a law that it has | 42 | 16 | **29** | 20 | **31** |
| `second`: the same, in other words | 20 | 14 | **18** | 14 | **15** |
| `fresh`: written after the last change to the calls | 16 | 10 | **13** | 11 | **13** |
| **Total** | **78** | **40** | **60** | **45** | **59** |
| `outside` and `near`: about a law that it lacks | 20 | 8 | 8 | 11 | 9 |

- **It helps with the laws that it has.** In the questions that it was never adjusted to (`fresh`) the gain is smaller than in those that showed its faults (`library`).
- **It doesn't help with a law that it lacks, and it can mislead.** With only the kinetic energy of a body that moves, both models used it for a ball that also rolls. CGRM can't see that, because the units are right. A condition in the description prevents some of these, and more laws prevent more.
- **What is left is the model's:** it changes the result of `law()` afterwards, types a wrong unit, or repeats a refused call.
- These are few questions, and one run of each. A difference of one or two is not a result.

## Which field comes next

The group `next` asks 49 questions of fields that the library lacks, without it. Each model got 17 right. The worst were atoms and nuclei (0 of 8 between both), space (1 of 6), fluids and heat (2 of 8 each).
