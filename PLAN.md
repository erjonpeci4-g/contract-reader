# Contract Reader

**For:** small law firms that can't upload private contracts to ChatGPT.
**Goal:** drop in a folder of contracts and get the risky clauses, dates and penalties, each linked to its exact page. Everything stays on one laptop.

## The two numbers that matter

1. **Speed:** time to read the same contracts with the standard way (Hugging Face, one by one) and with my engine, same model, same laptop. Ollama is timed too, because it is what people would really use.
2. **Accuracy:** clauses found and clauses wrongly reported, against the lawyers' own markings in CUAD (510 contracts, CC BY 4.0).

A speed-up only counts if accuracy stays the same.

## Steps

1. **Engine** (working)
   - [x] Qwen3 written in PyTorch, checked against Hugging Face
   - [x] Many requests at once (continuous batching)
   - [x] GPU memory cut into blocks, pausing requests when it is full (paged KV cache)
   - [x] A section is read once, however many questions are asked about it (prefix caching)
   - [x] Guessing ahead from the contract's own text (speculative decoding)
   - [x] Real Qwen3-1.7B weights, with the same checks
   - [x] Guessing ahead measured on real answers
   - [ ] Smaller weights (quantization), if accuracy holds
2. **Reading contracts**
   - [x] PDF to text, keeping the page and position of every sentence
   - [x] Split into sections and ask about each clause type
   - [x] Answers are sentence numbers, so every quote is the contract's own text
3. **Measuring**
   - [x] Choose about 10 clause types a small firm cares about, such as end date, automatic renewal, liability cap, penalties and governing law
   - [x] Tune on some contracts, score once on others that were never used
   - [x] Speed test on real contracts, Ollama included
4. **App**
   - [x] Drop in a folder, see each contract's risks, click one to open the page with the words marked
   - [x] Its own design (`app.py`, port 8014)
   - [x] Runs for anyone with `python start.py`: the training comes as a 33 MB add-on to the original Qwen3-1.7B, scored the same
5. **Portfolio:** write-up, demo and CV line, only with results that were measured

## Results so far

Dry run on an RTX 4050 Laptop (6 GB), 2026-12-16: Qwen3-1.7B's exact shape with random weights, 32 questions over four 1,000-token sections, 48-token answers (`bench/dry_run.py`, one run).

| | Seconds | Speed-up |
|---|---|---|
| Hugging Face, one by one | 82.6 | 1x |
| Hugging Face, 8 at a time | 109.4 | 0.8x |
| Engine, 8 at a time, no shared reading | 27.3 | 3.0x |
| Engine, 8 at a time, shared reading | 16.2 | 5.1x |
| Engine, 32 at a time, shared reading | 11.6 | 7.1x |

Hugging Face in batches used 5.7 of the card's 6 GB, so it was probably slowed by running out of memory. Don't quote that row. These are not final numbers: real contracts, real weights and the Ollama comparison come next.

### Real model, real contracts (2026-12-16)

Same model (Qwen3-1.7B), same 869 questions about 3 real contracts, same laptop, one run each (`bench/real.py`).

| | 790 yes/no questions | 79 copied sentences | Total |
|---|---|---|---|
| Hugging Face, one by one | 141.4 s | 178.2 s | 319.6 s |
| Engine, no guessing ahead | 23.0 s | 25.2 s | 48.2 s |
| Engine | 23.1 s | 17.0 s | **40.1 s (8.0x)** |

Against Ollama (2026-12-20, `python -m bench.real ollama`): Ollama 0.40.22 with its own `qwen3:1.7b`, which is compressed to 4 bits (1.4 GB), so it has less to read per word than the engine's 16-bit weights. The same prompts as raw text, 8 sent at a time, greedy. Middle of 3 runs each, taken one after the other:

| | 790 yes/no questions | 79 copied sentences | Total |
|---|---|---|---|
| Ollama | 25.3 s | 48.7 s (4,477 words out, 92 a second) | 74.0 s |
| Engine | 23.7 s | 18.0 s (3,719 words out, 207 a second) | **41.7 s (1.8x)** |

- Yes/no questions are almost all reading, and Ollama also reuses what it has read, so they come out about even. Writing is where the engine wins: guessing ahead from the contract's own text, and many answers at once.
- The 4-bit model writes slightly different answers (longer here), so per-second speed is the fairer number for copying: 2.2x.

- In 32-bit precision the engine's scores match Hugging Face to 0.0001. In the 16-bit precision used here, close calls can round differently, so some longer answers differ by a word.
- 99.9% of the lawyers' 13,753 markings were found in the PDF text.

Accuracy before training, on the 40 dev contracts (cut-offs were chosen on these same contracts, so these are flattering):

| | Found | Right when shown | F1 |
|---|---|---|---|
| Ask for sentence numbers, then double-check | 59% | 75% | 0.66 |
| Score every sentence and copy one out | 61% | 69% | 0.65 |

The second way did better at picking sentences on its own but not overall, so the next step was training (LoRA) on 341 other contracts. Companies that appear in dev or test were left out of training. The 100 test contracts have not been used.

### After training (2026-12-16)

LoRA on 341 contracts: 895 steps, 70 minutes on the same laptop. Both models were then scored in exactly the same way on the 40 dev contracts (190 clauses marked by lawyers): judge every section, then give the sentence numbers in the two likeliest ones.

| | Found | Right when shown | F1 |
|---|---|---|---|
| Before training, "Yes" is likelier than "No" | 71% | 56% | 0.63 |
| Before training, cut-offs chosen on the other dev contracts | 67% | 71% | 0.69 |
| After training, "Yes" is likelier than "No" | 88% | 89% | **0.89** |
| After training, cut-offs chosen on the other dev contracts | 86% | 90% | 0.88 |

Fixed before the test run: the trained model uses no tuned cut-offs (they don't help), the untrained one gets its tuned ones (they do).

Checks:
- Near-copies: no test contract shares more than half of its 12-word runs with a training contract (4 share more than 20%). Two of the 40 dev contracts do share more than half.
- The trained model shows 1.2 sentences per clause on average, and 94% of that text is inside the lawyers' marking. Before training: 3.3 sentences and 61%.
- All 4 governing-law misses checked pointed at a governing-law or similar clause elsewhere in the same file. The app should list every place found, not only the surest.

### Final score on the 100 test contracts (2026-12-16, used once)

1,641 pages, 481 clauses marked by lawyers, settings fixed beforehand. 95% ranges come from resampling whole contracts.

| | Found | Right when shown | F1 |
|---|---|---|---|
| Before training (with tuned cut-offs) | 69% | 69% | 0.69 (0.66 to 0.72) |
| After training | **88%** (85 to 91) | **87%** (84 to 90) | **0.88** (0.85 to 0.90) |

- Without the 4 test contracts that share more than 20% of their wording with a training contract: still 0.88.
- Strongest: governing law 0.98, transfer needs consent 0.96. Weakest: non-compete 0.61, notice to stop renewal 0.69, exclusivity 0.70.
- 737 s for all 100 contracts, about 7 s each.
- The app also lists other places, when the model is surer about them (score of 2 or more): 27 of 38 such extra places were right on dev.
- The trained model now ships as a 33 MB add-on (`train/extract.py`: the top 16 directions of each layer's change, which is what LoRA trains). Rebuilt on the original weights with `train/merge.py`, it scored exactly the same on dev: 168 of 190 found, 21 false alarms.
- The six example contracts were picked from the test set because everything in them came out right. Say so wherever they are shown.
