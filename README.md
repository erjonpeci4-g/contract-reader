# Contract Reader

Finds the risky clauses in a contract (who can leave, liability caps, penalties, non-competes and more) and shows each one marked on its page. It runs on your own laptop, so private contracts never leave it.

It is a small open model, Qwen3-1.7B, that I trained on contracts marked by lawyers, served by an inference engine I wrote in PyTorch.

## Results

Scored once on 100 contracts that were never used for training or tuning (CUAD, 481 clauses marked by lawyers):

| | Clauses found | Right when shown |
|---|---|---|
| Qwen3-1.7B before training | 69% | 69% |
| After my training | 88% | 87% |
| With the second look below | **88%** | **88%** |

**The second look.** The model often pointed at the renewal and missed the notice period when the two were in different sentences. Now, if the notice it found doesn't say how long it is, each sentence that could is asked about on its own.

| Renewal and notice period apart | Before | After |
|---|---|---|
| Test contracts, both found | 1 of 5 | **3 of 5** |
| 24 practice cases I rewrote to split them | 5 | **21** |

Five contracts is a small sample. I noticed the weakness on these same test contracts, but chose the fix and its limits only on practice contracts.

Speed on the same laptop (RTX 4050, 6 GB), same 869 questions about 3 real contracts:

| | Time |
|---|---|
| Hugging Face, one question at a time | 319.6 s |
| Ollama (`qwen3:1.7b`, 4-bit) | 74.0 s |
| My engine | **41.7 s** |

## How it works

- **Reading:** the PDF is turned into numbered sentences, keeping the page and position of each, then split into sections.
- **Asking:** every section is asked about every clause type. The model answers with sentence numbers, never its own words, so every quote is the contract's own text.
- **Checking the notice:** `reader/notice.py` picks the sentences that give a length of time near a renewal, and the model judges each one alone.
- **Training:** LoRA on 341 contracts (70 minutes on the laptop). Companies in the test contracts were left out.
- **Engine:** many questions at once, GPU memory in blocks, each section read once however many questions are asked about it, and guessing ahead from the contract's own text when copying.
- **Download size:** the training ships as a 33 MB add-on that is added to the original Qwen3-1.7B on first start. On the 40 development contracts it scores exactly the same as the full trained model.

## Run it

You need an NVIDIA graphics card with at least 6 GB of memory and Python 3.11 or newer.

```
python start.py
```

The first start installs the packages (about 3 GB), downloads Qwen3-1.7B from Hugging Face (4.1 GB) and adds the add-on. Keep 15 GB free. After that it opens in a few seconds at http://127.0.0.1:8014.

Six example contracts are included. They were picked because the model got everything in them right, so they show it at its best: the scores above are the honest average.

## Credits

- Model: [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) by the Qwen team, Apache 2.0.
- Contracts: [CUAD v1](https://www.atticusprojectai.org/cuad) by The Atticus Project, CC BY 4.0.
