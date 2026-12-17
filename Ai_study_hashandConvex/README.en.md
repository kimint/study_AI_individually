# A fixed-size memory that knows what it never stored, using hash signatures

[한국어](README.md) | **English**

In a language model, the memory that attention needs keeps growing with the length of the text.
Compressing the text into a **matrix of fixed size** keeps the memory constant, but the model then tends to make up plausible answers about things the text never said.

> If we **bind a short hash signature to each key** when storing it, can we later check whether that key was ever stored?

    write :  W += k vᵀ          (stores the value)
             S += k s(k)ᵀ       (stores the hash signature s(k) under the same key)
    read  :  qᵀW                (value)
             <qᵀS, s(q)>        (large if the signature matches, near 0 if never stored)

The signature score is used twice: to choose **which memory to read**, and to decide **whether to say the answer is unknown**.

## Results at a glance

A small language model (4 layers, width 256) read facts hidden among real English sentences and then answered questions about them.
Results are for 96 facts, averaged over 3 seeds.

| Method | Answers stored facts correctly | Makes up an answer (question mixes two people's names) | Memory size (number of floats) |
|---|---|---|---|
| Ordinary attention (softmax) | 100.0% | 0.1% | 1,966,080 (grows with text length) |
| Everything in one matrix (single) | 95.1% | 18.4% | 122,880 |
| MERLIN-style score (merlin) | 96.7% | 16.7% | 126,720 |
| MERLIN-style score also passed to the next layer (merlin_sig) | 96.5% | 15.1% | 126,720 |
| **Hash signature (hash)** | **98.1%** | **5.5%** | 122,880 |

With 1/16 of the memory of ordinary attention, it made up answers less often than the other methods of similar size.

## What I learned, and limitations

- **Most of the benefit comes from choosing which memory to read.** Using the score only for that choice (`hash_route`) gave a similar made-up rate of 4.9%.
  Only passing the score to the next layer without choosing (`hash_signal`) was unstable, and correct answers fell to 73.4% ± 16.0.
- **It does not beat ordinary attention.** It trades a little accuracy for much less memory.
- Next-word loss on ordinary text is 4.72, worse than ordinary attention (4.53), and it varies a lot between seeds (± 0.10).
- The gap shrinks when the network that builds the keys is stronger. In a simple recall task with 512 stored pairs, hash scored 90.3% against 58.6% for single with a linear encoder,
  but with an MLP encoder single was slightly ahead, 97.6% against 96.7%. In both cases hash was better than single at telling stored keys from absent ones (AUC).
- The questions and facts follow fixed sentence templates, and the model is small. I have not tested larger models or real questions.
- `merlin` takes only the scoring formula from the paper and puts it on top of plain linear attention. **It is not a reproduction of the paper**, so these numbers should not be read as the paper's performance.

Full tables: [recall task](results/summary.txt), [language model](results_lm/summary.txt), [ablation](results_lm_ablation/summary.txt)

## Reference

- Hwang et al., [Multi-State Linear Attention with Generalized Second-Order Routing](https://arxiv.org/abs/2610.37645) (MERLIN, 2026): the scoring method used for comparison

## How to run

    cd Ai_study_hashandConvex
    python -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

    python lm_data.py      # build the text (once; the tests need it too)
    python -m pytest
    python train.py        # recall task     -> results/
    python train_lm.py     # language model  -> results_lm/
    python train_lm.py --methods hash_route hash_signal --out results_lm_ablation

Run with Python 3.14 on WSL Ubuntu with an RTX 4070.

`lm_data.py` collects sentences from the Python, Vim, and Perl documentation installed on Linux. The sources have different licenses, so the collected text (`data/filler.txt`) is not included in this repository.
The text depends on the installed documentation versions, so your numbers may differ slightly. The trained models (`.pt`) are also left out because of their size.

## Files

- `hash_memory.py` the 8 memory methods and the recall model
- `task.py`, `train.py` the recall task and its training
- `lm_model.py` a small language model that uses these memories instead of attention
- `lm_data.py`, `train_lm.py` builds text with hidden facts, and trains on it
- `test_hash_memory.py`, `test_lm.py` tests

## How this was made

The idea and direction are my own. I had help from an AI coding tool with the implementation and experiments.
