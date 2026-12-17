# A memory AI with a 2D plane for each feature

[한국어](README.md) | **English**

A project where I tested an idea that came to me while studying on my own.

> Instead of adding to and subtracting from weights like a neural network, what if **each feature had its own 2D plane, and learning meant moving closer to the right answer and away from the wrong one**?
> And if a new feature simply **got a new plane**, could the model avoid forgetting what it learned before?

![Learned planes and the matrix of one object](docs/viewer.png)

*The screen is in Korean. The planes are, from left to right, color, shape, size, material, and taste. The table below them is the matrix of object 1.*

A question ("What color is it?") selects a plane, the object becomes a point on that plane (orange), and the nearest value (노랑, yellow) is the answer.

## Results at a glance

All results are on synthetic data that I generated, averaged over 5 seeds.

| Question | Result |
|---|---|
| Does it remember old features after learning new ones? | **96.7%** after learning 5 features one by one, against 61.4% for an ordinary neural network trained the same way |
| Does it recognize questions it never learned? | It answered "I don't know" 100% of the time |
| Is a single 2D plane enough? | **No.** With 8 values, 1 plane gives 54%; it takes 4 planes to reach 95% |
| Can an object be stored as a matrix? | With 4 planes, 40 numbers are enough to read feature values with 94% accuracy (the original has 64) |
| Does consulting a related feature help? | Clearly only when the features were learned separately (39% → 53% when the feature is faint) |

## What I learned, and limitations

- **Not forgetting comes from separate storage for each feature, not from 2D.** Separate linear classifiers for each feature also forgot nothing and were more accurate (about 100%). The advantage of 2D planes is that you can see what was learned.
- **Consulting a relation hurts if the plane has already learned it.** The same evidence is counted twice.
- When features are mixed nonlinearly in the input, accuracy is 80.9%, far below a neural network that learns everything at once (99.4%).
- With 16 planes the coordinates take 160 numbers, more than the original. About 4 planes is a good choice for saving space.
- The row for a new feature stays empty until the object is seen again.
- The question vectors are far apart, which makes this an easy setting. Choosing the plane may be harder with real sentences.
- The neural network was scored only among the values of the feature being asked about, which favors the neural network.
- **I have not tested this on real data yet.**

## Related work

This project does not propose a new method. It shares its principles with the work below.

- Learning Vector Quantization (Kohonen): learning by pulling the right point closer and pushing the wrong one away
- Growing Neural Gas (Fritzke, 1995): adding new points when needed
- Prototypical Networks (Snell et al., 2017): classifying by the nearest prototype
- Error-Correcting Output Codes (Dietterich & Bakiri, 1995): giving each value a code with several digits (similar to using several planes)

## How to run

    cd Ai_study_2Dplanes
    python -m venv venv
    source venv/bin/activate        # Windows PowerShell: venv\Scripts\Activate.ps1
    pip install -r requirements.txt

    python -m pytest
    python experiment.py            # results.json
    python experiment_objects.py    # results_objects.json
    python experiment_layout.py     # results_layout.json
    python experiment_relations.py  # results_relations.json
    python visualize.py             # viewer.html

Tested with Python 3.14 on WSL Ubuntu. It runs on the CPU if there is no GPU.
To use `viewer.html`, download it and open it in a browser.

## Files

- `plane_memory.py` the plane model
- `object_memory.py` a memory that stores one matrix per object
- `relations.py` finds related features and consults them when the answer is unclear
- `world.py` synthetic data
- `viewer.html` an interactive view of the planes (`visualize.py` builds it from `viewer_template.html`)

## How this was made

The idea and direction are my own. I had help from an AI coding tool (Claude Code) with the implementation and experiments.

---

# Experiments in detail

## 1. The plane model (`experiment.py`, average of 5 seeds, synthetic data)

| Condition | 2D planes | All dimensions, no projection | Linear classifier per feature | Ordinary neural network |
|---|---|---|---|---|
| 5 features learned one by one | 96.7% | 99.7% | 100.0% | 61.4% (100% if learned all at once) |
| Input with features mixed nonlinearly | 80.9% | 90.9% | 98.1% | 46.1% (99.4% if learned all at once) |

| Values per feature | 1 plane | 4 planes | 16 planes | All dimensions |
|---|---|---|---|---|
| 4 | 98.0% | 99.6% | 99.7% | 99.7% |
| 8 | 54.4% | 94.5% | 97.0% | 97.9% |
| 16 | 19.3% | 68.3% | 88.8% | 96.0% |
| 32 | 7.0% | 24.7% | 58.0% | 91.5% |

- It answered "I don't know" to 100% of the questions it never learned, and wrongly rejected 0% of those it had learned.
- Accuracy on a new value added to a learned plane: 29.9% with 1 example, 79.1% with 5, 94.0% with 20.
  After adding 20 examples, accuracy on the old values went from 99.8% to 97.1%.

## 2. One matrix per object (`experiment_objects.py`)

The original vector is discarded. For each object, the memory keeps its coordinates (x, y) on each plane and the index of the nearest value point (a pointer).
5 features, 8 values per feature, 1000 objects.

| | 1 plane | 4 planes | 16 planes |
|---|---|---|---|
| Reading feature values from the matrix alone | 53.2% | 94.0% | 96.5% |
| Finding an object seen again among 1000: coordinates | 99.5% | 100.0% | 100.0% |
| Finding an object seen again among 1000: pointers | 43.8% | 84.4% | 89.8% |
| Numbers per object: coordinates / pointers (original: 64) | 10 / 5 | 40 / 5 | 160 / 5 |

## 3. Keeping value points in fixed positions (`experiment_layout.py`)

Objects are stored, then all 5 features learn new values. Are the stored **coordinates** still useful?
Rearranged = the earlier method (`layout="circle"`), fixed = the current method (`layout="fixed"`).

| Number of values | Planes | Reading values: rearranged | Reading values: fixed | Finding objects: rearranged | Finding objects: fixed |
|---|---|---|---|---|---|
| 7 -> 8 | 1 | 62.1 -> 44.3% | 61.8 -> 57.7% | 99.7 -> 63.8% | 99.6 -> 94.7% |
| 7 -> 8 | 4 | 93.9 -> 26.3% | 95.8 -> 95.8% | 100 -> 2.4% | 100 -> 99.9% |
| 7 -> 8 | 16 | 96.4 -> 5.6% | 97.6 -> 97.6% | 100 -> 0.0% | 100 -> 100.0% |
| 4 -> 8 | 1 | 94.6 -> 22.0% | 94.0 -> 70.1% | 97.2 -> 0.3% | 97.1 -> 53.0% |
| 4 -> 8 | 4 | 98.7 -> 14.7% | 97.7 -> 97.7% | 98.7 -> 0.3% | 98.2 -> 94.4% |
| 4 -> 8 | 16 | 98.7 -> 1.0% | 98.5 -> 98.5% | 98.9 -> 0.0% | 98.7 -> 96.5% |

With a single plane, accuracy drops even with fixed positions, because new values squeeze in between the old ones.

## 4. Relation features (`relations.py`, `experiment_relations.py`)

By counting the pointers of stored objects, the model finds pairs of features that vary together and builds a new relation matrix (values of A x values of B).
When it is less than 90% sure from one plane alone, it uses this matrix to consult the other feature. Finding relations needs no correct answers.
5 features, 8 values, 4 planes. The table shows accuracy on feature 0, which is paired with feature 1 80% of the time.

| How it learned | Test condition | Never consults | Consults when unsure | Consults after checking |
|---|---|---|---|---|
| Features learned separately | Normal | 94.5% | 96.6% | 96.6% |
| | Twice the noise | 87.5% | 91.0% | 91.0% |
| | Feature asked about is faint | 38.6% | 52.6% | 52.6% |
| Learned from related data from the start | Normal | 92.4% | 91.4% | 92.3% |
| | Twice the noise | 90.2% | 90.1% | 90.2% |
| | Feature asked about is faint | 77.2% | 79.2% | 77.5% |

- It always found the relation when at least 50% of objects were paired. At 20%, with features learned separately, it found it in only 1 of 5 runs. It never created a relation between unrelated features.
- Exceptions that break the pairing get worse (learned separately, faint: 38.2% -> 34.3%).
- A plane that learned from related data has already absorbed the relation, so consulting it again counts the same evidence twice.
  The model therefore checks on 500 objects with known answers whether the relation helps, and turns it off if not (`Relations.check`).
- With features learned separately and 50% paired, this check wrongly turned off a useful relation in 1 of 5 runs.
