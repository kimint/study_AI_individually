# A memory AI with a 2D plane for each feature

[한국어](README.md) | **English**

A project where I tested an idea that came to me while studying on my own.

> Instead of adding to and subtracting from weights like a neural network, what if **each feature had its own 2D plane, and learning meant moving closer to the right answer and away from the wrong one**?
> And if a new feature simply **got a new plane**, could the model avoid forgetting what it learned before?

![Learned planes and the matrix of one object](docs/viewer.en.png)

A question ("What color is it?") selects a plane, the object becomes a point on that plane (orange), and the nearest value (yellow) is the answer.

## Results at a glance

The MNIST row uses a public dataset (3 seeds); the others are on synthetic data that I generated (5 seeds).

| Question | Result |
|---|---|
| Does it remember old features after learning new ones? | **96.7%** after learning 5 features one by one, against 61.4% for an ordinary neural network trained the same way |
| Does it recognize questions it never learned? | It answered "I don't know" 100% of the time |
| Is a single 2D plane enough? | **No.** With 8 values, 1 plane gives 54%; it takes 4 planes to reach 95% |
| Can an object be stored as a matrix? | With 4 planes, 40 numbers are enough to read feature values with 94% accuracy (the original has 64) |
| Does consulting a related feature help? | Clearly only when the features were learned separately (39% → 53% when the feature is faint) |
| Does it avoid forgetting on real data? | **75.0%** after learning MNIST digits one after another, against 19.8% for an ordinary neural network. But without projection it is 83.8%, so reducing to 2D costs a lot |
| Can a relation become a new plane? | The 8 frequent combinations became a concept plane. Accuracy is similar to the relation matrix, and 41% of exceptions are recognized |

## What I learned, and limitations

- **Not forgetting comes from separate storage for each feature, not from 2D.** Separate linear classifiers for each feature also forgot nothing and were more accurate (about 100%). The advantage of 2D planes is that you can see what was learned.
- **Consulting a relation hurts if the plane has already learned it.** The same evidence is counted twice.
- When features are mixed nonlinearly in the input, accuracy is 80.9%, far below a neural network that learns everything at once (99.4%).
- With 16 planes the coordinates take 160 numbers, more than the original. About 4 planes is a good choice for saving space.
- The row for a new feature stays empty until the object is seen again.
- The question vectors are far apart, which makes this an easy setting. Choosing the plane may be harder with real sentences.
- The neural network was scored only among the values of the feature being asked about, which favors the neural network.
- **On real images (MNIST, dSprites), reducing to 2D loses a lot.** Not forgetting held, but accuracy is much lower than without projection (section 6).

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
    python experiment_concepts.py   # results_concepts.json
    python benchmarks.py download   # get the public datasets (data/)
    python benchmarks.py            # results_benchmarks.json
    python visualize.py             # viewer.html

Tested with Python 3.14 on WSL Ubuntu. It runs on the CPU if there is no GPU.
To use `viewer.html`, download it and open it in a browser. The button at the top right switches it to English.

## Files

- `plane_memory.py` the plane model
- `object_memory.py` a memory that stores one matrix per object
- `relations.py` finds related features and consults them when the answer is unclear
- `concepts.py` when a relation is found, creates a new plane (concept plane) from the combinations that often occur
- `world.py` synthetic data
- `benchmarks.py` experiments on public datasets (dSprites, Split MNIST)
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

## 5. Turning a relation into a new 2D plane (`concepts.py`, `experiment_concepts.py`)

The relation matrix in section 4 is a table, not a plane. So when two related features are found, a new plane is created whose values are **combinations that often occur together** (for example, yellow+sour).
Only combinations that occur at least twice as often as they would if all combinations were equally likely are chosen, and the plane is built from the stored objects' positions on the two planes alone (no originals needed).
Objects far from every concept point are treated as "exceptions" and the plane is not consulted for them. The comparison uses the same world, seeds, and objects as section 4.

| How it learned | Test condition | Never consults | Relation matrix (section 4) | Concept plane |
|---|---|---|---|---|
| Features learned separately | Normal | 94.5% | 96.6% | 96.4% |
| | Twice the noise | 87.5% | 91.0% | 90.3% |
| | Feature asked about is faint | 38.6% | 52.6% | 51.2% |
| Learned from related data from the start | Normal | 92.4% | 91.4% | 92.1% |
| | Twice the noise | 90.2% | 90.1% | 90.1% |
| | Feature asked about is faint | 77.2% | 79.2% | 77.7% |

- Exactly 8 concepts (the real number of paired combinations) were created every time, and no plane was ever made for unrelated features.
- The new row of stored objects (which concept it is) could be filled without the originals. For objects that follow the pairing, 99.5% were filled correctly.
- 41% of exceptions that break the pairing were recognized as exceptions (11% with 50% paired, 52% with 95% paired). 2.8% of objects that follow the pairing were wrongly flagged.
- Exceptions lost a little less (95% paired, faint: never consults 39.3%, relation matrix 33.4%, concept plane 36.7%).
- But the stronger the relation, the lower the overall accuracy compared with the relation matrix (95% paired, faint: 57.9% against 52.6%).
  This seems to be because a faint feature moves the object away from the concept points so it is treated as an exception more often, and because the concept plane also looks at the faint feature's position.

Conclusion: turning the relation into a plane gave accuracy similar to the relation matrix. What it adds is that **the new concept becomes a plane you can see, and exceptions are partly recognized**.
I also tried merging two planes into one with point-line duality (the intersection of the dual lines), but different combinations landed on the same point, and intersections flew far away when the two lines were nearly parallel, so I did not use it
(with 4 values, combinations read correctly: 89% reading separately, 63% with the dual).

## 6. Public datasets (`benchmarks.py`, average of 3 seeds)

Get the data with `python benchmarks.py download` (dSprites 19MB, MNIST 11MB, not included in the repository). Every number is the average accuracy over all tasks learned so far, measured after the last task.

| Method | dSprites (4 features) | Split MNIST, task-incremental | Split MNIST, class-incremental |
|---|---|---|---|
| 1 plane | 23.6% | 96.4% | 34.8% |
| 4 planes | 36.7% | 96.4% | 70.1% |
| 16 planes | 39.0% | 96.4% | 75.0% |
| All dimensions, no projection | 63.5% | 96.4% | 83.8% |
| Ordinary neural network (one by one) | 42.6% | 72.0% | 19.8% |
| Linear classifier per feature (task) | 66.0% | 98.6% | - |
| Ordinary neural network (all at once, upper bound) | 72.8% | 99.4% | 97.0% |
| Random guess | 18.8% | 50% | 10% |

- **dSprites**: images of white shapes. The model learned shape (3), scale (6), horizontal position (8 bins), and vertical position (8 bins) one after another. Rotation is not asked about; it only varies within the images.
- **Split MNIST, task-incremental**: five tasks (0/1, 2/3, …), each with its own question. Each task has only 2 values, so the number of planes makes no difference.
- **Split MNIST, class-incremental**: one question, "Which digit is it?". Each new digit adds a value to the same plane, and the answer can be any digit learned so far.

What I learned:

- **Not forgetting held on real data too.** In the class-incremental setting, where old data is never seen again, the ordinary neural network collapsed to 19.8% (a well-known effect), while 16 planes kept 75.0%.
- **But the loss from reducing to 2D is much larger than on synthetic data.** Answering with the nearest value's average image, without projection, gives 83.8% (MNIST) and 63.5% (dSprites); reducing to planes drops this to 75.0% and 39.0%.
  Unlike the synthetic data, the average images of different values in real images look alike, so the projection that fits value points to fixed positions seems to amplify noise a lot.
- **Features that are not linearly related to the pixels, like shape, are barely learned.** Right after learning only dSprites shape, accuracy was 38.3% with 16 planes and 42.3% without projection, close to a random guess (33.3%). An ordinary neural network on the same data reached 56.5%.
- With a question per task (task-incremental), planes are far better than a neural network learning one task at a time (96.4% against 72.0%), but below a linear classifier per task (98.6%).
