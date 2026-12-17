# study_AI_individually

[한국어](README.md) | **English**

A repository where I study AI on my own, building small versions of my ideas and testing them.
I record what did not work and the limitations, not only the good results.

| Project | Question | Conclusion |
|---|---|---|
| [Ai_study_hashandConvex](Ai_study_hashandConvex/README.en.md) | If a fixed-size memory also stores a hash signature, can a model say "I don't know" instead of making up facts? | With 1/16 of the memory of ordinary attention, it made up answers 5.5% of the time, less than other methods of similar size (15–18%). It is slightly less accurate than ordinary attention. |
| [Ai_study_2Dplanes](Ai_study_2Dplanes/README.en.md) | What if each feature had its own 2D plane, and learning meant moving closer to right answers and away from wrong ones? | It forgets almost nothing when it learns new features. However, that comes from separating the storage, not from 2D, and features with many values need several planes. It did not forget on MNIST either (75.0% against 19.8% for an ordinary neural network), but reducing to 2D cost a lot. |
