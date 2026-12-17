"""Documents of real English text with facts hidden in them, followed by questions.

    ... the file is read again . alice smith lives in paris . if the option ...
    question : where does alice smith live ? answer : paris .
    question : where does alice jones live ? answer : unknown .

The filler is documentation already installed on this machine (Python, Vim, Perl),
so nothing is downloaded. Build it once with `python lm_data.py`.
"""

import ast
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch

CORPUS = Path("data/filler.txt")

FIRST = """alice bob carol david emma frank grace henry irene jack karen leo maria nathan olivia peter
quinn rachel samuel tina ursula victor wendy xavier yvonne zachary aaron bella caleb diana edgar fiona
george hannah ivan julia kevin laura martin nora oscar paula ralph sofia thomas uma vincent willa adam
beth colin daisy ethan flora gavin helen isaac joan keith lucy miles naomi owen penny""".split()
LAST = """smith jones brown taylor wilson davies evans johnson roberts walker wright robinson thompson
hughes edwards hall green lewis wood harris clarke jackson turner hill cooper ward morris moore clark lee
king baker harrison morgan allen james scott phillips watson parker price bennett young griffiths mitchell
kelly cook carter richardson bailey collins bell shaw murphy miller cox marshall simpson anderson ellis
adams webb foster gray""".split()
CITY = """paris london tokyo berlin madrid rome vienna prague dublin oslo helsinki warsaw athens lisbon
cairo delhi seoul beijing sydney toronto chicago boston denver seattle lima bogota nairobi lagos dakar
hanoi manila jakarta""".split()
JOB = """doctor nurse teacher lawyer baker farmer pilot sailor painter singer actor writer plumber
electrician carpenter chef waiter judge dentist chemist botanist librarian gardener tailor butcher
fisherman miner jeweler barber florist cashier astronomer""".split()
THING = """dog cat horse rabbit parrot turtle goat sheep bicycle piano guitar violin telescope canoe
tractor motorcycle lantern accordion kite microscope trumpet wagon sailboat hamster donkey ferret camera
typewriter harp drum sledge caravan""".split()

# relation: (words after the name in a fact, question word, word after the name, values)
RELATIONS = [(("lives", "in"), "where", "live", CITY),
             (("works", "as"), "what", "do", JOB),
             (("owns", "a"), "what", "own", THING)]
FACT_LEN, QUESTION_LEN, ANSWER_AT = 6, 12, 10


def build_corpus():
    """Collect prose sentences from documentation files on this machine."""
    texts = []
    for f in Path("/usr/lib").glob("python3*/pydoc_data/topics.py"):
        tree = ast.parse(f.read_text())
        texts += [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    for root, pattern in (("/usr/share/vim", "*.txt"), ("/usr/share/perl", "*.pod"), ("/usr/share/perl", "*.pm")):
        texts += [f.read_text(errors="ignore") for f in sorted(Path(root).rglob(pattern)) if f.is_file()]
    seen, out = set(), []
    for text in texts:
        text = re.sub(r"[A-Z]<+([^<>]*)>+", r"\1", text)  # pod markup
        for para in re.split(r"\n\s*\n", text):
            for s in re.split(r"(?<=[.!?])\s+", " ".join(para.split())):
                words = re.findall(r"[a-z]+(?:'[a-z]+)?|[.,]", s.lower())
                plain = re.fullmatch(r"[A-Z][A-Za-z' ,\-()\"]+\.", s)
                key = " ".join(words)
                if plain and 6 <= len(words) <= 40 and key not in seen:
                    seen.add(key)
                    out.append(key)
    CORPUS.parent.mkdir(exist_ok=True)
    CORPUS.write_text("\n".join(out) + "\n")
    return out


class FactDocs:
    def __init__(self, context=768, n_questions=16, vocab_size=6000, held_out=0.2):
        sentences = [s.split() for s in CORPUS.read_text().splitlines()]
        template = {w for rel, q, verb, _ in RELATIONS for w in (*rel, q, verb)}
        special = ["<unk>", ".", "unknown", "question", "answer", ":", "?", "does"] + sorted(template)
        fixed = list(dict.fromkeys(special + FIRST + LAST + CITY + JOB + THING))
        common = [w for w, _ in Counter(w for s in sentences for w in s).most_common() if w not in set(fixed)]
        self.words = (fixed + common)[:vocab_size]
        self.ids = {w: i for i, w in enumerate(self.words)}
        self.context, self.n_questions = context, n_questions
        self.length = context + n_questions * QUESTION_LEN

        # Consecutive blocks of sentences: every 20th block is kept for evaluation.
        streams = {"train": [], "test": []}
        for i, s in enumerate(sentences):
            streams["test" if (i // 50) % 20 == 0 else "train"] += [self.ids.get(w, 0) for w in s]
        self.stream = {k: np.array(v, dtype=np.int64) for k, v in streams.items()}
        self.starts = {k: np.flatnonzero(v == self.ids["."])[:-1] + 1 for k, v in self.stream.items()}

        # Name combinations used for evaluation never appear in training.
        perm = np.random.default_rng(0).permutation(len(FIRST) * len(LAST))
        cut = int(len(perm) * held_out)
        self.names = {"test": perm[:cut], "train": perm[cut:]}
        self.allowed = {k: np.isin(np.arange(len(perm)), v) for k, v in self.names.items()}
        enc = lambda ws: np.array([self.ids[w] for w in ws])
        self.first, self.last = enc(FIRST), enc(LAST)
        self.rel = enc([w for r in RELATIONS for w in r[0]]).reshape(-1, 2)
        self.ask = enc([r[1] for r in RELATIONS])
        self.verb = enc([r[2] for r in RELATIONS])
        self.values = np.stack([enc(r[3]) for r in RELATIONS])

    def name(self, n):
        return self.first[n // len(LAST)], self.last[n % len(LAST)]

    def sample(self, n_facts, split, rng, context=None):
        """One document. Half the questions are answerable, a quarter ask about a
        recombined name, a quarter about a known person but an unstated relation.
        `context` is the number of words before the questions (default: the full length)."""
        q = self.n_questions
        half, quarter = q // 2, q // 4
        names = rng.choice(self.names[split], n_facts, replace=False)
        rel = rng.integers(len(RELATIONS), size=n_facts)
        value = self.values[rel, rng.integers(self.values.shape[1], size=n_facts)]
        dot = self.ids["."]
        first, last = self.name(names)
        facts = np.stack([first, last, self.rel[rel, 0], self.rel[rel, 1], value, np.full(n_facts, dot)], 1)

        room = (context or self.context) - n_facts * FACT_LEN
        stream, starts = self.stream[split], self.starts[split]
        s = starts[rng.integers(np.searchsorted(starts, len(stream) - room))]
        fill = stream[s : s + room]
        gaps = np.concatenate([[0], np.flatnonzero(fill == dot) + 1])
        where = np.repeat(np.sort(rng.choice(gaps, n_facts)), FACT_LEN)
        text = np.insert(fill, where, facts.ravel())
        is_fill = np.insert(np.ones(room, bool), where, False)

        order = rng.permutation(n_facts)
        grid = np.zeros((len(FIRST), len(LAST)), bool)
        grid[np.ix_(np.unique(names // len(LAST)), np.unique(names % len(LAST)))] = True
        grid = grid.ravel() & self.allowed[split]
        grid[names] = False
        mixed = rng.choice(np.flatnonzero(grid), quarter, replace=False)
        known, other = order[:half], order[half : half + quarter]
        q_name = np.concatenate([names[known], mixed, names[other]])
        q_rel = np.concatenate([rel[known], rng.choice(rel, quarter),
                                (rel[other] + rng.integers(1, len(RELATIONS), size=quarter)) % len(RELATIONS)])
        target = np.concatenate([value[known], np.full(q - half, self.ids["unknown"])])
        kind = np.repeat([0, 1, 2], [half, quarter, quarter])  # stored, mixed name, other relation
        mix = rng.permutation(q)
        q_name, q_rel, target, kind = q_name[mix], q_rel[mix], target[mix], kind[mix]
        w = lambda word: np.full(q, self.ids[word])
        first, last = self.name(q_name)
        questions = np.stack([w("question"), w(":"), self.ask[q_rel], w("does"), first, last, self.verb[q_rel],
                              w("?"), w("answer"), w(":"), target, w(".")], 1)
        return np.concatenate([text, questions.ravel()]), is_fill, kind

    def batch(self, size, n_facts, split, rng, device="cpu", context=None):
        tokens, fill, kind = (torch.from_numpy(np.stack(x)) for x in
                              zip(*(self.sample(n_facts, split, rng, context) for _ in range(size))))
        return tokens.to(device), fill.to(device), kind.to(device)

    def answer_positions(self, context=None):
        return (context or self.context) + ANSWER_AT + QUESTION_LEN * np.arange(self.n_questions)


if __name__ == "__main__":
    s = build_corpus()
    print(f"{len(s)} sentences, {sum(len(x.split()) for x in s)} words -> {CORPUS}")
    data = FactDocs()
    for k, v in data.stream.items():
        print(f"{k}: {len(v)} tokens, unknown words {np.mean(v == 0):.1%}")
    tokens, _, kind = data.sample(16, "train", np.random.default_rng(1))
    text = [data.words[t] for t in tokens]
    print(" ".join(text[:200]), "\n...\n" + " ".join(text[data.context:]))
    print("kinds:", kind)
