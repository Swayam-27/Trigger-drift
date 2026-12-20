# The story of this project

Read this like a story. Each new word is explained when it first shows up, and there is a small word list at the end.

## 1. The big crash

Under the ground near Geneva there is a huge ring called the **LHC**. Inside it, scientists at CERN take tiny particles called **protons**, speed them up to almost the speed of light, and crash them into each other.

Why? When things crash that hard, new particles can appear for a tiny moment. Scientists want to see them.

A giant camera sits around the crash point. It is called the **detector**.

## 2. What is a jet?

Some new particles break apart at once. The pieces break again, and again. What reaches the detector is a narrow spray of many particles flying the same way.

That spray is a **jet**. Think of a firework: you don't see the rocket any more, only the sparks. From the sparks, you try to guess which rocket it was.

In our data there are five possible "rockets":

| Letter | Name | Easy way to remember |
|---|---|---|
| g | gluon | light, common |
| q | quark | light, common |
| w | W boson | heavy, about 80 on our mass scale |
| z | Z boson | heavy, about 91 |
| t | top quark | the heaviest, about 173 |

Guessing which one made the jet is called **jet tagging**. That is the job of our network.

## 3. What does our network see?

It doesn't see a picture. For each jet it gets 16 numbers, called **features**. Two matter most in our story:

- **Mass**: how heavy the jet looks.
- **Multiplicity**: how many particles are in the jet. Just a count.

The other 14 describe the shape of the spray.

Notice that W (80) and Z (91) are very close. They are like two brothers of almost the same weight. Remember this, it comes back later.

## 4. The guard at the gate

The LHC makes about 40 million rounds of crashes every second. Nobody can save all that.

So there is a guard at the gate. For each one, the guard says "keep" or "throw away" in a few millionths of a second. This guard is called the **trigger**.

Normal computers are too slow for this job. The guard lives on a special chip called an **FPGA**. It is very fast, but it has little space. So our network must be small.

## 5. Making the network small

A computer normally stores numbers with many digits, like 0.73519284. That takes space. We can store them more roughly, like 0.75. This is called **quantization**.

Think of a ruler. A ruler with many marks measures very exactly. A ruler with only a few marks is rough, but cheap.

The number of **bits** tells you how many marks the ruler has:

| Bits | Marks on the ruler |
|---|---|
| 16 | 65,536 |
| 8 | 256 |
| 4 | 16 |
| 3 | 8 |
| 2 | 4 |

A model with no such limit is our **float** model. It is the one we compare with.

## 6. How long should the ruler be?

With only 8 marks you have to choose where they go. We tried two ways.

**Way 1: cover everything** (called `quant` in our files). The ruler is long enough for the biggest value ever seen in training. But a few jets have very strange, huge values. Because of them the ruler gets very long, the marks are far apart, and normal jets all land on the same mark.

**Way 2: let the network choose** (called `quant_learned`). The network picks the ruler length during training. It usually picks a shorter one. Strange huge values are just pushed to the end of the ruler.

What we found on normal, clean data:

| Bits | Way 1 | Way 2 |
|---|---|---|
| 16 | 76.6% | 76.6% |
| 8 | 75.8% | 76.4% |
| 6 | 72.4% | 75.9% |
| 4 | 59.0% | 74.1% |
| 3 | 50.0% | 72.3% |
| 2 | 20.1% | 68.4% |

The float model gets 76.5%. With five classes, pure guessing gives about 20%. So Way 1 with 2 bits is only guessing.

Each number is the average of 5 trainings. Training starts from random numbers, so we repeat it with 5 different starts, called **seeds**, to be sure we weren't just lucky.

## 7. What if a value falls off the ruler?

This is called **overflow**. There are two ways to handle it:

- **Wrap**: it jumps to the other end. Like an old car meter that goes from 999 back to 000. A very big number suddenly looks very small. Dangerous!
- **Saturate** (or clamp): it stops at the end. Too big just becomes "the biggest we have". Safer.

## 8. The detector gets old

Here is the heart of the project.

We train the guard on perfect days. But the detector slowly changes, and the guard is still using what it learned. This slow change is called **drift**.

We made three kinds of it ourselves, so we can test the guard.

**Energy scale: the weighing scale is a bit wrong.** It reads, say, 10% too high. So we *multiply*: mass x 1.10. A jet of 80 becomes 88. A jet of 173 becomes about 190. And now the W brother at 88 looks almost like the Z brother at 91!

**Pileup: uninvited guests.** Many protons crash at the same moment. Particles from other crashes walk into our jet, like strangers walking into your family photo. So we *add*: count + 10. It doesn't matter if the jet was big or small, the strangers come from outside.

**Resolution: dirty glasses.** Everything becomes a little blurry. So we add a small random error to all 16 numbers.

The size of the change is called the **strength**. Strength 0 means no change.

## 9. The question

> When the detector drifts, does the small rough network (few bits) suffer more than the big exact one (many bits)?

We didn't find anyone who had measured this, so that is our project.

We measure **accuracy lost**: the score on clean jets minus the score on drifted jets. If a model falls from 76% to 70%, it lost 6 points.

Each model is compared with itself. But be careful: a weak model has less to lose. So we always look at the starting score too.

## 10. What we did, step by step

**Phase 0: check the tools.** A tool called **hls4ml** turns our Python network into C++ code, the kind used to make the chip. We checked that both give exactly the same answers. They do.

**Phase 1: the first network.** We trained the float model: 76.5%.

**Phase 2: fewer bits.** We trained 70 networks: 7 bit sizes x 2 ruler ways x 5 seeds. The table in part 6 is the result.

**Phase 3: build the drift.** We wrote the function that makes the three kinds of drift. We tested that strength 0 changes nothing, and drew before/after pictures. They are in `figures/`:
- `drift_energy_scale.png`: the W, Z and top peaks move right.
- `drift_pileup.png`: the whole hill moves right by 10.
- `drift_resolution.png`: sharp peaks become blurry.

**Phase 4: the real test.** All 71 networks take the same exam with the same drifted jets. Also, the C++ version is tested with wrap and with saturate. This is what answers the question in part 9.

**Phase 5: try to fix it.** We will train the small networks on slightly drifted jets, so they are used to it.

**Phase 6: write it up** for CERN.

## 11. Where things are in the code

| File | What it does |
|---|---|
| `src/data.py` | gets the jets and splits them: 80% to learn from, 20% for the exam |
| `src/models.py` | builds the networks |
| `src/drift.py` | makes the drifted jets |
| `src/evaluate.py` | gives the exam score |
| `src/hls.py` | turns a network into C++ and runs it |
| `src/results.py` | writes each score into the notebook of scores |
| `src/figures.py` | draws the plots |
| `results/results.csv` | the notebook of scores. Every number we report comes from here |

## 12. Small word list

| Word | In simple words |
|---|---|
| Jet | a spray of particles flying the same way |
| Jet tagging | guessing what made the jet |
| Feature | one of the 16 numbers that describe a jet |
| Mass | how heavy the jet looks |
| Multiplicity | how many particles are in the jet |
| Trigger | the fast guard that keeps or throws away |
| FPGA | the fast, small chip the guard lives on |
| Quantization | storing numbers roughly to save space |
| Bits | how many marks the ruler has |
| Float model | the exact network, with no small ruler |
| Range | how long the ruler is |
| Overflow | a value falls off the ruler |
| Wrap / saturate | it jumps to the other end / it stops at the end |
| Drift | the detector slowly changes |
| Pileup | extra particles from other crashes |
| Energy scale | the detector reads energy a bit too high or low |
| Resolution | how sharp or blurry the detector sees |
| Scaler | puts all 16 numbers on a similar size. It is set once, on training jets, and never changed |
| Seed | a fixed random start, so we can repeat a run |
| Accuracy | how many jets out of 100 we guess right |
| AUC | another score: how well the network separates the classes. 1 is perfect, 0.5 is guessing |
| hls4ml | the tool that turns our network into C++ for the chip |
| HGQ2 | the tool we use to train networks with few bits |
