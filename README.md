# Part 1: is an LLM smart enough to play "tic-tac-what?

### Please note that the questions for part 1 and further analysis is contained in the Part1Report.pdf in the Part1 Folder
## Overview

This was a unique problem that focused less on a coding implementation and rather prompt engineering a model to achieve a given task successfully. The general approach was trial and error. We used two different models and attempted many prompts/variations. Given the lack of  explainability in AI reasoning, this made recreating and building on successive attempts very difficult. There was a feeling of randomness, mostly on the llama3 model.


## Prompt Engineering Strategies 

First we started with instructions used to explain the rules to a human, tested the prompt, and modified it accordingly.
Modification was slightly difficult because we could only guess which part of an addition made the model succeed. Even when asking the model to explain its reasoning, the response was along the lines of "I did ____ because it it was the best move to win the game" even when the move was clearly invalid or a losing move. We attempted both human written, LLM generated, and hybrid prompts.

It was very difficult to get winning moves, especially over multiple trials on the llama3 models. 
For question 1, testing on 4x4 boards, we switched to the DeepSeekR_1 model. We found much more success the llama3 model. This leads us to believe the most important part of an LLM's success at a task is the actual model. Spending effort on prompt engineering to improve model success was less effective than just switching to a stronger model. This implies that AI capability bottlenecked by the underlying model architecture rather than the prompt quality. 

## Difficulties
As mentioned above, the lack of AI explainability made building off of trials difficult. It seemed as if the AI was merely repeating itself regardless of a winning or losing move. 
We would have liked to use more powerful, higher parameter models, but there these models take up so much storage that it wasn't feasible. 
We suspect that output variability may have played a role in the model (specifically llama3) being unable to recreate success.
There were some library dependecy issues due to updates with langchain. These were fixed easily except for the parser issue, in which we had to switch to the Pydantic parser. This parser stricly adhered to a schema, meaning the oftentimes the final output parsing would fail. Regardless, the AI output was always legible and this was also a minor issue. 

# Part 2: Part-of-Speech Tagging with Bayesian Models
## Overview

In this part of the assignment, I implemented a part-of-speech (POS) tagger for English using two probabilistic models:

1. **Simplified (independent) model**
2. **Hidden Markov Model (HMM)** with **Viterbi decoding**

All core tagging logic is implemented in `pos_solver.py`; the provided `label.py` (driver) and `pos_scorer.py` (evaluation) were left unchanged.

The models were trained on the provided Brown corpus split `bc.train` and evaluated on `bc.test` (2,000 sentences, 29,442 words, with 12 POS tags).

---

## Problem Formulation

### Task

Given a sentence W = (w₁, w₂, ..., wₙ), we want to assign a POS tag sequence S = (s₁, s₂, ..., sₙ), where each sᵢ is one of the 12 tags:

**ADJ, ADV, ADP, CONJ, DET, NOUN, NUM, PRON, PRT, VERB, X, .**

The goal is to find a tag sequence that is most probable given the words:

```
S* = argmax_S P(S | W)
```

Equivalently, for fixed W, this is proportional to maximizing the **joint**:

```
S* = argmax_S P(S, W)
```

Both models are formulated in terms of the joint probability P(S, W).

### Model 1: Simplified (Naive Bayes–Style) Model

For the **simplified model**, I assume that **each tag is independent of the others**, so there are no tag–tag dependencies. The generative story for each position i is:

1. Draw a tag Sᵢ from a global prior distribution P(Sᵢ)
2. Draw a word Wᵢ from an emission distribution P(Wᵢ | Sᵢ)

Under this assumption:

```
P(S, W) = ∏ᵢ₌₁ᴺ P(Sᵢ) · P(Wᵢ | Sᵢ)
```

At test time, for each position i independently:

```
sᵢ* = argmax_s P(s) · P(wᵢ | s)
```

so decoding is simply a per-word argmax with no sequence coupling.

### Model 2: HMM (Sequence Model) with Viterbi

For the **HMM**, I model the tags as a **first-order Markov chain**, and words as emissions:

- **Initial distribution:** P(S₁)
- **Transition probabilities:** P(Sᵢ | Sᵢ₋₁)
- **Emission probabilities:** P(Wᵢ | Sᵢ)

So the joint probability factorizes as:

```
P(S, W) = P(S₁) · P(W₁ | S₁) · ∏ᵢ₌₂ᴺ P(Sᵢ | Sᵢ₋₁) · P(Wᵢ | Sᵢ)
```

At test time, I find the most likely tag sequence:

```
S* = argmax_S P(S, W)
```

using the **Viterbi dynamic programming algorithm**, which efficiently searches over all tag sequences.

---

## How the Program Works

### Data and Statistics (Training Phase)

Training is done in `Solver.train(data)` in `pos_solver.py`. The input is a list of `(words, tags)` pairs from `bc.train`.

During training, I accumulate the following counts:

- `self.tag_counts[t]` — how often each tag `t` occurs
- `self.initial_tag_counts[t]` — how often tag `t` appears at the **start** of a sentence
- `self.transition_counts[prev_t][t]` — how often tag `prev_t` is followed by tag `t`
- `self.word_tag_counts[t][w]` — how often word `w` appears with tag `t`

I also track:

- The set of tags `self.tags`
- The vocabulary `self.vocab`
- The total number of tags (`self.total_tags`) and sentences (`self.num_sentences`)

From these counts, I estimate probabilities with **Laplace-style smoothing**.

### Probability Estimation

All probabilities are used in **log space** to avoid underflow:

**Tag prior** (for the simplified model):
```
P(Sᵢ = t) ≈ (count(t) + α_prior) / (total tags + α_prior · |T|)
```
Implemented in `_log_prior(tag)`.

**Initial distribution:**
```
P(S₁ = t) ≈ (count of t as first tag + α_init) / (# sentences + α_init · |T|)
```
Implemented in `_log_initial(tag)`.

**Transition probabilities:**
```
P(Sᵢ = t | Sᵢ₋₁ = u) ≈ (count(u → t) + α_trans) / (count(u) + α_trans · |T|)
```
Implemented in `_log_transition(prev_tag, tag)`.

**Emission probabilities:**
```
P(Wᵢ = w | Sᵢ = t) ≈ (count(t,w) + α_emit) / (count(t) + α_emit · (|V|+1))
```
where `(V+1)` includes one bucket for unseen words. Implemented in `_log_emission(tag, word)`.

The hyperparameters (`alpha_*`) are small positive constants to smooth probabilities and handle unseen events.

### Model 1: Simplified Decoding

The simplified decoder is implemented in `Solver.simplified(sentence)`.

For each word `w` in the sentence:

1. Iterate over all tags `t` in `self.tags`
2. Compute: `log P(t) + log P(w | t)` using `_log_prior(t)` and `_log_emission(t, w)`
3. Choose the tag with the highest log-probability

This yields a list of tags, one per word, with no sequence structure.

The joint log-probability used by the scorer is implemented in `Solver.posterior("Simple", sentence, label)` which sums:

```
log P(S,W) = Σᵢ [log P(Sᵢ) + log P(Wᵢ | Sᵢ)]
```

### Model 2: HMM + Viterbi Decoding

The Viterbi decoder is implemented in `Solver.hmm_viterbi(sentence)`.

I first build a fixed ordered list of tags, `self.tag_list`, during training.

For a sentence of length N and T = |tag_list|:

- `dp[i][t]` stores the **best log probability** of any path that ends at position `i` with tag index `t`
- `back[i][t]` stores the **backpointer** (previous tag index) that gave that best probability

**Algorithm:**

1. **Initialization (i = 0):**
   ```
   dp[0][t] = log P(S₁ = t) + log P(W₁ | t)
   ```

2. **Recursion (i = 1..N-1):**
   For each tag `t` at position `i`:
   ```
   dp[i][t] = max_u (dp[i-1][u] + log P(Sᵢ = t | Sᵢ₋₁ = u)) + log P(Wᵢ | t)
   ```
   and store the argmax `u` in `back[i][t]`.

3. **Termination:**
   Choose the best final tag at position `N-1` by taking the argmax over `dp[N-1][t]`.

4. **Backtracking:**
   Follow the `back` pointers from the best final state back to position 0 to reconstruct the optimal tag sequence.

The HMM joint log-probability is computed in `Solver.posterior("HMM", sentence, label)` using:

```
log P(S,W) = log P(S₁) + log P(W₁ | S₁) + Σᵢ₌₂ᴺ [log P(Sᵢ | Sᵢ₋₁) + log P(Wᵢ | Sᵢ)]
```

### Integration with label.py

`label.py`:

1. Loads and splits the data
2. Calls `Solver.train(...)` to build the model
3. For each test sentence, calls `Solver.solve(model, sentence)` where:
   - `model == "Simple"` → `simplified(sentence)`
   - `model == "HMM"` → `hmm_viterbi(sentence)`
4. Uses `pos_scorer.py` to compute:
   - Word accuracy
   - Sentence accuracy
   - Log joint probabilities for debugging and comparison

---

## Results on bc.test

I trained on `bc.train` and evaluated on the full `bc.test` file (2,000 sentences, 29,442 words).

### Accuracy Summary

| Model | Word Accuracy | Sentence Accuracy |
|-------|---------------|-------------------|
| Simplified | 93.96% | 47.50% |
| HMM (Viterbi) | 94.36% | 50.80% |

### Discussion of Results

**Word Accuracy:**
- The **HMM model** achieves slightly higher word accuracy than the simplified model (about **+0.4 percentage points**)

**Sentence Accuracy:**
- The improvement is more noticeable at the sentence level:
  - Simplified: ~47.5% sentence accuracy
  - HMM: ~50.8% sentence accuracy

**Why Sentence Accuracy is Lower:**
- Sentence accuracy is much lower than word accuracy because a sentence is counted as correct **only if every word's tag is correct**
- With ~94% word accuracy and typical sentence lengths, a drop to ~50% sentence accuracy is expected

**Key Takeaway:**
- The fact that the **HMM** performs better than the independent simplified model confirms that modeling **tag transitions** provides useful information beyond per-word statistics

---

## Assumptions, Simplifications, and Design Decisions

### Smoothing

I used simple **Laplace-style smoothing** with small constants (`alpha_*`) for:

- Tag priors
- Initial tag distribution
- Tag transitions
- Emissions

This prevents zero probabilities, especially for low-frequency tag bigrams and rare word–tag pairs.

### Unknown Words

Unseen words are handled implicitly via **emission smoothing**:

- The denominator for P(w | t) uses |V| + 1, effectively reserving one bucket for unknown words
- I did **not** use any extra handling (e.g., suffix rules, capitalization, numeric features)
- This keeps the model simple but may slightly limit accuracy on rare or unseen words

### Tag Set and Data

- I used the **12-tag Brown tagset** exactly as provided; tags were not merged or split
- I treated **each line in the training file as a separate sentence**

### Fallback Behavior

- In the very unlikely case that the simplified model found no valid tag (which should not happen with smoothing), I defaulted to `"NOUN"` as a safe, high-frequency tag

### Numerical Stability

- All probabilities are computed in **log space**, which is standard for HMMs and avoids floating-point underflow on long sentences

### Runtime

- The Viterbi algorithm runs in O(N · T²) time per sentence, where:
  - N is the sentence length
  - T is the number of tags (12 here)
- With only 12 tags and about 2,000 sentences, the implementation runs comfortably within the required time bound

---

## Problems Faced / Debugging Notes

### Off-by-One and Indexing in Viterbi

One common issue with Viterbi is mixing up indices between positions and tag IDs. To avoid this, I:

- Stored tags in a fixed list: `self.tag_list`
- Referenced tags via their index consistently across the `dp` and `back` tables

### Posterior Consistency

I had to ensure that `posterior(model, sentence, label)` computes the **same joint model** that the decoder assumes. I explicitly mirrored the factorization used for each model:

- **Simplified:** independent prior + emission for each position
- **HMM:** initial distribution + tag transitions + emissions

### Matching the Provided Interface

All changes were confined to **`pos_solver.py`**. I kept the method names and signatures:

- `train`
- `solve`
- `posterior`
- `simplified`
- `hmm_viterbi`

compatible with `label.py` and `pos_scorer.py` as required.

