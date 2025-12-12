# Part 1: is an LLM smart enough to play "tic-tac-what?

### Please note that the full Part 1 analysis is contained in the Part1Report.pdf in the Part1 Folder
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

# Part-of-Speech Tagging with Bayesian Models


## Problem Formulation

### Task

The goal is to assign a part-of-speech (POS) tag to each word in a sentence.

**Input:** Sentence `W = (w₁, w₂, ..., wₙ)`  
**Output:** Tag sequence `S = (s₁, s₂, ..., sₙ)`

Each `sᵢ` is one of the **12 Brown tags:**
```
ADJ, ADV, ADP, CONJ, DET, NOUN, NUM, PRON, PRT, VERB, X, .
```

**Objective:** Find the most likely tag sequence for a given sentence:
```
S* = argmax_S P(S | W)
```

Since `P(W)` is constant for a given sentence, this is equivalent to maximizing the joint:
```
S* = argmax_S P(S, W)
```

Both models (Simplified and HMM) define different factorizations of `P(S, W)`.

---

### Model 1: Simplified (Independent) Model

**Idea:**  
The idea is to treatt each word's tag as independent of the others. There is no tag–tag dependency; each position is a seperate classification problem.

**Generative Story (per position i):**

1. Choose a tag `Sᵢ` from a global prior distribution `P(Sᵢ)`
2. Choose a word `Wᵢ` from an emission distribution `P(Wᵢ | Sᵢ)`

**Under this independence assumption:**
```
P(S, W) = ∏ᵢ [ P(Sᵢ) · P(Wᵢ | Sᵢ) ]
```

**At test time, for each position i independently:**
```
sᵢ* = argmax_s P(s) · P(wᵢ | s)
```

**Intuition:** For each word: try all tags and pick the tag that makes that word most probable, weighted by how frequent the tag is overall.

---

### Model 2: Hidden Markov Model (HMM) with Viterbi

**Idea:**  
Here, it's importance for tags to form a sequence where each tag depends on the previous tag, and each word depends on the current tag. This lets the model capture patterns like `DET → NOUN` or `PRON → VERB`.

**Generative Story:**

**First tag:**
```
S₁ ~ P(S₁)
```

**Next tags (first-order Markov assumption):**
```
Sᵢ ~ P(Sᵢ | Sᵢ₋₁)   for i = 2..N
```

**Emissions:**
```
Wᵢ ~ P(Wᵢ | Sᵢ)     for i = 1..N
```

**Joint probability:**
```
P(S, W) = P(S₁) · P(W₁ | S₁) · ∏ᵢ₌₂ᴺ [ P(Sᵢ | Sᵢ₋₁) · P(Wᵢ | Sᵢ) ]
```

**At test time:**
```
S* = argmax_S P(S, W)
```

Searching over all tag sequences directly is exponential, so I use the **Viterbi dynamic programming algorithm** to compute this efficiently.

---

## Implementation Details


### Training: What Is Learned and How

**Method:** `Solver.train(data)`

**Input:**  
A list of training sentences, where each item is `(words, tags)`:
```python
words = [w₁, w₂, ..., wₙ]
tags = [s₁, s₂, ..., sₙ]
```

**Goal:**  
From this data, estimate the following probability tables:
- `P(S)` — tag prior (for the simplified model)
- `P(S₁)` — initial tag distribution
- `P(Sᵢ | Sᵢ₋₁)` — transition probabilities between tags
- `P(W | S)` — emission probabilities from tags to words

---

#### Step 1: Counting

For each training sentence and each position `i`:

**Tag frequency (`tag_counts`):**  
Count how often each tag appears in the entire corpus. This is used for:
- The global prior `P(S)`
- Normalizing transitions and emissions

**Initial tag counts (`initial_counts`):**  
At position `i = 0`, increment the count for the first tag of the sentence. Used to estimate `P(S₁)`.

**Transition counts (`transition_counts`):**  
For positions `i > 0`, look at `(prev_tag = tags[i-1], tag = tags[i])` and increment:
```python
transition_counts[prev_tag][tag] += 1
```
Later normalized to estimate `P(tag | prev_tag)`.

**Emission counts (`emission_counts`):**  
For each `(word, tag)` pair at position `i`, increment:
```python
emission_counts[word][tag] += 1
```
Later normalized to estimate `P(word | tag)`.

> **Note:** The training loop does nothing "fancy"; it just goes through the training data and tallies these four types of counts.

---

#### Step 2: Converting Counts to Probabilities

After counting:

**Tag list:**
```python
self.all_tags = list(tag_counts.keys())
self.tag_counts = tag_counts
```
Gives a fixed set of tags to iterate over later.

**Prior P(S) (for simplified model):**
```python
self.prior_prob[tag] = tag_counts[tag] / total_words
```
**Intuition:** The more often a tag appears, the more likely it is as a default guess.

**Initial P(S₁) (for HMM):**
```python
self.initial_prob[tag] = initial_counts.get(tag, 0) / total_sentences
```
**Intuition:** How likely is a tag at the beginning of a sentence?

**Transitions P(S_next | S_prev):**
```python
trans_count = transition_counts[prev_tag].get(next_tag, 0)
self.transition_prob[prev_tag][next_tag] = trans_count / tag_counts[prev_tag]
```
**Intuition:** If NOUN is often followed by VERB, then `P(VERB | NOUN)` will be large.

**Emissions P(W | S):**
```python
self.emission_prob[word][tag] = emission_counts[word][tag] / tag_counts[tag]
```
**Intuition:** For each tag, we look at the relative frequency of words following that tag.

> At this point, the model has everything it needs to answer "how likely is this tag sequence and word sequence?" and "given words, what tags are most likely?"

---

### Smoothing and min_prob (Why and How)

Real data is sparse. Some combinations (e.g., a rare word with a rare tag, or a particular tag bigram) may never appear in training, which would give:
- Probability = 0
- `log(0)` is undefined

To avoid this, I define:
```python
self.min_prob = 1e-20
```

Whenever looking up a probability, if there is no entry, I fall back to `min_prob`.

**Conceptually:**  
"If I have never seen this event, I treat it as extremely unlikely, but not impossible."

This avoids crashes and makes the model robust to unseen words and rare transitions.

---

### Simplified Model: Logic of `simplified(sentence)`

**Method:** `Solver.simplified(sentence)`

**Goal:**  
For each word in the sentence, pick the best tag independently, using:
```
P(S, W) = ∏ P(Sᵢ) · P(Wᵢ | Sᵢ)
```

**Logic:**

For each word `w` in the sentence:

**1. Initialize best score:**
```python
best_tag = None
max_score = -inf
```

**2. Try every possible tag `t`:**

**Get the prior probability of the tag:**
```python
prior = self.prior_prob.get(t, self.min_prob)
```
If the tag was never seen, use `min_prob`.

**Get the emission probability:**
```python
if w in self.emission_prob and t in self.emission_prob[w]:
    emission = self.emission_prob[w][t]
else:
    emission = self.min_prob
```

**Combine them in log space:**
```python
score = math.log(prior) + math.log(emission)
```

**Update best tag if better:**
```python
if score > max_score:
    max_score = score
    best_tag = t
```

**3. Assign the best tag:**  
After trying all tags, `best_tag` is the tag that maximizes `P(t) · P(w | t)`. Append it to the output list.

**Overall:** The simplified decoder is literally:  
> "For each word: try every posible tag, score it by how likely the tag is and how likely it is to emit this word, pick the best."

**Complexity:** `O(N · T)` for sentence length `N` and `T` tags.

---

#### Posterior for Simplified Model

**Method:** `Solver.posterior("Simple", sentence, label)`

Given a specific tag sequence `label` and the sentence, it computes:
```
log P(S, W) = Σᵢ [ log P(Sᵢ) + log P(Wᵢ | Sᵢ) ]
```

Uses the same `prior_prob` and `emission_prob` tables. This ensures:
> The posterior function and the simplified decoder are using the same probabilistic model.

---

### HMM + Viterbi: Logic of `hmm_viterbi(sentence)`

**Method:** `Solver.hmm_viterbi(sentence)`

**Goal:**  
Given a sentence, find the tag sequence `S*` that maximizes the joint probability under the HMM:
```
P(S, W) = P(S₁) · P(W₁ | S₁) · ∏ᵢ₌₂ᴺ [ P(Sᵢ | Sᵢ₋₁) · P(Wᵢ | Sᵢ) ]
```

Directly enumerating all possible tag sequences would be exponential in sentence length, so I use the **Viterbi algorithm** (dynamic programming) to do this in polynomial time.

---

#### Core Viterbi Idea

For each position `t` and each tag `k`, keep track of:

- `v[t][k]`: the **best log-probability** of any tag sequence ending at position `t` with tag `k`
- `back[t][k]`: which **previous tag** at position `t-1` led to that best probability

**Building incrementally:**
1. At position 0, consider all possible tags for the first word
2. At position 1, for each tag, consider all possible previous tags and keep only the best transition
3. Repeat until the end of the sentence
4. Backtrack from the best final tag to recover the best path

---

#### Step 1: Initialization (t = 0)

For the first word `word0` and each tag `tag`:

**Get the initial probability** `P(S₁ = tag)` (or `min_prob` if missing).

**Get the emission probability** `P(word0 | tag)` (or `min_prob` if missing).

**Combine them in log space:**
```python
v[0][tag] = log P(S₁ = tag) + log P(word0 | tag)
back[0][tag] = None
```

**Interpretation:**  
At the first position, there is no previous tag, so this is just the probability of starting with this tag and emitting the first word.

---

#### Step 2: Recursion (t = 1, ..., N-1)

For each subsequent position `t` and each current tag `curr_tag`:

**Compute the emission log-probability for the current word:**
```python
log_emit = log P(word_t | curr_tag)
```

**For the transition part,** consider all possible previous tags `prev_tag` and compute:
```python
candidate_score = v[t-1][prev_tag] + log P(curr_tag | prev_tag)
```

This represents:  
> "Best score up to t-1 ending with prev_tag, then transition to curr_tag."

**Among all `prev_tag`, pick the one that gives the highest `candidate_score`:**
```python
best_prev_tag = argmax_prev candidate_score
max_trans_prob = max over prev candidate_score
```

**Add the emission:**
```python
v[t][curr_tag] = max_trans_prob + log_emit
back[t][curr_tag] = best_prev_tag
```

**Interpretation:**  
At each position and for each tag, we are asking:  
> "If I end with this tag now, which previous tag gives me the best total path probability?"

We store both the best score and the best previous tag.

---

#### Step 3: Termination

At the last position `N-1`:

**Look at `v[N-1][tag]` for all tags.**

**Choose the tag with the highest value as the final tag:**
```python
best_last_tag = argmax_tag v[N-1][tag]
```

This gives the endpoint of the best path.

---

#### Step 4: Backtracking

Now we reconstruct the full tag sequence:

**Initialize the path with the final tag:**
```python
best_path = [best_last_tag]
curr_tag = best_last_tag
```

**Move backward from t = N-1 to t = 1:**
```python
for t in range(N-1, 0, -1):
    prev = back[t][curr_tag]
    best_path.insert(0, prev)
    curr_tag = prev
```

At the end, `best_path` is the tag sequence with the highest joint probability under the HMM.

---

#### Posterior for HMM

**Method:** `Solver.posterior("HMM", sentence, label)`

Given a specific tag sequence `label` and the sentence, it computes:
```
log P(S, W) = log P(S₁) + Σᵢ [ log P(Wᵢ | Sᵢ) ] + Σᵢ>1 [ log P(Sᵢ | Sᵢ₋₁) ]
```

Uses the same probability tables and `min_prob` fallback. This matches the factorization used implicitly in the Viterbi algorithm.

---

## Results and Analysis

After training on `bc.train` and evaluating on `bc.test` (2,000 sentences, 29,442 words):

### Accuracy Summary

| Model | Word Accuracy | Sentence Accuracy |
|-------|---------------|-------------------|
| Simplified | 93.95% | 47.60% |
| HMM (Viterbi) | 95.09% | 54.50% |

### Discussion of Results

**Word-Level Performance:**
- The HMM improves from ~93.95% to ~95.09% word accuracy
- Gain of approximately **+1.1 percentage points**

**Sentence-Level Performance:**
- Simplified model: ~47.6% sentence accuracy
- HMM: ~54.5% sentence accuracy
- **Larger relative improvement**, since sentence accuracy is stricter (all words must be correct)

**Why Sentence Accuracy is Much Lower:**
- A sentence is counted as correct only if **every word** is tagged correctly
- With ~95% word accuracy and moderately long sentences, many sentences contain at least one mistake
- Sentence accuracy is therefore much lower

**Key Takeaway:**  
The HMM's better performance confirms that modeling **tag transitions** (sequence structure) adds valuable information beyond per-word statistics.

---

## Design Decisions

### Smoothing via min_prob

**Approach:**
- Maximum likelihood estimates for any event that appeared in training
- Uniform probability floor `min_prob = 1e-20` for unseen events

**Motivation:**
- Avoid zero probabilities and `log(0)` in log space
- Strongly penalize unseen events while still allowing them
- Simple to implement and sufficient for this assignment

### Unknown and Rare Words

**Handling:**
- If a word never appears in `bc.train`, it will have no emission entries
- The emission probability `P(word | tag)` falls back to `min_prob` for every tag
- Tag decisions for unknown words depend mostly on:
  - Tag priors (simplified model)
  - Initial and transition probabilities (HMM)

**Not Implemented:**
- Suffix rules (e.g., "-ing" → VERB)
- Capitalization handling (proper nouns)
- Special handling for numeric tokens

This keeps the model simpler but may reduce performance on rare/unseen words.


### Time Complexity and Runtime

**Complexity:**
- Simplified model: `O(N · T)` per sentence
- HMM (Viterbi): `O(N · T²)` per sentence

With `T = 12` tags and around 2,000 sentences, we believed this is within the assignment's runtime limits.


# Problems Faced and Debugging Notes

This section describes realistic issues that came up while implementing the tagger and how they were resolved, step by step. These are also typical problems other students might run into when building HMM/Viterbi systems.

## 1. HMM Initially Performed Worse than the Simplified Model

After the first full implementation, the HMM was giving lower word accuracy than the simplified model, even though theoretically it should usually do better or at least not much worse.

**Step 1: Quick sanity check on tiny test**

I first ran:
```bash
python3 label.py bc.train bc.test.tiny
```

and printed the word/sentence accuracy for both models. The simplified model looked reasonable, but the HMM accuracy was surprisingly poor.

To see what was going on, I also printed the predicted tags for a few short sentences and compared them to the gold tags.

**Step 2: Inspecting the Viterbi recurrence**

I then inspected the Viterbi implementation to confirm that I was using the correct formula:

```
v[t][curr] = max over prev of [ v[t-1][prev] + log P(curr | prev) ] + log P(word_t | curr)
```

In an earlier version, there were two issues:

- I had accidentally used the global prior P(S) instead of the transition probability P(Si | Si-1) in one place.
- In another place I added a log prior twice, effectively overcounting P(S).

This meant the HMM was not actually using proper transitions; it was closer to a noisy variant of the simplified model.

**Step 3: Fixing the transitions**

I corrected the transition term so that:

- Only P(curr_tag | prev_tag) was used in the recurrence.
- The global prior P(S) was not used inside Viterbi; only:
  - Initial distribution P(S1) at t = 0
  - Transition probabilities P(Si | Si-1) for t > 0

After making this change and rerunning on `bc.test.tiny`, the HMM accuracy increased and started to outperform the simplified model as expected.

## 2. Zero Probabilities and log(0) Issues

During early runs, I hit occasional crashes or -inf values when computing log probabilities, especially when testing on unseen words or rare tag transitions.

**Step 1: Identify where zeros occur**

I added a few print statements and checks around the probability lookups and noticed that zeros were coming from:

- Missing entries in `transition_prob[prev_tag][next_tag]` for rare tag bigrams.
- Missing entries in `emission_prob[word][tag]` for unseen (word, tag) combinations.
- Sometimes missing `initial_prob[tag]` for tags that never started a sentence.

**Step 2: Introduce a uniform probability floor (min_prob)**

To fix this systematically, I defined:
```python
self.min_prob = 1e-20
```

and ensured that every lookup used this as a fallback:
```python
prior = self.prior_prob.get(tag, self.min_prob)
init = self.initial_prob.get(tag, self.min_prob)
trans = self.transition_prob.get(prev_tag, {}).get(curr_tag, self.min_prob)

if word in self.emission_prob and tag in self.emission_prob[word]:
    emit = self.emission_prob[word][tag]
else:
    emit = self.min_prob
```

Now all logs are computed as `math.log(p)` with `p >= min_prob > 0`, which avoids `log(0)` and `-inf` issues.


## 3. Posterior Computation Did Not Match the Decoders (Initially)
 
The `posterior(model, sentence, label)` function is used by the scorer to compute log joint probabilities. In an early version, the log values it produced did not line up with the behavior of the decoders; this was a red flag that the math might be inconsistent.

**Step 1: Compare formulas on paper**

I wrote down the intended factorizations:

**Simplified model:**
```
P(S, W) = ∏_i [ P(Si) * P(Wi | Si) ]
```
so
```
log P(S, W) = ∑_i [ log P(Si) + log P(Wi | Si) ]
```

**HMM:**
```
P(S, W) = P(S1) * P(W1 | S1) *
          ∏_{i=2..N} [ P(Si | Si-1) * P(Wi | Si) ]
```
so
```
log P(S, W) = log P(S1) +
              ∑_i log P(Wi | Si) +
              ∑_{i>1} log P(Si | Si-1)
```

When I compared this with the code, I noticed that I had accidentally added an extra prior term in the HMM case in an earlier revision.

**Step 2: Align posterior with the models**

I corrected `posterior` so that:

For "Simple", it uses:
```python
log_prob += log P(Si) + log P(Wi | Si)
```

For "HMM", it uses:
```python
log_prob = log P(S1) + log P(W1 | S1)
for i in range(1, N):
    log_prob += log P(Si | Si-1) + log P(Wi | Si)
```

using exactly the same probability tables and `min_prob` fallbacks as in the decoders.


## 4. Viterbi Backpointer and Off-by-One Errors

At one point, the HMM produced tag sequences of the wrong length or with misaligned tags (e.g., the backtracking skipped the first tag or duplicated the last one).

**Step 1: Isolate the backtracking logic**

I checked the structure of the Viterbi code and made sure the implementation followed the standard pattern:

1. Initialization at t = 0.
2. Recursion for t = 1 .. N-1.
3. Termination at t = N-1.
4. Backtracking from t = N-1 down to t = 0.

**Step 2: Fix the backtracking loop**

The bug was in the backtracking loop bounds. I corrected it to:
```python
best_path = [best_last_tag]
curr_tag = best_last_tag
for t in range(N-1, 0, -1):
    prev = back[t][curr_tag]
    best_path.insert(0, prev)
    curr_tag = prev
```

This ensures that:

- We start from index N-1 (last word).
- We stop when we reach t = 1.
- The tag for position 0 is inserted last (at the front), giving a path of length N.


After this fix, the predicted tag sequence length always matched the sentence length, and individual tag positions aligned correctly with words.

## Contributors

### Hassan Alhassan
- Implemented the code for the part 2 of the assignment. He also analyzed the results and wrote the report for part 2.

### Khurrum Ali
- Co-implemented the code for the part 1 of the assignment and wrote the report for part 1.

### Christian Marowski
- Co-implemented the code for the part 1 of the assignment and wrote the report for part 1.
---

## References

Jurafsky, D., & Martin, J. H. (2023). Hidden Markov Models. In Speech and Language Processing (3rd ed., draft). Retrieved from https://web.stanford.edu/~jurafsky/slp3/
