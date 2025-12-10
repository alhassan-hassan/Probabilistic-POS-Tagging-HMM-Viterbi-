###################################
#
# Your names and user ids:
#



import random
import math
from collections import defaultdict


# We've set up a suggested code structure, but feel free to change it. Just
# make sure your code still works with the label.py and pos_scorer.py code
# that we've supplied.
#
class Solver:
    def __init__(self):
        # tag / word statistics
        self.tags = set()
        self.vocab = set()

        self.tag_counts = defaultdict(int)                         # count(tag)
        self.initial_tag_counts = defaultdict(int)                 # count(tag at sentence start)
        self.transition_counts = defaultdict(lambda: defaultdict(int))  # count(prev_tag -> tag)
        self.word_tag_counts = defaultdict(lambda: defaultdict(int))    # count(tag, word)

        self.num_sentences = 0
        self.total_tags = 0

        # smoothing hyperparameters
        self.alpha_emission = 0.001
        self.alpha_transition = 0.001
        self.alpha_initial = 0.001
        self.alpha_prior = 0.001

        # cached tag list for Viterbi
        self.tag_list = []
        self.tag_index = {}

    ####################################################################
    # internal helpers for probabilities
    ####################################################################

    # P(S_i = tag) prior for the simplified model
    def _log_prior(self, tag):
        T = len(self.tags) if self.tags else 1
        numerator = self.tag_counts[tag] + self.alpha_prior
        denominator = self.total_tags + self.alpha_prior * T
        return math.log(numerator / denominator)

    # P(W_i = word | S_i = tag)
    def _log_emission(self, tag, word):
        # add-one style smoothing over vocabulary (+1 bucket for unseen words)
        V = len(self.vocab) + 1
        tag_total = self.tag_counts[tag] + self.alpha_emission * V
        count = self.word_tag_counts[tag].get(word, 0)
        numerator = count + self.alpha_emission
        return math.log(numerator / tag_total)

    # P(S_1 = tag)
    def _log_initial(self, tag):
        T = len(self.tags) if self.tags else 1
        numerator = self.initial_tag_counts[tag] + self.alpha_initial
        denominator = self.num_sentences + self.alpha_initial * T
        return math.log(numerator / denominator)

    # P(S_i = tag | S_{i-1} = prev_tag)
    def _log_transition(self, prev_tag, tag):
        T = len(self.tags) if self.tags else 1
        prev_total = self.tag_counts[prev_tag]
        numerator = self.transition_counts[prev_tag].get(tag, 0) + self.alpha_transition
        denominator = prev_total + self.alpha_transition * T
        return math.log(numerator / denominator)

    ####################################################################
    # This method computes the log of the joint probability of the
    #  sentence with a given part-of-speech labeling.
    #
    def posterior(self, model, sentence, label):
        if len(sentence) != len(label):
            return float('-inf')

        if model == "Simple":
            # independent tags:
            # P(S,W) = ∏_i P(S_i) P(W_i | S_i)
            log_prob = 0.0
            for w, t in zip(sentence, label):
                if t not in self.tags:
                    return float('-inf')
                log_prob += self._log_prior(t)
                log_prob += self._log_emission(t, w)
            return log_prob

        elif model == "HMM":
            # HMM joint:
            # P(S,W) = P(S1)P(W1|S1) ∏_{i>1} P(S_i|S_{i-1})P(W_i|S_i)
            if not label:
                return float('-inf')

            first_tag = label[0]
            if first_tag not in self.tags:
                return float('-inf')

            log_prob = self._log_initial(first_tag) + \
                       self._log_emission(first_tag, sentence[0])

            for i in range(1, len(sentence)):
                t = label[i]
                prev_t = label[i - 1]
                if t not in self.tags or prev_t not in self.tags:
                    return float('-inf')
                log_prob += self._log_transition(prev_t, t)
                log_prob += self._log_emission(t, sentence[i])

            return log_prob

        else:
            print("Unknown algo!")
            return float('-inf')

    ####################################################################
    # Do the training!
    #
    # The data is a list of pairs of sentences, with tags on the second
    # element of each pair.
    #
    def train(self, data):
        for (words, tags) in data:
            if not words:
                continue

            self.num_sentences += 1

            # first tag of sentence
            first_tag = tags[0]
            self.initial_tag_counts[first_tag] += 1

            for i, (w, t) in enumerate(zip(words, tags)):
                self.tags.add(t)
                self.vocab.add(w)

                self.tag_counts[t] += 1
                self.total_tags += 1
                self.word_tag_counts[t][w] += 1

                if i > 0:
                    prev_t = tags[i - 1]
                    self.transition_counts[prev_t][t] += 1

        # cache tag list for Viterbi
        self.tag_list = sorted(self.tags)
        self.tag_index = {tag: idx for idx, tag in enumerate(self.tag_list)}

    ####################################################################
    # Functions for each algorithm.
    #
    # Each function takes a sentence as input and returns a list of part-
    #  of-speech tags.
    #

    # Simplified model: pick, for each word independently,
    # argmax_tag P(tag) P(word | tag)
    def simplified(self, sentence):
        result = []
        for w in sentence:
            best_tag = None
            best_logp = float('-inf')
            for t in self.tags:
                logp = self._log_prior(t) + self._log_emission(t, w)
                if (best_tag is None) or (logp > best_logp):
                    best_logp = logp
                    best_tag = t
            if best_tag is None:
                best_tag = "noun"  # fallback
            result.append(best_tag)
        return result

    # HMM model with Viterbi decoding.
    def hmm_viterbi(self, sentence):
        if not sentence:
            return []

        T = len(self.tag_list)
        N = len(sentence)

        # dp[i][t] = best log prob ending in tag t at position i
        dp = [[float('-inf')] * T for _ in range(N)]
        back = [[None] * T for _ in range(N)]

        # initialization
        w0 = sentence[0]
        for ti, tag in enumerate(self.tag_list):
            dp[0][ti] = self._log_initial(tag) + self._log_emission(tag, w0)
            back[0][ti] = None

        # recursion
        for i in range(1, N):
            w = sentence[i]
            for ti, tag in enumerate(self.tag_list):
                emit = self._log_emission(tag, w)
                best_prev = float('-inf')
                best_state = None
                for pj, prev_tag in enumerate(self.tag_list):
                    cand = dp[i - 1][pj] + self._log_transition(prev_tag, tag) + emit
                    if cand > best_prev:
                        best_prev = cand
                        best_state = pj
                dp[i][ti] = best_prev
                back[i][ti] = best_state

        # termination
        last = N - 1
        best_final = float('-inf')
        best_state = None
        for ti in range(T):
            if dp[last][ti] > best_final:
                best_final = dp[last][ti]
                best_state = ti

        # backtrack
        tags = [None] * N
        cur = best_state
        for i in range(last, -1, -1):
            tags[i] = self.tag_list[cur]
            cur = back[i][cur] if i > 0 else None

        return tags

    # This solve() method is called by label.py, so you should keep the interface the
    #  same, but you can change the code itself. 
    # It should return a list of part-of-speech labelings of the sentence, one
    #  part of speech per word.
    #
    def solve(self, model, sentence):
        if model == "Simple":
            return self.simplified(sentence)
        elif model == "HMM":
            return self.hmm_viterbi(sentence)
        else:
            print("Unknown algo!")
            return []
