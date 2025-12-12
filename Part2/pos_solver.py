###################################
#
# Your names and user ids:
#   Hassan Alhassan - halhass
#   Khurrum Ali     - alike
#   Christian Marowski - cmarows
#


import random
import math


# We've set up a suggested code structure, but feel free to change it. Just
# make sure your code still works with the label.py and pos_scorer.py code
# that we've supplied.
#
class Solver:
    def __init__(self):
        # Parameters learned from the training data
        self.initial_prob = {}
        self.transition_prob = {}
        self.emission_prob = {}
        self.tag_counts = {}
        self.prior_prob = {}

        # Shared utilities
        self.all_tags = []
        self.min_prob = 1e-20

    # Calculate the log of the posterior probability of a given sentence
    # with a given part-of-speech labeling.
    #
    # For the "Simple" model:
    #   log P(S, W) = sum_i [log P(Si) + log P(Wi | Si)]
    #
    # For the "HMM" model:
    #   log P(S, W) = log P(S1) + sum_i log P(Wi | Si) + sum_{i>1} log P(Si | Si-1)
    #
    def posterior(self, model, sentence, label):
        if model == "Simple":
            log_prob = 0.0

            for i in range(len(sentence)):
                word = sentence[i]
                tag = label[i]

                p_s = self.prior_prob.get(tag, self.min_prob)

                if word in self.emission_prob and tag in self.emission_prob[word]:
                    p_w_s = self.emission_prob[word][tag]
                else:
                    p_w_s = self.min_prob

                log_prob += math.log(p_s) + math.log(p_w_s)

            return log_prob

        elif model == "HMM":
            log_prob = 0.0

            first_tag = label[0]
            p_s1 = self.initial_prob.get(first_tag, self.min_prob)
            log_prob += math.log(p_s1)

            for i in range(len(sentence)):
                word = sentence[i]
                tag = label[i]

                if word in self.emission_prob and tag in self.emission_prob[word]:
                    p_w_s = self.emission_prob[word][tag]
                else:
                    p_w_s = self.min_prob
                log_prob += math.log(p_w_s)

                if i > 0:
                    prev_tag = label[i - 1]
                    if prev_tag in self.transition_prob and tag in self.transition_prob[prev_tag]:
                        p_trans = self.transition_prob[prev_tag][tag]
                    else:
                        p_trans = self.min_prob
                    log_prob += math.log(p_trans)

            return log_prob

        else:
            print("Unknown algo!")

    # Do the training!
    #
    # From the labeled training data, we estimate:
    #   tag_counts        : how often each tag appears
    #   initial_counts    : how often each tag starts a sentence
    #   transition_counts : how often a tag follows another tag
    #   emission_counts   : how often a word appears with a given tag
    #
    # Then we convert these counts into probability tables:
    #   P(Si), P(S1), P(Si | Si-1), P(Wi | Si)
    #
    def train(self, data):
        initial_counts = {}
        transition_counts = {}
        emission_counts = {}
        tag_counts = {}
        total_words = 0
        total_sentences = len(data)

        # First pass over the training data to collect counts.
        for words, tags in data:
            for i in range(len(words)):
                word = words[i]
                tag = tags[i]

                total_words += 1
                tag_counts[tag] = tag_counts.get(tag, 0) + 1

                if i == 0:
                    initial_counts[tag] = initial_counts.get(tag, 0) + 1

                if i > 0:
                    prev_tag = tags[i - 1]
                    if prev_tag not in transition_counts:
                        transition_counts[prev_tag] = {}
                    transition_counts[prev_tag][tag] = transition_counts[prev_tag].get(tag, 0) + 1

                if word not in emission_counts:
                    emission_counts[word] = {}
                emission_counts[word][tag] = emission_counts[word].get(tag, 0) + 1

        self.all_tags = list(tag_counts.keys())
        self.tag_counts = tag_counts

        # Prior tag distribution P(Si) for the simplified model.
        for tag, count in tag_counts.items():
            self.prior_prob[tag] = count / total_words

        # Initial distribution P(S1) at the beginning of sentences.
        for tag in self.all_tags:
            count = initial_counts.get(tag, 0)
            self.initial_prob[tag] = count / total_sentences

        # Transition distribution P(S_next | S_prev).
        # We normalize transitions from prev_tag by how often prev_tag appears.
        for prev_tag in self.all_tags:
            self.transition_prob[prev_tag] = {}
            total_trans_from_prev = tag_counts.get(prev_tag, 0)

            for next_tag in self.all_tags:
                trans_count = 0
                if prev_tag in transition_counts and next_tag in transition_counts[prev_tag]:
                    trans_count = transition_counts[prev_tag][next_tag]

                if total_trans_from_prev == 0:
                    self.transition_prob[prev_tag][next_tag] = 0.0
                else:
                    self.transition_prob[prev_tag][next_tag] = trans_count / total_trans_from_prev

        # Emission distribution P(W | S).
        # For each word–tag pair, we normalize by the total count of the tag.
        for word, tag_dict in emission_counts.items():
            self.emission_prob[word] = {}
            for tag, count in tag_dict.items():
                denom = tag_counts[tag]
                if denom == 0:
                    self.emission_prob[word][tag] = 0.0
                else:
                    self.emission_prob[word][tag] = count / denom

    # Simplified model:
    # Treats each position independently and chooses, for each word w,
    #   argmax_t P(S = t) * P(W = w | S = t)
    #
    def simplified(self, sentence):
        predicted_tags = []

        for word in sentence:
            best_tag = None
            max_score = -float("inf")

            for tag in self.all_tags:
                prior = self.prior_prob.get(tag, self.min_prob)

                emission = self.min_prob
                if word in self.emission_prob and tag in self.emission_prob[word]:
                    emission = self.emission_prob[word][tag]

                score = math.log(prior) + math.log(emission)

                if score > max_score:
                    max_score = score
                    best_tag = tag

            predicted_tags.append(best_tag)

        return predicted_tags

    # HMM + Viterbi:
    #
    # Uses dynamic programming to find the most likely tag sequence:
    #   argmax_S P(S1) * Π_i P(Wi | Si) * Π_{i>1} P(Si | Si-1)
    #
    # v[t][tag]   = best log probability of any path ending at position t with tag "tag"
    # back[t][tag] = previous tag on the best path to (t, tag)
    #
    def hmm_viterbi(self, sentence):
        N = len(sentence)
        if N == 0:
            return []

        v = [{}]
        back = [{}]

        # Initialization for t = 0.
        word0 = sentence[0]
        for tag in self.all_tags:
            init = self.initial_prob.get(tag, self.min_prob)
            if init == 0:
                init = self.min_prob

            emit = self.min_prob
            if word0 in self.emission_prob and tag in self.emission_prob[word0]:
                emit = self.emission_prob[word0][tag]

            v[0][tag] = math.log(init) + math.log(emit)
            back[0][tag] = None

        # Recursion for t = 1..N-1.
        for t in range(1, N):
            v.append({})
            back.append({})
            word = sentence[t]

            for curr_tag in self.all_tags:
                max_trans_prob = -float("inf")
                best_prev_tag = None

                emit = self.min_prob
                if word in self.emission_prob and curr_tag in self.emission_prob[word]:
                    emit = self.emission_prob[word][curr_tag]
                log_emit = math.log(emit)

                for prev_tag in self.all_tags:
                    trans = self.transition_prob.get(prev_tag, {}).get(curr_tag, self.min_prob)
                    if trans == 0:
                        trans = self.min_prob
                    log_trans = math.log(trans)

                    prev_score = v[t - 1][prev_tag]
                    score = prev_score + log_trans

                    if score > max_trans_prob:
                        max_trans_prob = score
                        best_prev_tag = prev_tag

                v[t][curr_tag] = max_trans_prob + log_emit
                back[t][curr_tag] = best_prev_tag

        # Termination: choose the best tag at the final position.
        best_last_tag = None
        max_final_score = -float("inf")
        for tag in self.all_tags:
            if v[N - 1][tag] > max_final_score:
                max_final_score = v[N - 1][tag]
                best_last_tag = tag

        # Backtracking: recover the best path.
        best_path = [best_last_tag]
        curr_tag = best_last_tag
        for t in range(N - 1, 0, -1):
            prev = back[t][curr_tag]
            best_path.insert(0, prev)
            curr_tag = prev

        return best_path

    # This solve() method is called by label.py, so you should keep the interface the
    # same, but you can change the code itself.
    # It should return a list of part-of-speech labelings of the sentence, one
    # part of speech per word.
    #
    def solve(self, model, sentence):
        if model == "Simple":
            return self.simplified(sentence)
        elif model == "HMM":
            return self.hmm_viterbi(sentence)
        else:
            print("Unknown algo!")
