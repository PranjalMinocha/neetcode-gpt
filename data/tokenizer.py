from typing import List

class Solution:
    def get_merges(self, corpus: str, num_merges: int) -> List[List[str]]:
        # 1. Split corpus into a list of individual characters
        tokens = list(corpus)
        merges = []
        # 2. For each merge step:
        for _ in range(num_merges):
        #    a. Count frequency of all adjacent token pairs
            freq = {}
            for i in range(len(tokens)-1):
                pair = (tokens[i], tokens[i+1])
                freq[pair] = freq.get(pair, 0) + 1
            
            print(freq)
            max_freq, merged = 0, ""
        #    b. Find the most frequent pair (break ties lexicographically)
            for pair in freq:
                if freq[pair] > max_freq:
                    max_freq = freq[pair]
                    merged = (pair[0], pair[1])
                elif freq[pair] == max_freq and pair < merged:
                    merged = (pair[0], pair[1])
        #    c. Merge all non-overlapping occurrences left to right
            i = 0
            while i < len(tokens):
                if tokens[i] == merged[0] and tokens[i+1] == merged[1]:
                    tokens[i] = tokens[i] + tokens[i+1]
                    del tokens[i+1]
                i += 1
        #    d. Record the merge as [token_a, token_b]
            merges.append(list(merged))
        # 3. Return the list of merges performed
        return merges
