"""Special tokens that structure training data and chat turns.

They get the last ids in the vocabulary, after the 256 bytes and all learned merges.
"""

BOS = "<|bos|>"  # start of every document
USER = "<|user|>"  # start of a user turn (Phase 5)
ASSISTANT = "<|assistant|>"  # start of an assistant turn (Phase 5)
END = "<|end|>"  # end of a turn; generation stops here

SPECIAL_TOKENS = [BOS, USER, ASSISTANT, END]
