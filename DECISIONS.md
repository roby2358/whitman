# Whitman design decisions

- **Use whole words.** Preserve unknown positions and poem boundaries. Keep the construction, development and evaluation poems separate.
- **Use one corpus.** Pool verse and grounding statements before choosing the vocabulary. Every count, writer and forecast uses this same pool. Reset context at each poem or statement.
- **Separate selection from allocation.** A shift in the distribution of endings qualifies a history. Each known position in that history receives equal distinction credit. See [relevance](RELEVANCE.md).
- **Compile twice.** First obtain association scores from fixed offsets. Then use those scores and three local writers to derive one shared space. Keep the second projection for association and the four fitted forecasts needed at runtime.
- **Protect retrieval during invention.** Only redistribute probability among absent words. Preserve every visible word’s probability before sampling.
- **Measure prediction and expression separately.** [Evaluation](evaluate.py) measures word probabilities. [Criteria](CRITERIA.md) describe how to test whether a continuation expresses a consequential distinction.
