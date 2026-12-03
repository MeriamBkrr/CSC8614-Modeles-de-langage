# TP1 – CI1: Language Models

- **Name:** Meriam Boukraa
- **Environment:** Google Colab
- **Installation command:** `!pip install -q transformers torch plotly scikit-learn`
- **Python version:** 3.13.16
- **Operating system:** Linux 6.6.159+ (x86_64, glibc 2.39)
- **PyTorch:** 2.14.1+cu130
- **Transformers:** 5.23.0
- **Plotly:** 5.24.1
- **Scikit-learn:** 1.6.1
- **GPU:** NVIDIA Tesla T4
- **Random seed:** Not applicable to this deterministic tokenization exercise.

---

## Exercise 1 – Discovering the GPT-2 Tokenizer

### 1. Tokenization

**Input sentence:**

`Artificial intelligence is metamorphosing the world!`

**Output:**

```text
['Art', 'ificial', 'Ġintelligence', 'Ġis', 'Ġmet',
 'amorph', 'osing', 'Ġthe', 'Ġworld', '!']
```

**Total number of tokens:** 10

**Explanation of the special prefix:**

GPT-2 uses a byte-level BPE tokenizer. The character `Ġ` represents a space preceding a token. It allows the tokenizer to preserve whitespace information during text processing. Tokens beginning with `Ġ` generally correspond to words preceded by a space. The first token of a sentence does not need this prefix.

### 2. Token IDs

**Token IDs:**

```text
[8001, 9542, 4430, 318, 1138, 37670, 2752, 262, 995, 0]
```

**Token details:**

| Token | ID | Remark |
|---|---:|---|
| `Art` | 8001 | Beginning of the first word |
| `ificial` | 9542 | Continuation of Artificial |
| `Ġintelligence` | 4430 | Leading space |
| `Ġis` | 318 | Leading space |
| `Ġmet` | 1138 | Beginning of metamorphosing |
| `amorph` | 37670 | Continuation of the word |
| `osing` | 2752 | End of the word |
| `Ġthe` | 262 | Leading space |
| `Ġworld` | 995 | Leading space |
| `!` | 0 | Punctuation |

**Explanation:**

Tokens are textual units produced by the tokenizer, whereas token IDs are numerical representations of these units in the model's vocabulary. Each token has a corresponding integer ID. GPT-2 uses these IDs as input because neural networks process numerical data rather than raw text.

Decoding individual IDs confirms that the original text fragments are preserved, including spaces and punctuation.

### 3. Observations about BPE tokenization

The following observations can be made from the results:

1. **Word splitting:** The word `Artificial` is divided into two tokens (`Art` and `ificial`), while `intelligence` is represented by a single token.
2. **Long words:** The word `metamorphosing` is divided into three sub-tokens (`Ġmet`, `amorph` and `osing`), showing that longer or less frequent words may require multiple units.
3. **Punctuation:** The exclamation mark `!` is represented as a separate token.
4. **Spaces:** The prefix `Ġ` indicates a preceding space and helps preserve word boundaries.

These observations illustrate the BPE principle: frequent character sequences are reused as vocabulary units, while less common words can be represented by combining smaller subword units. This allows the tokenizer to handle a wide variety of words without requiring every complete word to be stored in its vocabulary.

### 4. Tokenization of unusual words

**Input sentence:**

`GPT models use BPE tokenization to process unusual words like antidisestablishmentarianism.`

**Output:**

```text
['G', 'PT', 'Ġmodels', 'Ġuse', 'ĠB', 'PE', 'Ġtoken',
 'ization', 'Ġto', 'Ġprocess', 'Ġunusual', 'Ġwords',
 'Ġlike', 'Ġant', 'idis', 'establishment', 'arian',
 'ism', '.']
```

**Sub-tokens of `antidisestablishmentarianism`:**

```text
['Ġant', 'idis', 'establishment', 'arian', 'ism']
```

**Number of sub-tokens:** 5

**Explanation:**

The word `antidisestablishmentarianism` is divided into five sub-tokens instead of being represented as a single unit. This happens because BPE builds words from reusable subword sequences learned from the training data. Common fragments can be reused to represent less frequent or unfamiliar words. This approach makes the tokenizer more flexible and reduces the need for an extremely large vocabulary.

### 5. Execution screenshot

![GPT-2 tokenizer execution](img/ex1_tokenizer_output.png)


# Exercise 2: Positional Embeddings

## 1. Understanding positional embeddings

GPT-2 uses learned positional embeddings to provide information about the position of each token in a sequence.

The positional embedding matrix has a shape of **(1024, 768)**.

- **1024** represents the maximum number of token positions supported by the model.
- **768** represents the embedding dimension, meaning that each position is represented by a vector containing 768 numerical values.

The parameter `n_positions = 1024` defines the maximum context length of GPT-2. Therefore, the model can process sequences containing up to 1024 tokens.

## 2. PCA visualization of positions 0–50

PCA (Principal Component Analysis) is used to reduce the original 768-dimensional positional embeddings to two dimensions.

This dimensionality reduction makes it possible to visualize the embeddings in a 2D scatter plot while preserving as much information as possible.

For the first 50 positions, the first two principal components explain **85.35% of the total variance**.

### Visualization

![PCA visualization of the first 50 positions](img/ex2_positions_50.png)

### Observations

The scatter plot represents the first 50 positional embeddings in a two-dimensional space.

Each point corresponds to one token position, from 0 to 49. The coordinates are obtained by applying PCA to the original 768-dimensional vectors.

The visualization provides a simplified representation of the relationships between positions. Points located close to each other have more similar projections in the reduced space.

However, the 2D representation does not preserve all the original information. The first two principal components retain 85.35% of the variance.

## 3. PCA visualization of positions 0–200

The same PCA visualization was generated for the first 200 positions.

For this larger set, the first two principal components explain **82.55% of the total variance**.

### Visualization

![PCA visualization of the first 200 positions](img/ex2_positions_200.png)


### Comparison: positions 0–50 vs. positions 0–200

The visualization of the first 200 positions is more crowded than the one containing only 50 positions, because it includes four times as many points.

A nearly circular pattern can also be observed in the 200-position visualization. This suggests a possible geometric organization of positional embeddings in the reduced two-dimensional space.

The explained variance decreases from 85.35% to 82.55%, meaning that the first two principal components preserve slightly less information when more positions are considered.

### Hypothesis

The nearly circular pattern may suggest that positional embeddings follow a structured organization rather than being randomly distributed.

As the number of positions increases, this structure becomes more visible, although the visualization also becomes more crowded.

This may indicate that GPT-2 learns systematic relationships between token positions. However, the observed circular pattern is specific to the two-dimensional PCA projection and does not necessarily reflect the complete structure of the original 768-dimensional space.



# Exercise 3: Probabilities and Text Generation with GPT-2

## 1. Conditional probabilities of tokens

GPT-2 is an autoregressive language model. It predicts each token based on the tokens that precede it.

For the sentence:

**"Artificial intelligence is fascinating."**

The model assigns the following conditional probabilities:

| Token | Conditional probability |
|---|---:|
| ificial | 1.919726e-05 |
|  intelligence | 1.504471e-01 |
|  is | 1.954520e-01 |
|  fascinating | 6.503965e-04 |
| . | 1.773315e-01 |

The first token, "Art", is not included because there is no preceding token in the input sequence to predict it.

### Understanding the alignment

The model produces a logit vector at each input position. The logits at position t-1 are used to predict the token at position t.

This is because GPT-2 uses causal attention: at each position, the model can only use the current and previous tokens, never future tokens.

Therefore, the probability of observing token t is obtained from the probability distribution produced by the logits at position t-1:

P(token_t | tokens_0, ..., tokens_(t-1)).

This one-position shift is necessary because the model learns to predict the next token from the preceding context.

## 2. Log-probability and perplexity

For the original English sentence, the results are:

- Total log-probability: **-23.45499**
- Average negative log-probability: **4.69100**
- Perplexity: **108.96187**

### What does perplexity measure?

Perplexity measures how well a language model predicts a sequence of tokens.

It is calculated as the exponential of the average negative log-probability of the observed tokens.

A lower perplexity indicates that the model assigns higher probabilities to the actual tokens, meaning that the sequence is more predictable for the model.

A higher perplexity indicates greater uncertainty and lower prediction confidence.

Perplexity can be interpreted intuitively as the model's average number of plausible choices at each prediction step.

It is important to remember that perplexity measures how well a sequence fits the model's learned probability distribution, not its grammatical correctness directly.

## 3. Comparison of word orders

Two English sentences were compared:

- Original: "Artificial intelligence is fascinating."
- Reordered: "Artificial fascinating intelligence is."

### Results

| Sentence | Total log-probability | Perplexity |
|---|---:|---:|
| Original | -23.45499 | 108.96187 |
| Reordered | -42.16459 | 4595.89256 |

### Observations

The reordered sentence has a much lower log-probability and a considerably higher perplexity than the original sentence.

This indicates that GPT-2 considers the original word order much more likely.

The difference can be explained by grammatical structure and linguistic regularities learned during training.

The original sentence follows a familiar English structure, whereas the reordered sentence violates common grammatical patterns.

GPT-2 learns these regularities from its training distribution and assigns higher probabilities to sequences that resemble patterns frequently encountered during training.

## 4. Comparison with a French sentence

The French sentence analyzed was:

**"L'intelligence artificielle est fascinante."**

### Results

- Total log-probability: **-59.48145**
- Average negative log-probability: **5.94814**
- Perplexity: **383.04200**

### Comparison

| Sentence | Number of predicted tokens | Perplexity |
|---|---:|---:|
| English original | 5 | 108.96187 |
| English reordered | 5 | 4595.89256 |
| French | 10 | 383.04200 |

The French sentence has a higher perplexity than the original English sentence.

One possible explanation is that GPT-2 was trained primarily on English-language web data, making English patterns more familiar to the model.

Moreover, the tokenizer splits the French sentence into 11 tokens, compared with 6 tokens for the original English sentence. This results in a different number of prediction steps.

The comparison should therefore be interpreted carefully: perplexity is calculated per token, and tokenization can influence the results.

## 5. Next-token prediction

The model was given the following prefix:

**"Artificial intelligence is"**

The ten most probable next tokens are:

| Rank | Predicted token | Probability |
|---:|---|---:|
| 1 | a | 12.04471% |
| 2 | the | 5.25400% |
| 3 | not | 4.32377% |
| 4 | an | 3.09204% |
| 5 | now | 2.06190% |
| 6 | one | 1.89040% |
| 7 | also | 1.88039% |
| 8 | already | 1.71614% |
| 9 | becoming | 1.60631% |
| 10 | just | 1.42210% |

### Observations

The predicted tokens are generally plausible continuations of the prefix.

For example, "a" and "the" can naturally follow the expression "Artificial intelligence is".

The predictions also include adverbs and other words such as "not", "now" and "already".

The displayed tokens contain a leading space because GPT-2 uses byte-level BPE tokenization, where the special character Ġ represents a preceding space.

The model does not select a complete sentence at once. Instead, it assigns probabilities to possible next tokens based on the preceding context.



# Exercise 4: Exploring Text Generation Methods with GPT-2

## 1. Initialization and reproducibility

The GPT-2 model and its tokenizer were loaded using Hugging Face Transformers.

The prompt used for all experiments was:

**"The future of artificial intelligence is"**

The random seed was fixed to **42** for the initial experiment.

Fixing the seed makes stochastic generation more reproducible by controlling the random number generator. This allows experiments to be compared under more consistent conditions.

## 2. Greedy decoding

Greedy decoding selects the token with the highest probability at each generation step.

The three generations produced exactly the same output:

> The future of artificial intelligence is uncertain.
>
> "We're not sure what the future will look like," said Dr. Michael S. Schoenfeld, a professor of computer science at the University of California, Berkeley. "But we're not

### Observations

The three generations are identical because greedy decoding always selects the most probable next token.

Unlike sampling, it does not introduce randomness into the token selection process.

Therefore, repeating the generation with the same model and prompt produces the same result.

## 3. Sampling: Temperature, Top-k and Top-p

Sampling generates tokens randomly according to a probability distribution.

The following parameters were used:

- Temperature: **0.7**
- Top-k: **50**
- Top-p: **0.95**
- Seeds: **1, 2, 3, 4 and 5**

### Generated outputs

**Seed 1**

> The future of artificial intelligence is uncertain and it's important to keep in mind that AI may not always be the best solution for the human race.

**Seed 2**

> The future of artificial intelligence is being determined, but not yet determined in a way that is directly tied to human intelligence.

### Comparison with greedy decoding

Unlike greedy decoding, sampling produces different outputs for different random seeds.

The generated texts show greater diversity in vocabulary and sentence structure.

Most outputs remain understandable and related to the initial prompt, although some contain repetitions or incomplete ideas.

Temperature controls the randomness of the probability distribution. A lower temperature makes high-probability tokens more likely, while a higher temperature increases diversity.

Top-k restricts sampling to the 50 most probable tokens.

Top-p keeps the smallest set of tokens whose cumulative probability reaches 0.95. It dynamically adjusts the number of candidate tokens.

These techniques help balance diversity and coherence during text generation.

## 4. Repetition penalty

The repetition penalty was tested using the same seed (42) and the same sampling parameters.

### Without repetition penalty

**repetition_penalty = 1.0**

> The future of artificial intelligence is unknown."
>
> "It's really difficult to say," said CTO of Microsoft's AI division, Mark Shuttleworth. "But I think this is a good opportunity to address that."

### With repetition penalty

**repetition_penalty = 2.0**

> The future of artificial intelligence is unknown."
>
> . The present day, however it will be in the coming years and not at all distant from when AI (AI for Artificial Intelligence) becomes a reality?

### Observations

The repetition penalty reduces the probability of selecting tokens that have already appeared.

However, a high penalty can have undesirable side effects. In this experiment, the generated text became less natural and contained unusual punctuation and sentence structures.

This shows that reducing repetition does not necessarily improve the overall quality or coherence of the generated text.

## 5. Temperature comparison

Two temperature values were tested while keeping top-k = 50 and top-p = 0.95.

### Temperature = 0.1

> The future of artificial intelligence is uncertain.
>
> "We're not sure what the future will look like," said John D. Schmitt, a professor of computer science at the University of California, Berkeley.

### Temperature = 2.0

> The future of artificial intelligence is unknown."
>
> "They did really well." Kishin, wearing pink dress

### Observations

With a temperature of 0.1, the model strongly favors high-probability tokens. The result is relatively predictable and coherent.

With a temperature of 2.0, the probability distribution becomes flatter, allowing less likely tokens to be selected more frequently.

The resulting text is more diverse but less coherent and sometimes unrelated to the original context.

This illustrates the trade-off between coherence and diversity: low temperatures favor predictable outputs, while high temperatures encourage more creative but less reliable generations.

## 6. Beam search

Beam search was tested with **num_beams = 5** and a maximum length of 50 tokens.

### Generated output

> The future of artificial intelligence is in the hands of the next generation of scientists and engineers.
>
> The future of artificial intelligence is in the hands of the next generation of scientists and engineers.
>
> The future of artificial intelligence is in the hands of

### Comparison with other methods

Beam search explores several candidate sequences simultaneously and selects a sequence with a high overall probability.

Compared with greedy decoding, it considers multiple possible continuations instead of choosing only the locally most probable token at each step.

Compared with sampling, it is more deterministic and generally produces less diverse results.

In this experiment, the generated sequence is structured but repeats the same sentence. This illustrates that a high-probability sequence is not necessarily the most natural or varied one.

## 7. Effect of the number of beams on generation time

Beam search was tested with 5, 10 and 20 beams.

### Measured generation times

| Number of beams | Generation time |
|---:|---:|
| 5 | 0.4708 seconds |
| 10 | 0.5279 seconds |
| 20 | 0.5032 seconds |

### Observations

Increasing the number of beams generally increases the computational cost because the model must explore and evaluate more candidate sequences at each generation step.

In this experiment, 10 beams took slightly longer than 5 beams. However, 20 beams were marginally faster than 10 beams.

This small difference is likely due to measurement variability and GPU execution overhead. A single short measurement is not sufficient to establish a strict timing trend.

The generated output was identical for all three beam configurations. Therefore, increasing the number of beams did not improve the final result in this particular experiment.

Overall, beam search offers a systematic way to explore candidate sequences, but increasing the number of beams does not guarantee better text quality.

