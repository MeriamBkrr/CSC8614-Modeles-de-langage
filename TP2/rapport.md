
# CSC 8614 — CI2: Fine-tuning a Language Model for Text Classification

## General Information

- **Name:** Meriam Boukraa
- **Python version:** 3.12.10
- **Operating System:** Windows 11 (64-bit)
- **PyTorch:** 2.9.1+cpu
- **Tiktoken:** 0.12.0
- **Pandas:** 2.3.3
- **TensorFlow:** 2.20.0
- **Environment:** Python virtual environment (.venv)
- **Installation command:** `pip install -r requirements.txt`
- **Random seed:** 123
- **Hardware:** CPU (CUDA unavailable)

## 1. Model Preparation

### Question 2 — Structure of `settings`

The object `settings` is a Python dictionary (`dict`) containing 5 keys:

- `n_vocab`: 50257 (vocabulary size)
- `n_ctx`: 1024 (context length)
- `n_embd`: 768 (embedding dimension)
- `n_head`: 12 (number of attention heads)
- `n_layer`: 12 (number of transformer layers)

These values describe the architecture and configuration of the original GPT-2 model.

### Question 3 — Structure of `params`

The object `params` is also a Python dictionary (`dict`) containing 5 main keys:

- `blocks`: transformer block parameters (stored as a list)
- `b`: bias parameters
- `g`: scaling parameters
- `wpe`: positional embedding weights
- `wte`: token embedding weights

The `blocks` value is a list containing the parameters of the transformer layers.

### Question 4 — GPT-2 Model Configuration

I created a configuration dictionary to adapt the original GPT-2 settings to the `GPTModel` implementation.

The parameters were mapped as follows:

- `n_vocab` → `vocab_size`
- `n_ctx` → `context_length`
- `n_embd` → `emb_dim`
- `n_head` → `n_heads`
- `n_layer` → `n_layers`

I also set `drop_rate` to 0.1 and `qkv_bias` to True.

Finally, I initialized the model, loaded the pre-trained GPT-2 weights and switched it to evaluation mode.

## 2. Data Preparation

### Question 5.1 — Shuffling the Dataset

We use `df.sample(frac=1, random_state=123)` to randomly shuffle the dataset before splitting it into training and test sets.

This prevents potential ordering bias and helps ensure that both sets contain a representative mixture of ham and spam messages.

The `random_state=123` parameter ensures reproducibility, meaning that the same shuffle is obtained each time the code is executed.

### Question 5.2 — Class Distribution

The training set contains 2,000 messages:

- Ham: 1,726 messages (86.3%)
- Spam: 274 messages (13.7%)

The dataset is clearly imbalanced, as ham messages represent the majority class.

This imbalance may cause the model to favor the majority class and fail to correctly identify spam messages. To address this issue, we can use class weights during training to give more importance to the minority class.

For performance reasons, the training set was reduced to 2,000 samples, while the test set retains all 1,115 samples.

### Question 6 — Creating the DataLoaders

I created two DataLoaders using a batch size of 16:

- `train_loader`: used for training, with `shuffle=True` to randomize the order of samples.
- `test_loader`: used for testing, with `shuffle=False` to preserve the order of samples.

Each input batch has a shape of `[16, 120]`, representing 16 messages with 120 tokens each. The corresponding target batch has a shape of `[16]`, containing one label per message.

The results confirm that the DataLoaders were created successfully.

### Question 7 — Number of Batches

The training dataset contains 2,000 samples, and the batch size is 16.

The total number of training batches is:

\[
\frac{2000}{16} = 125
\]

Therefore, the training process uses **125 batches per epoch**.

## 3. Fine-tuning

### Question 8.3 — Freezing the Internal Layers

We freeze the internal GPT-2 layers (`requires_grad=False`) to preserve the knowledge learned during pre-training.

This reduces the number of trainable parameters, decreases computational requirements and helps prevent overfitting, especially when working with a relatively small dataset.

Only the new classification head and the final LayerNorm are fine-tuned.

### Question 9 — Fine-tuning the Model

The fine-tuning process uses the AdamW optimizer with a learning rate of 5e-5 and a weight decay of 0.1.

To handle the class imbalance, class weights are applied to the cross-entropy loss:

- Ham weight: 1.0
- Spam weight: 6.2993

This gives more importance to correctly classifying spam messages.

The training loop consists of the following steps:

**Question 9.1 — Reset gradients**

`optimizer.zero_grad()` resets the gradients before each optimization step.

**Question 9.2 — Compute the loss**

`torch.nn.functional.cross_entropy(logits, targets, weight=class_weights)` calculates the weighted cross-entropy loss between the model predictions and the true labels.

**Question 9.3 — Backward pass**

`loss.backward()` computes the gradients of the loss with respect to the trainable parameters.

**Question 9.4 — Optimizer step**

`optimizer.step()` updates the trainable parameters using the calculated gradients.

**Question 9.5 — Calculate accuracy**

The `calc_accuracy()` function measures the overall accuracy and spam-specific accuracy on both the training and test datasets.

The first experiment was performed using one epoch and a batch size of 16.

### Question 10 — Training Loss and Model Performance

During the first epoch, the training loss generally decreased from 3.1666 to 0.9735, although some fluctuations occurred between batches.

This suggests that the model is learning from the training data.

However, the overall accuracy remained low:
- Training accuracy: 13.70%
- Test accuracy: 13.45%
- Spam accuracy: 100% on both datasets.

These results indicate that the model initially predicts spam for almost all messages. Although it successfully detects the spam messages, it fails to correctly classify ham messages.

Therefore, one epoch is not sufficient to obtain a satisfactory spam classification model.

### Question 11 — Additional Experiments

I performed an additional experiment by continuing the training for two more epochs.

The results were:

| Metric | Epoch 1 | Epoch 2 |
|---|---:|---:|
| Training accuracy | 81.20% | 85.60% |
| Test accuracy | 83.05% | 86.10% |
| Training spam accuracy | 61.31% | 0.00% |
| Test spam accuracy | 58.67% | 0.00% |

Although the overall accuracy increased, the spam detection accuracy dropped to 0% during the second epoch.

This indicates that the model became biased towards the majority class (ham) and failed to correctly identify spam messages.

Therefore, a higher overall accuracy does not necessarily mean better classification performance, especially with an imbalanced dataset.

### Question 12 — Testing on Custom Texts

I tested the fine-tuned model on two custom messages:

**Test 1 — Spam message**

"Congratulations! You have won a free iPhone. Click here to claim your prize now!"

Prediction: NOT SPAM

**Test 2 — Normal message**

"Hi, are we still meeting tomorrow at 10 AM? See you soon!"

Prediction: NOT SPAM

The model correctly classified the normal message but failed to identify the spam message.

This result confirms that the model has difficulty detecting spam after the additional training epochs. It appears to favor the majority class (ham).

## 4. Conclusion

In this practical assignment, I fine-tuned a pre-trained GPT-2 model for binary SMS classification (spam or ham).

I explored the model architecture, prepared the dataset, created DataLoaders, replaced the original output layer with a classification head and trained the model using weighted cross-entropy loss.

The experiments showed that class imbalance significantly affects model performance. Although the overall test accuracy reached 86.10%, the spam detection accuracy dropped to 0% after the second additional epoch.

The custom text tests confirmed that the model struggled to identify spam messages.

This practical assignment demonstrated that overall accuracy alone is not sufficient to evaluate an imbalanced classification problem. More experiments and hyperparameter tuning would be necessary to improve spam detection.
