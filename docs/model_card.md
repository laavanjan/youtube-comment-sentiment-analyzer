---
license: cc-by-sa-4.0
language:
- en
library_name: onnx
pipeline_tag: text-classification
base_model: cardiffnlp/twitter-roberta-base-sentiment-latest
datasets:
- AmaanP314/youtube-comment-sentiment
tags:
- sentiment-analysis
- youtube
- onnx
- int8
---

# YouTube comment sentiment (RoBERTa, 8-bit ONNX)

Labels English YouTube comments as negative, neutral or positive. It's the model behind the
YouTube Comment Sentiment Analyzer browser extension.

- `model_int8.onnx`: [cardiffnlp/twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest)
  fine-tuned on 60,000 comments from [AmaanP314/youtube-comment-sentiment](https://huggingface.co/datasets/AmaanP314/youtube-comment-sentiment),
  exported to ONNX and dynamically quantised to 8 bits (125 MB).
- `tokenizer.json` and the other tokenizer files: unchanged from the base model.

Outputs are logits for `0` negative, `1` neutral, `2` positive. Before tokenising, replace
`@usernames` with `@user` and links with `http`, as in training. Inputs are truncated to 128 tokens.

## Results

On 500 comments from held-out videos, labelled by hand (macro F1, 95% bootstrap interval):

| Model | Macro F1 | Negative recall |
|---|---|---|
| This model (8-bit ONNX) | 0.771 [0.733–0.807] | 0.824 |
| Same model, full size | 0.776 [0.739–0.810] | 0.845 |
| Cardiff base model, not fine-tuned | 0.785 [0.748–0.819] | 0.791 |
| LightGBM + TF-IDF trained on Reddit | 0.450 [0.404–0.493] | 0.246 |

Fine-tuning made no clear difference to macro F1 on the hand labels, but caught more negative
comments. On 5,000 validation comments, labelled by the dataset, it scored 0.763 macro F1.

## Limitations

- English only. Sarcasm, jokes and political commentary are often misread.
- The dataset's labels agree with the hand labels on only 75% of comments, so the model partly
  learned the dataset's labelling style.
- Speed on a CPU: about 23 s for 500 typical comments on 2 laptop threads (Intel i5-8250U).

## Licence and credits

CC BY-SA 4.0, because the training data is CC BY-SA 4.0. The base model is by Cardiff NLP
(CC BY 4.0) and the dataset by AmaanP314.
