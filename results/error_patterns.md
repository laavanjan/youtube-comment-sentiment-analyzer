# Error patterns and notes on the comparison

This explains the numbers in `comparison.md`, `comparison.json` and `comparison_extra.json`.

## What the comparison shows

- **LightGBM doesn't transfer to YouTube.** Trained on Reddit, it gets macro F1 0.450 on these comments (0.766 on its own Reddit test set). It misses most negative comments (recall 0.246) and labels many comments neutral. Every RoBERTa model beats it by more than 0.26 macro F1, even at the low end of the 95% interval.
- **Fine-tuning didn't improve macro F1 on your labels.** The fine-tuned model scored 0.776 and the Cardiff model it started from scored 0.785. The paired difference is −0.009, with a 95% interval of −0.044 to +0.026, so there's no real difference either way.
- **Fine-tuning did help with negative comments.** Negative recall went from 0.791 to 0.845, a gain of +0.054 (95% interval 0.000 to +0.107). That's borderline evidence that the fine-tuned model catches more negative comments, and negative recall is one of the project's two main metrics. It paid for this with lower neutral recall (0.688 against 0.734).
- **Fine-tuning taught the dataset's labelling style.** Scored against the dataset's own labels on the same 500 comments, the fine-tuned model wins clearly (0.755 against 0.705). Your labels agree with the dataset's only 74.8% of the time, so part of what fine-tuning learned was how the dataset labels comments, not how you do.
- **The 8-bit ONNX model passes.** Its macro F1 is 0.0048 below the full-size model (target: within 0.01), it agrees with it on 96.4% of comments, and it's 4× smaller (125 MB).

## Patterns in the best model's mistakes

The best model by macro F1 is the Cardiff model without fine-tuning, with 108 mistakes. `comparison.md` lists a random sample of 20 by `id`.

1. **Ambiguous comments.** Half of the 108 mistakes (54) are on comments where your label and the dataset's label disagree. Across all 500 comments, the labels disagree on only 25%. In the sample, these are ids 113, 176, 242, 339, 345, 347 and 369. Many of these "mistakes" are comments that two careful labellers would also split on.
2. **Sarcasm, jokes and political commentary.** Id 225 is a joke at Trump's expense and id 493 is a jab at a debate ("This is a comedy central debate"); both are labelled neutral. Id 348 calls a put-down "brutal" as praise, and the model reads it as negative. Id 347 mocks a political talking point. The model reads the surface words, not the intent.
3. **Long arguments where the negativity is implied.** Ids 45 and 113 argue a point at length without strongly negative words, so the model labels them neutral.
4. **Laughing emoji and excitement.** Id 345 ("McDonald 🤣😂") is labelled neutral even though laughing usually means enjoyment (labelling rule 5). Ids 22 ("Bro went flying") and 303 ("The balloon is so MASSIVE") are excited but don't state an opinion, and the model calls them positive.
5. **Requests and technical questions.** Id 354 is a polite request, which the rules call neutral, and the model calls positive. Id 417 is a technical question that mentions "one mistake", and the model calls it negative. Id 270 is labelled negative, probably because it mentions breaking community guidelines.
6. **Non-English comments.** Id 3 (Spanish, "Q máquina") and id 43 (Hindi written in Latin letters) are labelled neutral. The model is English-only, and short comments like these pass the language filter.

## What this means for the next phases

- Choose the model to serve on **negative recall as well as macro F1**. On macro F1 the two RoBERTa models are tied. The fine-tuned model is the better choice if missing negative comments matters most, which it does for this app.
- **Speed is the main risk for Phase 4.** On this laptop's CPU, with 2 threads, the 8-bit model took 24.0 s for the 500 test comments, and the full-size models about 37 s. The target is under 5 s. These comments are short (median 21 tokens, only 1.6% hit the 128-token limit), so length isn't the cause. A model of this size simply needs about that much computation on two cores without newer int8 CPU instructions. Phase 4 has to measure on the real server type, and may need a server CPU with VNNI, a smaller model or a looser target.
- With 500 test comments, differences smaller than about 0.04 macro F1 can't be told apart from chance. Labelling more test comments would narrow the intervals.

## Notes on this run

- The test set was scored in one run of `scripts/compare_models.py`. An earlier attempt crashed when it loaded the ONNX model, because pyarrow loaded an older Microsoft C++ runtime first, and it saved nothing. The rerun used the same code and models apart from the import-order fix. No settings were chosen based on test results.
- The fine-tuned weights came from `checkpoint-3750`, the best epoch. `model.safetensors` never finished uploading to Google Drive from Colab. I checked the checkpoint by reproducing Colab's 5,000 validation predictions on the CPU, and 99.98% of them were identical (fp16 on GPU against fp32 on CPU).
- Timings are the median of 3 runs after a warm-up, on an Intel 8th-generation laptop CPU limited to 2 threads (see `comparison.json`). They aren't server numbers.
