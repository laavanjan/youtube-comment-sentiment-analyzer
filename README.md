# YouTube Comment Sentiment Analyzer

A browser extension that reads the latest 500 comments on a YouTube video and shows how positive, neutral and negative they are, using a RoBERTa model fine-tuned on YouTube comments and served from a small Flask API.

## Demo

![The extension analysing the latest 500 comments on a YouTube trailer](docs/demo.gif)

## Results

Four models were scored once on **500 YouTube comments labelled by hand by the author**. The comments come from videos that no model was trained on (`results/comparison.md`). Square brackets are 95% bootstrap confidence intervals. With 500 comments they're wide, so gaps of a few points may be chance.

| Model | Macro F1 | Accuracy | Negative recall | Size |
|---|---|---|---|---|
| LightGBM + TF-IDF, trained on Reddit (the original app) | 0.450 [0.404–0.493] | 0.460 | 0.246 | 3.9 MB |
| Cardiff RoBERTa, not fine-tuned | 0.785 [0.748–0.819] | 0.784 | 0.791 | 499 MB |
| Fine-tuned RoBERTa | 0.776 [0.739–0.810] | 0.780 | 0.845 | 499 MB |
| **Fine-tuned RoBERTa, 8-bit ONNX (served)** | **0.771 [0.733–0.807]** | **0.774** | **0.824** | **125 MB** |

- **The original LightGBM model doesn't transfer from Reddit to YouTube.** Every RoBERTa model beats it by more than 0.26 macro F1, even at the low end of the intervals.
- **Fine-tuning made no clear difference to macro F1** on the hand labels (−0.009, interval −0.044 to +0.026), **but caught more negative comments** (+0.054 recall, interval 0.000 to +0.107) (`results/comparison_extra.json`).
- **The 8-bit model is within 0.005 macro F1 of the full-size model** and agrees with it on 96.4% of comments, at a quarter of the size.
- About half the best model's mistakes are on comments where the hand label and the dataset's label disagree. The rest are mostly sarcasm, jokes and implied negativity (`results/error_patterns.md`).

**Speed** (`results/onnx_benchmark.json`): 500 typical comments take **3.95 s** through the API in Docker on an AWS `c7i-flex.large` (2 vCPUs, 4 GB). On an older laptop CPU (Intel i5-8250U, 2 threads) they take about 15 s.

## Architecture

```mermaid
flowchart LR
    subgraph Browser
        EXT["Extension popup<br/>(yt-chrome-plugin-frontend)"]
    end
    YTAPI["YouTube Data API v3"]
    subgraph Server["Flask API (flask_api/main.py)"]
        API["/analyze_video<br/>/predict_with_timestamps<br/>/generate_chart<br/>/generate_wordcloud<br/>/generate_trend_graph"]
        SWITCH{"SENTIMENT_BACKEND"}
        ONNX["Fine-tuned RoBERTa<br/>8-bit ONNX, CPU"]
        LGBM["LightGBM + TF-IDF"]
    end
    HF[("Hugging Face<br/>model repo")]

    EXT -- "latest 500 comments<br/>(your own key)" --> YTAPI
    EXT -- "comments + timestamps,<br/>or just the video ID" --> API
    API -. "server's key, cached,<br/>rate-limited" .-> YTAPI
    API -- "labels, PNG charts" --> EXT
    API --> SWITCH
    SWITCH -- "onnx" --> ONNX
    SWITCH -- "lightgbm" --> LGBM
    HF -. "download + SHA-256 check" .-> ONNX
```

There are two ways to get the comments:

- **Your own key**, entered in the extension's options: the extension fetches the comments itself, and the key never leaves your browser.
- **No key**: the extension sends only the video ID to `POST /analyze_video`, and the server fetches the comments with its own key (`YOUTUBE_API_KEY`). To protect the server's quota, results are cached per video for an hour, each address can analyse 20 new videos an hour, and the server stops at 9,000 YouTube units a day. All of these are settings in `.env.example`.

The API labels the comments in batches of 32, sorted by length, and draws the charts. Labels are −1 (negative), 0 (neutral) and 1 (positive).

## Quick start

### Try it without running anything

**In the browser:** open the [dashboard](https://dyhnvm54tvnifpxmcwkxmji3tu0guqgi.lambda-url.us-east-1.on.aws/), paste a YouTube link and click **Analyse**. It shows the sentiment mix, comments over time (hover a column for its numbers, or open the table), the most used words, and every comment with filters and search. The address changes to `?v=<video id>`, so a result can be shared.

**As an extension:** the extension uses a hosted copy of the API on AWS Lambda by default, with the server's own YouTube key, so you need no key or server of your own:

1. Download this repository (Code → Download ZIP) and unzip it.
2. Open `chrome://extensions` (or `edge://extensions`), turn on **Developer mode**, click **Load unpacked** and choose the `yt-chrome-plugin-frontend` folder.
3. Open a YouTube video and click the extension's icon.

The first video after a quiet spell takes about 30 s while Lambda starts; after that a new video takes about 15 s, and one analysed in the last hour comes back at once. Each address can analyse 20 new videos an hour. The hosted API may be taken down at any time; then run your own as below.

### Run it yourself

You need Git, plus either Docker or Python 3.11. You also need Chrome or Edge, and a YouTube Data API v3 key (step 3).

#### 1. Get the code

```bash
git clone https://github.com/laavanjan/youtube-comment-sentiment-analyzer.git
cd youtube-comment-sentiment-analyzer
```

#### 2. Start the API

**With Docker** (downloads the model and checks its hash while building):

```bash
docker build -t yt-sentiment-api .
docker run --rm -p 127.0.0.1:5000:5000 yt-sentiment-api
```

**Or with Python 3.11:**

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements-api.txt
python -m nltk.downloader stopwords wordnet
python -m scripts.download_model
```

Then start it with the RoBERTa model:

```bash
# macOS/Linux
SENTIMENT_BACKEND=onnx python -m flask_api.main
```

```powershell
# Windows PowerShell
$env:SENTIMENT_BACKEND="onnx"; python -m flask_api.main
```

Open http://127.0.0.1:5000/health. It should show `"backend": "onnx"`. Without `SENTIMENT_BACKEND=onnx`, the API uses the original LightGBM model, which needs no download. Other settings are in `.env.example`; copy it to `.env` to change them.

#### 3. Load the extension

1. In the [Google Cloud console](https://console.cloud.google.com/), create a project, enable the **YouTube Data API v3**, and create an API key (APIs & Services → Credentials). Restricting the key to that API is safer. Either keep the key for step 3, or give it to the server instead: put `YOUTUBE_API_KEY=...` in a `.env` file in the repo root (Git ignores it), or pass `-e YOUTUBE_API_KEY=...` to `docker run`.
2. Open `chrome://extensions` (or `edge://extensions`), turn on **Developer mode**, click **Load unpacked** and choose the `yt-chrome-plugin-frontend` folder.
3. Open the extension's **Details → Extension options**. Paste your API key, or leave it empty if the server has one. Set the API address to `http://127.0.0.1:5000` to use the API you just started, and save. (Left empty, the address is the hosted API: see below.)
4. Open a YouTube video and click the extension's icon.

### Tests and the training pipeline

```bash
pip install -r requirements-train.txt   # on Linux, install CPU-only PyTorch first (see the file)
pytest                                   # also runs the extension's JavaScript tests (needs Node.js)
dvc repro                                # rebuilds the LightGBM model
```

Deploying on one EC2 server, with HTTPS, a budget alert and clean-up steps, is described in [docs/deploy_aws.md](docs/deploy_aws.md). To pay only when it is used, the same image also runs on AWS Lambda: see [docs/deploy_lambda.md](docs/deploy_lambda.md). There a new video takes 14–16 s instead of 8.7 s, plus about 15 s after a quiet period, but an idle month costs about nothing.

## How the model was built

1. **Data.** The [YouTube comment dataset](https://huggingface.co/datasets/AmaanP314/youtube-comment-sentiment) has 1,032,225 comments. Removing the dataset's synthetic `_aug` rows, empty comments and duplicates leaves 841,176. The comments are split **by video**, using a hash of the video ID, so no video appears in two splits. Non-English comments are dropped with py3langid. Then the script samples 60,000 balanced training comments from 3,618 videos, 5,000 validation comments from 453 videos, and 5,000 test comments from 418 videos (`results/data_report.json`, `src/youtube_data.py`).
2. **Hand-labelled test set.** The author labelled 500 test comments by hand, following [docs/labelling_guide.md](docs/labelling_guide.md). The author's labels agree with the dataset's labels on 74.8% of comments (Cohen's kappa 0.622; `results/human_labels_check.json`). These comments were used once, at the end, to score the four models.
3. **Fine-tuning.** `cardiffnlp/twitter-roberta-base-sentiment-latest` was fine-tuned for up to 3 epochs on a Colab T4 GPU (learning rate 2e-5, batch 32, label smoothing 0.1). Settings were chosen on the validation split, where the best epoch (2) scored 0.762 macro F1, against 0.697 before fine-tuning (`results/finetune_val.json`, [notebooks/9_finetune_roberta.ipynb](notebooks/9_finetune_roberta.ipynb)).
4. **Export.** The model was exported to ONNX and dynamically quantised to 8 bits: 125 MB, with validation macro F1 0.763 (`results/onnx_int8_val.json`). It's published on [Hugging Face](https://huggingface.co/Laavanjan/youtube-comment-sentiment-roberta-onnx), and `scripts/download_model.py` checks its SHA-256.
5. **Serving.** The API runs the model with ONNX Runtime on the CPU, with no PyTorch. Sorting batches by token count, rather than by characters, halved the padding: 15,040 tokens processed instead of 26,272 for 500 comments. That brought the AWS time from 9.7 s to 3.95 s.

The original Reddit experiments (notebooks 1–8) that led to the LightGBM model are described in [docs/experiments.md](docs/experiments.md). That model scores 0.766 macro F1 on its own Reddit test set (`results/lightgbm_reddit.json`).

## Continuous training

Every week GitHub Actions collects new comments from popular videos, has Gemini label the ones the model is least sure about, and retrains when there are enough labels. A new model goes live only if it beats the current one on the dataset's test split, and it can be rolled back. See [docs/continuous_training.md](docs/continuous_training.md).

The first run (17 Dec 2026, forced with only 264 labels) didn't beat the live model: macro F1 0.740 against 0.752 on the 5,000-comment test split, so the live model was kept.

## Limitations

- **English only.** Non-English and mixed-language comments that get past the language filter are often misread.
- **The training labels were partly written by AI.** The dataset was labelled with AI models such as Gemini, plus manual validation. Fine-tuning taught the model that labelling style: on the 500 test comments, its macro F1 against the dataset's labels rose from 0.705 to 0.755, but against the hand labels it didn't rise (0.785 to 0.776).
- **Sarcasm is hard.** Jokes, irony and political jabs are often misread (`results/error_patterns.md`).
- **The score measures the mood of the comments, not whether people liked the video.** A video about a sad event can be well liked but get mostly negative comments.
- **Only the latest 500 top-level comments are read.** Replies aren't included.
- **Batch effects.** The 8-bit model sets its rounding scale per batch, so about 4% of labels can change depending on which comments share a batch. Validation macro F1 moves between 0.754 and 0.762. The test-set numbers above were measured with the earlier batching. Setting `ONNX_BATCH_SIZE=1` gives every comment a fixed label, but takes 5.4 s for 500 comments on the AWS server.
- **500 test comments is a small test set.** Differences under about 0.04 macro F1 can't be told apart from chance.

## Licence and credits

The code is released under the [MIT licence](LICENSE). The fine-tuned model is released separately, on Hugging Face, under CC BY-SA 4.0 (see below). The datasets keep their own licences.

- Base model: [cardiffnlp/twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) by Cardiff NLP (CC BY 4.0).
- YouTube data: [AmaanP314/youtube-comment-sentiment](https://huggingface.co/datasets/AmaanP314/youtube-comment-sentiment) by Amaan Poonawala (CC BY-SA 4.0). The fine-tuned model is therefore released under CC BY-SA 4.0.
- Reddit data for the LightGBM model: [Himanshu-1703/reddit-sentiment-analysis](https://github.com/Himanshu-1703/reddit-sentiment-analysis).
