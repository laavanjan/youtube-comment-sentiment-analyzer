# Continuous training pipeline (Phase 6)

The model retrains itself on new YouTube comments, and the live model is replaced only when the
new one scores better on the same test. Everything runs on GitHub Actions (free for a public repo)
with data and models in one S3 bucket. The code is in [`src/pipeline`](../src/pipeline).

```mermaid
flowchart TD
    A["1. Collect<br/>weekly, Mon"] --> B["2-3. Check, then label<br/>the least certain with Gemini"]
    B --> C{"4. Enough labels?<br/>weekly check, Tue"}
    C -->|No| W[Wait]
    C -->|Yes| D["5. Fine-tune on CPU<br/>new labels + 3x old data"]
    D --> E["6. 8-bit ONNX, compare<br/>with the live model"]
    E --> F{"7. Passes every rule?"}
    F -->|No| K[Keep the live model]
    F -->|Yes| G["8. New champion,<br/>Lambda reloads"]
    G --> H["9. Monitor<br/>weekly, Wed"]
    H -->|Problem| R["Roll back"]
```

## What runs when

| Workflow | When | What it does |
|---|---|---|
| `pipeline-collect.yml` | Mondays 03:00 UTC | Fetches up to 100 recent comments from each of 20 popular US videos (about 21 YouTube units), checks them, and has Gemini label the 300 the live model is least sure about |
| `pipeline-retrain.yml` | Tuesdays 04:00 UTC | Trains when there are 1,000 new labels, or 200 and 28 days since the last run. Compares and maybe promotes |
| `pipeline-monitor.yml` | Wednesdays 05:00 UTC | Checks the live API's errors, speed and label mix; the run fails (and GitHub emails you) on an alert |
| `pipeline-rollback.yml` | By hand | Puts the previous model back |

Every workflow can also be started by hand from the repository's **Actions** tab. Retraining has
two switches there: *force* (train with as few as 20 labels) and *promote* (off = compare only).

## The steps

1. **Collect** (`collect.py`). Only the comment text, video ID and dates are stored: no usernames
   or channel IDs. Files go to `comments/` in the bucket.
2. **Check** (`datacheck.py`). The public dataset's rules: `@names` become `@user`, links become
   `http`, and empty, mostly non-English and duplicate comments are dropped (also against everything
   labelled before). This runs before labelling, so no Gemini quota is spent on comments that would
   be thrown away.
3. **Label** (`label.py`, `gemini.py`). The live model scores every comment; the 300 it is least
   sure about (lowest top probability) go to Gemini in batches of 25. Gemini answers with a label and
   a confidence; "low" answers are left out. Only Gemini's labels are used for training.
4. **Decide whether to train** (`retrain.py`). See the table above.
5. **Train** (`retrain.py`) on the GitHub runner's CPU, starting from the live model's full-precision
   weights: the new labels plus 3 times as many comments from the dataset's train split (balanced by
   class), so the model doesn't forget what it knew. 1 epoch, learning rate 1e-5, batch size 16, label
   smoothing 0.1: notebook 9's settings with a lower learning rate. Comments that also appear in the
   test split are removed first.
6. **Convert and compare** (`retrain.py`, `evaluate.py`). Export to 8-bit ONNX exactly as notebook 9
   did, then score the new and live models on the dataset's test split (5,000 comments).
7. **Promotion rules** (`evaluate.py`), all of which must pass:

   | Check | Rule |
   |---|---|
   | Macro F1 | At least 1 point higher than the live model |
   | Recall on negative comments | No lower than the live model |
   | Speed | At most 10% slower than the live model on 500 comments, on the same machine |
   | API test | The API loads the new model and `/predict` returns valid labels |

8. **Deploy** (`champion.py`). The new version's files go to `models/<version>/` with SHA-256 hashes,
   `models/champion.json` is updated, and the Lambda function's description is changed, which makes
   Lambda start fresh copies. The API reads `champion.json` at start-up (`CHAMPION_URI`) and checks
   every hash. A rejected model is only recorded in `models/runs/`.
9. **Monitor** (`monitor.py`). The API logs each answer's label mix; once a week the last 7 days are
   compared with the 28 days before. Alerts: error rate above 5%, 90th-percentile time above 40 s, or
   a sentiment's share moving more than 15 points (with at least 1,000 labels in each period).

**Rollback:** run *Pipeline - roll back the model* from the Actions tab, or
`python -m src.pipeline.champion rollback --reason "..."`. `python -m src.pipeline.champion show`
prints the live version and its history.

## Changes from the original plan

The plan is `continuous-training-pipeline.md`. These parts differ, for the reasons given:

| Plan | Built | Why |
|---|---|---|
| Nova 2 Lite on Amazon Bedrock labels comments | Google Gemini API (free tier) | The AWS Free plan account's daily Nova allowance is 0 and can't be raised by request |
| SageMaker GPU training | GitHub Actions CPU | SageMaker training quota is 0 for every machine type on the Free plan. CPU is slower but free |
| Test on the hand-labelled set | Test on the dataset's test split | The hand-labelled set was used once, in Phase 3, and is kept unused |
| 500 comments in under 5 s on the live server | At most 10% slower than the live model | On Lambda the live model itself takes about 11 s, so no model could pass |
| MLflow `champion` alias | `models/champion.json` in S3 | No MLflow server is hosted; the API on Lambda can read S3 directly |
| DVC versions the data | Each version's manifest records the label files (with hashes), the dataset revision and the replay seed | Collected comments must be deleted within 30 days, so DVC couldn't restore them anyway |

## First run (2026-12-17)

Run `20261217-1700` on GitHub Actions, started by hand with **force** (264 Gemini labels, below the
1,000 a scheduled run waits for), plus 792 replayed rows from the dataset's training split:
66 steps on CPU; the whole job took 6.5 minutes.

| On the dataset's test split (5,000 comments) | v1 (live) | Candidate |
|---|---|---|
| Macro F1 | 0.7518 | 0.7403 |
| Accuracy | 0.7548 | 0.7470 |
| Negative recall | 0.8162 | 0.7822 |
| Neutral recall | 0.6775 | 0.6088 |
| Positive recall | 0.7743 | 0.8376 |
| Seconds for 500 comments | 4.254 | 4.265 |

It failed two rules (macro F1 at least 0.01 higher; negative recall no lower), so v1 stayed live
and nothing was uploaded. The candidate leaned towards positive: 143 of the 264 labels were
positive, all from comments the model was least sure about, and one small batch moved it too far.
This is the pipeline working as intended; a scheduled run waits for 1,000 labels.

## YouTube's 30-day rule

A bucket rule deletes everything under `comments/` and `labels/` 29 days after it was written.
Training only uses what is still there, so every model is trained on at most the last 29 days of
collected comments plus the public dataset. Model weights trained on them are kept.

Still open (you accepted the risk when starting this phase): whether YouTube's rule on derived data
(Developer Policies III.E.4.h) allows training a model on comments; and whether Gemini's terms allow
using its answers to train another model. Neither has been confirmed with YouTube or Google.
On Gemini's free tier, Google may also use what is sent (public comment text, with @names replaced)
to improve its products.

## Costs

| Item | Cost |
|---|---|
| GitHub Actions | Free (public repository) |
| YouTube Data API | About 21 units a week of the free 10,000 a day |
| Gemini API | Free tier: 12 requests a week |
| S3 | About 0.6 GB per model version: about 0.015 USD a month each |
| Lambda | Each promotion starts fresh copies: one extra cold start each |

## Setup (already done for this repository)

```bash
B=yt-sentiment-pipeline-<account-id>
aws s3api create-bucket --bucket $B
# Lifecycle: expire comments/ and labels/ after 29 days (see the bucket's lifecycle rules)
# GitHub OIDC provider + role yt-sentiment-github-pipeline, trusted only for
#   repo:<owner>/<repo>:ref:refs/heads/main, and the ID form GitHub now sends,
#   repo:<owner>@<owner-id>/<repo>@<repo-id>:ref:refs/heads/main (the exact prefix is at
#   GET /repos/<owner>/<repo>/actions/oidc/customization/sub). Allowed: this bucket, the two parameters below,
#   update the Lambda function, read its logs and metrics
# Keys, as SecureString parameters (put the value in a file, not on the command line):
#   /yt-sentiment/youtube-api-key   /yt-sentiment/gemini-api-key
# The Lambda role may read models/* from the bucket, and the function has
#   CHAMPION_URI=s3://$B/models/champion.json
```

To run a step on your own computer, sign in to AWS (`aws login`; Python then also needs
`pip install "botocore[crt]"`), set `PIPELINE_BUCKET`, and put the keys in `.env` as
`YOUTUBE_API_KEY` and `GEMINI_API_KEY`.
