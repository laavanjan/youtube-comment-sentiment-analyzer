"""Step 9: watch the live API on Lambda and alert when something changes sharply.

    python -m src.pipeline.monitor

Compares the last 7 days with the 28 days before them:
- error rate: Lambda errors / invocations above 5%
- speed: 90th-percentile request time above 40 s (a new video takes about 15 s)
- label mix: any of negative / neutral / positive moving by more than 15 percentage points
  (only when both periods have at least 1,000 labels)
Exits with code 1 when there is an alert, so the GitHub Actions run fails and GitHub emails the
owner. To undo a bad model: python -m src.pipeline.champion rollback --reason "..."
"""
import json
import os
import sys
import time
from datetime import timedelta

from src.pipeline.store import REGION, utc_now

FUNCTION = os.environ.get("LAMBDA_FUNCTION", "yt-sentiment-api")
LOG_GROUP = f"/aws/lambda/{FUNCTION}"
MAX_ERROR_RATE, MAX_P90_MS, MAX_SHIFT, MIN_LABELS = 0.05, 40_000, 0.15, 1000
QUERY = 'filter event = "labels" | stats sum(neg) as neg, sum(neu) as neu, sum(pos) as pos'


def label_mix(logs, start, end, poll=time.sleep):
    q = logs.start_query(logGroupName=LOG_GROUP, startTime=int(start.timestamp()), endTime=int(end.timestamp()),
                         queryString=QUERY)
    while True:
        result = logs.get_query_results(queryId=q["queryId"])
        if result["status"] in ("Complete", "Failed", "Cancelled", "Timeout"):
            break
        poll(1)
    row = {f["field"]: float(f["value"]) for f in (result.get("results") or [[]])[0] if f.get("value")}
    return {k: int(row.get(k, 0)) for k in ("neg", "neu", "pos")}


def lambda_stats(cloudwatch, start, end):
    def stat(metric, **kwargs):
        points = cloudwatch.get_metric_statistics(
            Namespace="AWS/Lambda", MetricName=metric, Dimensions=[{"Name": "FunctionName", "Value": FUNCTION}],
            StartTime=start, EndTime=end, Period=int((end - start).total_seconds()), **kwargs)["Datapoints"]
        return points[0] if points else {}

    return {"invocations": int(stat("Invocations", Statistics=["Sum"]).get("Sum", 0)),
            "errors": int(stat("Errors", Statistics=["Sum"]).get("Sum", 0)),
            "p90_ms": round(stat("Duration", ExtendedStatistics=["p90"]).get("ExtendedStatistics", {}).get("p90", 0))}


def shares(mix):
    total = sum(mix.values())
    return {k: v / total for k, v in mix.items()} if total else None


def alerts(recent_stats, recent_mix, before_mix):
    found = []
    if recent_stats["invocations"] and recent_stats["errors"] / recent_stats["invocations"] > MAX_ERROR_RATE:
        found.append(f"error rate {recent_stats['errors'] / recent_stats['invocations']:.1%} "
                     f"(alert above {MAX_ERROR_RATE:.0%})")
    if recent_stats["p90_ms"] > MAX_P90_MS:
        found.append(f"90% of requests took up to {recent_stats['p90_ms'] / 1000:.1f} s "
                     f"(alert above {MAX_P90_MS / 1000:.0f} s)")
    if sum(recent_mix.values()) >= MIN_LABELS and sum(before_mix.values()) >= MIN_LABELS:
        now, before = shares(recent_mix), shares(before_mix)
        for k, name in (("neg", "negative"), ("neu", "neutral"), ("pos", "positive")):
            if abs(now[k] - before[k]) > MAX_SHIFT:
                found.append(f"{name} share moved from {before[k]:.0%} to {now[k]:.0%} "
                             f"(alert above {MAX_SHIFT:.0%} points)")
    return found


def main():
    import boto3

    end = utc_now()
    week, month_before = end - timedelta(days=7), end - timedelta(days=35)
    logs, cloudwatch = boto3.client("logs", region_name=REGION), boto3.client("cloudwatch", region_name=REGION)
    report = {"last_7_days": {**lambda_stats(cloudwatch, week, end), "labels": label_mix(logs, week, end)},
              "28_days_before": {"labels": label_mix(logs, month_before, week)}}
    report["alerts"] = alerts(report["last_7_days"], report["last_7_days"]["labels"],
                              report["28_days_before"]["labels"])
    text = "## API monitor\n\n" + ("\n".join(f"- **Alert:** {a}" for a in report["alerts"]) or "No alerts.") + \
           "\n\n```json\n" + json.dumps(report, indent=2) + "\n```\n"
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text)
    sys.exit(1 if report["alerts"] else 0)


if __name__ == "__main__":
    main()
