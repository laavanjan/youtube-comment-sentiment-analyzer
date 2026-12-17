# Running the API on AWS Lambda (pay only when used)

An EC2 server costs money every hour it runs, even with nobody using it (about 67 USD a month
for a `c7i-flex.large` with its disk and IP). On Lambda the same Docker image runs only while a
request is being handled, so an idle month costs about nothing, and Lambda gives you an HTTPS
address without a domain.

[`Dockerfile.lambda`](../Dockerfile.lambda) adds the
[AWS Lambda Web Adapter](https://github.com/awslabs/aws-lambda-web-adapter) to the normal image.
The adapter turns each Lambda request into an ordinary HTTP request to gunicorn, so the Flask app
doesn't change.

## Measured (17 December 2026, us-east-1, 3008 MB)

| | Lambda | EC2 `c7i-flex.large` |
|---|---|---|
| New video, 500 comments, fetched with the server's key and labelled | 14–16 s (11–16 s billed) | 8.7 s |
| Same video again (cache) | 1–2 s | 1–2 s |
| First request after a quiet period (cold start) | about 15–17 s extra | none |
| Cost when idle | about 0 | about 67 USD a month |

Times are seen from Sri Lanka, so they include the trip to the US. Lambda's CPUs are slower than
the `c7i-flex`'s for this 8-bit model. 3008 MB is the most memory a new account's functions may
have (more memory brings more CPU); the API uses under 1 GB.

**Cost.** A new video bills about 35–50 GB-seconds. Lambda's free allowance of 400,000 GB-seconds and
1 million requests a month covers several thousand analyses; after that, each costs about 0.0008 USD.
The image in ECR costs a few cents a month.

**Limits.** Each Lambda copy keeps its own cache and per-address counts in memory, and AWS starts
up to 10 copies at once on a new account, so in the worst case the limits are 10 times looser
than on one server. The server's daily cap on YouTube units is per copy too; Google's own quota
still stops everything at 10,000 units a day, which costs nothing.

## 1. Build and push the image

The image is built for x86-64. Building on an EC2 server (or any x86-64 machine with Docker) is
fastest, because the push to ECR stays inside AWS.

```bash
aws ecr create-repository --repository-name yt-sentiment-api
REG=<account-id>.dkr.ecr.us-east-1.amazonaws.com
aws ecr get-login-password | docker login --username AWS --password-stdin $REG

docker build -t yt-sentiment-api .
docker build --provenance=false -f Dockerfile.lambda -t $REG/yt-sentiment-api:lambda .
docker push $REG/yt-sentiment-api:lambda
```

`--provenance=false` matters with newer Docker versions (such as Docker Desktop): they attach build attestations that Lambda refuses with "media type is not supported". Old versions stay in ECR as untagged images. A lifecycle rule removes them:

```bash
aws ecr put-lifecycle-policy --repository-name yt-sentiment-api --lifecycle-policy-text \
  '{"rules":[{"rulePriority":1,"selection":{"tagStatus":"untagged","countType":"sinceImagePushed","countUnit":"days","countNumber":1},"action":{"type":"expire"}}]}'
```

## 2. Create the function

The function needs a role that may only write logs:

```bash
aws iam create-role --role-name yt-sentiment-api-lambda --assume-role-policy-document \
  '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"lambda.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
aws iam attach-role-policy --role-name yt-sentiment-api-lambda \
  --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
```

Put the settings in a file, `lambda_env.json`, so the YouTube key never appears in a command or
your shell history. Delete the file afterwards.

```json
{"Variables": {"SENTIMENT_BACKEND": "onnx", "TRUST_PROXY": "lambda", "MAX_COMMENTS": "500",
               "ANALYSES_PER_HOUR": "20", "YOUTUBE_API_KEY": "<your key>"}}
```

`TRUST_PROXY=lambda` matters: the per-address limit then uses the client address that AWS
records. With `TRUST_PROXY=1`, clients could fake their address with an `X-Forwarded-For` header,
because Lambda passes that header on unchanged.

```bash
aws lambda create-function --function-name yt-sentiment-api --package-type Image \
  --code ImageUri=$REG/yt-sentiment-api:lambda \
  --role arn:aws:iam::<account-id>:role/yt-sentiment-api-lambda \
  --memory-size 3008 --timeout 60 --environment file://lambda_env.json

aws lambda create-function-url-config --function-name yt-sentiment-api --auth-type NONE
aws lambda add-permission --function-name yt-sentiment-api --statement-id public-url \
  --action lambda:InvokeFunctionUrl --principal '*' --function-url-auth-type NONE
aws lambda add-permission --function-name yt-sentiment-api --statement-id public-url-invoke \
  --action lambda:InvokeFunction --principal '*' --invoked-via-function-url
```

`create-function-url-config` prints the address, `https://<id>.lambda-url.us-east-1.on.aws/`.
Check `<address>/health`, then put the address in the extension's options.

The model takes longer to load than Lambda's 10-second start-up limit. `AWS_LWA_ASYNC_INIT=true`
in `Dockerfile.lambda` lets loading carry on into the first request, instead of Lambda restarting it
(which made the first cold start take almost a minute).

## 3. Updating

Build and push the image again (step 1), then:

```bash
aws lambda update-function-code --function-name yt-sentiment-api --image-uri $REG/yt-sentiment-api:lambda
```

## 4. Delete everything

```bash
aws lambda delete-function --function-name yt-sentiment-api
aws ecr delete-repository --repository-name yt-sentiment-api --force
aws iam detach-role-policy --role-name yt-sentiment-api-lambda \
  --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
aws iam delete-role --role-name yt-sentiment-api-lambda
aws logs delete-log-group --log-group-name /aws/lambda/yt-sentiment-api
```
