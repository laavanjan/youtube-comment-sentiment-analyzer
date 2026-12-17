# Deploying the API on AWS (one EC2 server)

This runs the Docker image on one EC2 server with 2 vCPUs and 4 GB of memory, behind
HTTPS. It costs money for as long as the server exists, so set the budget alert first and
delete everything when you're done (the last section).

**Before you start**

- Don't use the AWS root user. Create an IAM Identity Center user (or an IAM user) with
  admin rights for this, sign in as that user, and use it for the console and the CLI.
- The model is on Hugging Face at `Laavanjan/youtube-comment-sentiment-roberta-onnx`, pinned to one
  commit in `scripts/download_model.py`.
- For HTTPS you need a domain name, or a free subdomain from a dynamic-DNS service, that
  you can point at the server. Browsers won't trust a certificate for a bare IP address here.
- Check prices on the [EC2 pricing page](https://aws.amazon.com/ec2/pricing/on-demand/) for your
  region before launching. Remember to add the public IPv4 address and the disk.

## 1. Budget alert (do this first)

Billing and Cost Management → Budgets → Create budget → "Monthly cost budget". Set an amount,
for example 20 USD, and your email. AWS emails you at 85% and 100% of it. A budget only
*alerts*: it doesn't stop anything.

Or with the CLI (replace the account ID, amount and email):

```bash
aws budgets create-budget --account-id 123456789012 \
  --budget '{"BudgetName":"yt-sentiment","BudgetLimit":{"Amount":"20","Unit":"USD"},"TimeUnit":"MONTHLY","BudgetType":"COST"}' \
  --notifications-with-subscribers '[{"Notification":{"NotificationType":"ACTUAL","ComparisonOperator":"GREATER_THAN","Threshold":85},"Subscribers":[{"SubscriptionType":"EMAIL","Address":"you@example.com"}]}]'
```

## 2. Choose the server type

The target is 500 comments in under 5 seconds on 2 CPU cores. Measured with 500 typical
comments (`results/onnx_benchmark.json`):

| Where | 500 comments |
|---|---|
| Laptop, Intel i5-8250U, 2 threads, in Docker (before the padding fix) | 27.5 s |
| `c7i-flex.large`, through the API in Docker (before the padding fix) | 9.7 s |
| **`c7i-flex.large`, through the API in Docker, `ONNX_BATCH_SIZE=32`** | **3.95 s** |
| `c7i-flex.large`, through the API in Docker, `ONNX_BATCH_SIZE=1` (stable labels) | 5.39 s |

| Type | vCPUs / memory | Notes |
|---|---|---|
| `c7i-flex.large` | 2 / 4 GB | Measured above. Intel Sapphire Rapids with AMX and VNNI int8 instructions. Allowed on the AWS Free plan. |
| `c7i.large` | 2 / 4 GB | Same CPU without the "flex" CPU sharing. Not allowed on the Free plan. |
| `t3.medium` | 2 / 4 GB | Burstable and an older CPU without VNNI: expect it to be much slower. |

On Intel instances, 2 vCPUs are 1 physical core with 2 threads.

## 3. Launch the server

EC2 → Launch instance:

- **AMI:** Amazon Linux 2023 (x86_64).
- **Type:** from the table above.
- **Key pair:** create one and keep the `.pem` file private.
- **Security group:** SSH (22) from *My IP* only; HTTP (80) and HTTPS (443) from anywhere.
  Don't open port 5000: only Caddy talks to the API.
- **Storage:** 20 GB gp3.

Then Elastic IPs → Allocate → Associate with the instance, so the address doesn't change on
restart, and point your domain's A record at it.

## 4. Install Docker and build the image

```bash
ssh -i your-key.pem ec2-user@<elastic-ip>

sudo dnf install -y docker git
sudo systemctl enable --now docker
sudo usermod -aG docker ec2-user && exit   # log in again so the group applies

git clone https://github.com/<you>/<repo>.git && cd <repo>
docker build -t yt-sentiment-api .
```

The build fails if the downloaded model's SHA-256 doesn't match `scripts/download_model.py`.

## 5. Run the API

Create `/home/ec2-user/api.env`. Your extension's ID is on `edge://extensions` or `chrome://extensions`:

```
SENTIMENT_BACKEND=onnx
ALLOWED_ORIGINS=chrome-extension://<your-extension-id>
MAX_COMMENTS=500
```

```bash
docker run -d --name api --restart unless-stopped \
  --env-file /home/ec2-user/api.env \
  -p 127.0.0.1:5000:5000 \
  yt-sentiment-api

docker ps          # STATUS should show "(healthy)" after about a minute
curl -s http://127.0.0.1:5000/health
```

Time it on the real server. This is the Phase 4 speed check:

```bash
python3 - <<'EOF'
import json, time, urllib.request
comments = ["This video explained it so clearly, thank you!"] * 250 + ["Worst take I've heard all week, did you even check the facts?"] * 250
req = urllib.request.Request("http://127.0.0.1:5000/predict", json.dumps({"comments": comments}).encode(),
                             {"Content-Type": "application/json"})
t0 = time.time(); urllib.request.urlopen(req).read(); print(f"{time.time() - t0:.1f} s for 500 comments")
EOF
```

## 6. HTTPS with Caddy

Caddy gets and renews a free Let's Encrypt certificate by itself. It runs in its own container
on the host network and forwards to the API:

```bash
mkdir -p ~/caddy && cat > ~/caddy/Caddyfile <<'EOF'
api.example.com {
    reverse_proxy 127.0.0.1:5000
}
EOF

docker run -d --name caddy --restart unless-stopped --network host \
  -v ~/caddy/Caddyfile:/etc/caddy/Caddyfile:ro \
  -v caddy_data:/data \
  caddy:2
```

Check `https://api.example.com/health` in the browser, then set the extension's API URL to
`https://api.example.com` on its options page. The extension asks for permission to reach that address.

### Without a domain: plain HTTP on the Elastic IP

If you have no domain, Caddy can serve plain HTTP on port 80 instead. Use this Caddyfile:

```
:80 {
    reverse_proxy 127.0.0.1:5000
}
```

Then set the extension's API URL to `http://<elastic-ip>`. Traffic isn't encrypted, so only
public data should pass through it: comments are public, and the server's YouTube key never
leaves the server. Port 443 can stay closed.

## 6b. Let people use the server's YouTube key

So that people without a Google key can use the extension, add the key and the proxy setting to
`api.env`, then recreate the `api` container (step 7). Don't type the key into a shell command,
where it would end up in the shell history; edit the file with `nano ~/api.env` and run `chmod 600 ~/api.env`.

```
YOUTUBE_API_KEY=<your key>
TRUST_PROXY=1
```

`TRUST_PROXY=1` makes the per-address limit use the real client address that Caddy passes on,
instead of Caddy's own. Only set it when Caddy is in front: otherwise clients could fake
their address. `curl -s http://127.0.0.1:5000/health` should then show `"youtube_key": true`.
The limits (`ANALYSES_PER_HOUR`, `CACHE_MINUTES`, `YOUTUBE_DAILY_UNITS`) are explained in
`.env.example`.

## 7. Updating

```bash
cd <repo> && git pull
docker build -t yt-sentiment-api .
docker rm -f api && docker run -d --name api ...   # same command as step 5
```

## 8. Stop and delete everything

**Stopping** the instance stops the compute charge, but the disk and the Elastic IP still cost
money. To stop all charges, delete everything:

1. EC2 → Instances → select → Instance state → **Terminate**. The disk is deleted with it
   if "Delete on termination" was left on (the default). Check under Volumes.
2. EC2 → Elastic IPs → select → Actions → **Release** (after the instance is terminated).
3. EC2 → Security groups → delete the one you created.
4. EC2 → Key pairs → delete it, and delete the `.pem` file.
5. Remove the DNS record for your domain.
6. Keep the budget until the next bill shows zero, then delete it if you like.

Check that nothing is left, in each region you used:

```bash
aws ec2 describe-instances --query "Reservations[].Instances[?State.Name!='terminated'].InstanceId"
aws ec2 describe-addresses --query "Addresses[].PublicIp"
aws ec2 describe-volumes --query "Volumes[].VolumeId"
```

All three should print `[]`.
