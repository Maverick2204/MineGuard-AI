# Deploying MineGuard AI on AWS EC2

The whole stack (Postgres + pgvector, FastAPI agent, nginx serving the React UI) runs on one EC2
instance with `docker compose`. Only port 80 (the UI, which proxies `/api`) is public. SSH is open
to your IP only, and the API and database ports are not exposed.

## 1. Choose the LLM

| Option | Instance | Cost | Notes |
|---|---|---|---|
| Groq or Gemini API (free tier) | `t3.large` (2 vCPU, 8 GB) | ~US$0.09/h in ap-south-1 | Recommended. Set `GROQ_API_KEY` or `GOOGLE_API_KEY` |
| Ollama on the instance | `c7i.2xlarge` or larger, or a GPU instance | more | `docker compose --profile local-llm up`. A 7B model on CPU takes 20-60 s per answer |

## 2. Create the instance

### Option A: Terraform (`infra/terraform/main.tf`)

```bash
cd infra/terraform
terraform init
terraform apply -var 'ssh_key_name=<your-ec2-key-pair>' -var "admin_cidr=$(curl -s https://checkip.amazonaws.com)/32"
# outputs: public_ip, url
```

This creates a security group (80 public, 22 from `admin_cidr`) and an Ubuntu 24.04 instance with
an encrypted 30 GB gp3 disk and IMDSv2 only. Its user-data installs Docker and clones the repository
into `/home/ubuntu/MineGuard-AI`.

### Option B: AWS console

1. Launch an Ubuntu 24.04 instance (`t3.large`, 30 GB gp3).
2. Create a security group with inbound TCP 80 from `0.0.0.0/0` and TCP 22 from your IP only.
3. SSH in and install Docker:
   ```bash
   curl -fsSL https://get.docker.com | sudo sh && sudo usermod -aG docker ubuntu && exit   # log in again
   git clone https://github.com/Maverick2204/MineGuard-AI.git
   ```

## 3. Configure secrets on the instance

```bash
ssh ubuntu@<public_ip>
cd MineGuard-AI
cp .env.example .env
nano .env        # set GROQ_API_KEY (or LLM_PROVIDER=gemini + GOOGLE_API_KEY),
                 # strong POSTGRES_PASSWORD and READONLY_DB_PASSWORD, and WEB_PORT=80
chmod 600 .env
```

Secrets live only in `.env` on the instance. They are never committed and never baked into images.
For a team setup, keep them in AWS Secrets Manager or SSM Parameter Store and write `.env` at boot.

## 4. Start

```bash
docker compose up -d --build
docker compose logs -f api      # first start: ingestion (~1-2 min) then "Application startup complete"
curl -s localhost:8000/health    # {"status":"ok","readings":1560000,"doc_chunks":436,...}
```

Open `http://<public_ip>` in a browser.

## 5. Operate

| Task | Command |
|---|---|
| Update to the latest code | `git pull && docker compose up -d --build` |
| View structured logs (JSON, one line per request/chat) | `docker compose logs api \| tail` |
| Restart after reboot | automatic (`restart: unless-stopped`) |
| Back up the database | `docker compose exec db pg_dump -U mineguard mineguard \| gzip > backup.sql.gz` |
| Re-ingest documents after adding PDFs to `docs/` | `docker compose exec api python -m app.ingest docs` |
| Stop everything and remove the instance | `docker compose down` then `terraform destroy` |

## 6. Hardening checklist (beyond this demo)

- Put the UI behind HTTPS: an ALB with an ACM certificate, or Caddy/Certbot on the instance.
- Add authentication in front of `/api/chat` (e.g. ALB + Cognito), and rate-limit per user.
- Move Postgres to RDS (pgvector is supported) with automated backups.
- Ship the JSON logs to CloudWatch Logs with the `awslogs` Docker log driver.
