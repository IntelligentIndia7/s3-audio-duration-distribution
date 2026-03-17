# S3 Audio Duration Distribution

This repo contains a small script to scan audio files in an S3 bucket/prefix, compute each file's duration, and produce:

- A **20-bucket** duration distribution (configurable)
- Summary stats (min/max/mean/median/p95/p99, etc.)
- Outputs: **CSV of per-file durations**, **CSV of bucket counts**, and a **histogram PNG**

## Setup (VM)

1) Ensure the VM can access S3 (instance profile / IAM role preferred), or configure credentials:

- `aws configure` (or use `AWS_PROFILE=...`)

2) Install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python3 aws_audio_duration_report.py \
  --bucket YOUR_BUCKET \
  --prefix YOUR/PREFIX/ \
  --buckets 20 \
  --outdir out
```

Common options:

- `--exts ".wav,.mp3,.m4a,.mp4"` to restrict formats
- `--profile your-aws-profile` if using named profiles
- `--region us-east-1` if needed
- `--max-files 200` for a quick dry run
- `--quiet` to reduce per-file logs

