#!/usr/bin/env bash
# Create .env from .env.example, replacing every CHANGEME with a random secret.
# Refuses to overwrite an existing .env. LLM API keys stay blank for you to fill in.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -f .env ]]; then
  echo ".env already exists; delete it first if you want fresh secrets." >&2
  exit 1
fi

hex() { openssl rand -hex "$1"; }

sed \
  -e "s/^LANGFUSE_PUBLIC_KEY=.*/LANGFUSE_PUBLIC_KEY=pk-lf-$(hex 16)/" \
  -e "s/^LANGFUSE_SECRET_KEY=.*/LANGFUSE_SECRET_KEY=sk-lf-$(hex 16)/" \
  -e "s/^LANGFUSE_ADMIN_PASSWORD=.*/LANGFUSE_ADMIN_PASSWORD=$(hex 12)/" \
  -e "s/^POSTGRES_PASSWORD=.*/POSTGRES_PASSWORD=$(hex 16)/" \
  -e "s/^CLICKHOUSE_PASSWORD=.*/CLICKHOUSE_PASSWORD=$(hex 16)/" \
  -e "s/^MINIO_ROOT_PASSWORD=.*/MINIO_ROOT_PASSWORD=$(hex 16)/" \
  -e "s/^REDIS_AUTH=.*/REDIS_AUTH=$(hex 16)/" \
  -e "s/^LANGFUSE_SALT=.*/LANGFUSE_SALT=$(hex 16)/" \
  -e "s/^LANGFUSE_NEXTAUTH_SECRET=.*/LANGFUSE_NEXTAUTH_SECRET=$(hex 32)/" \
  -e "s/^LANGFUSE_ENCRYPTION_KEY=.*/LANGFUSE_ENCRYPTION_KEY=$(hex 32)/" \
  .env.example > .env
chmod 600 .env
echo "Wrote .env with fresh secrets. Add GROQ_API_KEY / GEMINI_API_KEY before running the pipeline."
