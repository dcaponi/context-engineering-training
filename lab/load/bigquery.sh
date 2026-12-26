#!/usr/bin/env bash
# Load the game data into a BigQuery sandbox. The sandbox is free and needs no credit card.
#
#   bash lab/load/bigquery.sh MY_PROJECT            # load
#   bash lab/load/bigquery.sh MY_PROJECT --remove   # delete the dataset again
#
# Before the first use:
#   1. Open https://console.cloud.google.com/bigquery, accept the terms, and create a NEW project.
#      Do not turn on billing. The page then shows the word "Sandbox".
#   2. Install the Google Cloud CLI (https://cloud.google.com/sdk/docs/install).
#   3. gcloud auth login
#
# The script needs the project as an argument on purpose. It never uses the default project of
# your computer, because that can be a project of your employer.
set -euo pipefail
PROJECT="${1:?Usage: bigquery.sh MY_PROJECT [--remove]}"
DATASET=lantern_trail
HERE="$(cd "$(dirname "$0")/.." && pwd)"

if [[ "${2:-}" == "--remove" ]]; then
  bq --project_id="$PROJECT" rm -r "$PROJECT:$DATASET"      # bq asks before it deletes
  exit
fi

bq --project_id="$PROJECT" show "$PROJECT:$DATASET" >/dev/null 2>&1 ||
  bq --project_id="$PROJECT" --location=US mk --dataset --description "Invented data of the book Context Engineering by Hand" "$PROJECT:$DATASET"

for t in channels players events purchases purchases_old ad_spend; do
  echo "loading $t"
  bq --project_id="$PROJECT" load --replace --source_format=PARQUET "$PROJECT:$DATASET.$t" "$HERE/data/parquet/$t.parquet"
done

echo "The next number must be 2018.76:"
bq --project_id="$PROJECT" query --use_legacy_sql=false \
  "SELECT ROUND(SUM(price) / 1000000, 2) AS net_revenue_november
   FROM \`$PROJECT.$DATASET.purchases\` JOIN \`$PROJECT.$DATASET.players\` USING (player_id)
   WHERE is_staff = 0 AND env = 'prod' AND refunded = 0 AND ts >= '2026-11-01' AND ts < '2026-12-01'"
