#!/usr/bin/env bash
# Blocco A della v2 (protocol_v2.md): decision model via API, N e D, ordine canonico, zero-shot, test storici.
#   bash scripts/run_api_v2.sh openai gemini2 ...
# Risultati, cache e spesa in results_v2/ (separati dalla v1); tetto unico di spesa per le API: 6 USD.
set -uo pipefail
cd "$(dirname "$0")/.."
export CLS_RESULTS="$PWD/results_v2" API_CAP_USD=6
for p in "$@"; do
  for t in ottavo ottavo_adv ottavo_r banking77 massive_it; do
    for l in N D; do
      echo "=== $p $t $l"
      .venv/bin/python -m dmstudy.decisions --provider "$p" --task "$t" --labels "$l" || echo "!!! fallito: $p $t $l"
    done
  done
done
