#!/usr/bin/env bash
# Eseguito SUL POD RunPod (v2, protocol_v2.md). Uso:
#   bash scripts/v2_pod.sh setup     # dipendenze (versioni bloccate come nella v1)
#   bash scripts/v2_pod.sh smoke     # prova breve su Qwen3.5-9B (pochi minuti): carica, addestra 1 epoca, predice
#   bash scripts/v2_pod.sh queue     # coda gpu_v2 completa; alla fine ferma il pod (il volume /workspace resta)
set -euo pipefail
cd "$(dirname "$0")/.."
# modelli sul disco del container (si perde allo stop, si riscarica), risultati sul volume persistente
export HF_HOME=/root/hf CLS_RESULTS=/workspace/results_v2 MIN_FREE_GB=3 PYTHONUNBUFFERED=1
export DM_GIT_COMMIT="$(cat GIT_COMMIT 2>/dev/null || echo unknown)"
mkdir -p "$CLS_RESULTS" "$HF_HOME"

case "${1:-}" in
setup)
  export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore  # immagine RunPod: Python di sistema (PEP 668), pod usa e getta
  pip uninstall -y -q torchao || true   # come nella v1: versione preinstallata incompatibile con peft
  pip install -q transformers==5.20.2 peft==0.21.2 accelerate==1.15.0 bitsandbytes==0.50.2 scikit-learn==1.9.1 httpx kernels==0.19.1  # kernels: versioni veloci da Hub (Qwen3.5)
  # kernel per l'attenzione lineare di Qwen3.5 (facoltativi: senza, transformers usa la versione PyTorch, più lenta)
  pip install -q flash-linear-attention || echo "flash-linear-attention non installato: si usa il fallback PyTorch"
  python -c "import torch, transformers, peft; print(torch.__version__, transformers.__version__, peft.__version__, torch.cuda.get_device_name())"
  ;;
smoke)
  # risultati della prova in una cartella separata, mai mescolati con quelli veri
  CLS_RESULTS=/workspace/smoke python -m dmstudy.train_hf --task ottavo --model qwen3.5-9b --budget 20 --seed 42 \
      --lr 1e-4 --epochs 1 --no-timing 2>&1 | tail -20
  ;;
queue)
  python -m dmstudy.queue --plan gpu_v2 2>&1 | tee -a /workspace/queue_v2.log || true
  date -Is > /workspace/QUEUE_FINISHED
  # ferma il pod (non lo elimina): il volume con i risultati resta, la GPU smette di costare
  # le variabili del pod non arrivano alle sessioni SSH: le prendo dall'ambiente del processo principale del container
  eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | sed 's/^/export /')"
  if [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null; then
    runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null 2>&1 || true
    runpodctl stop pod "$RUNPOD_POD_ID"
  fi
  ;;
queue3)
  # addendum 3-4: prima i job che non richiedono le etichette del maestro, poi (quando arrivano in data/teacher/) gli studenti;
  # se le etichette non arrivano entro 4 ore si ferma comunque. Alla fine ferma il pod.
  {
    python -m dmstudy.queue --plan gpu_v3_nodistill || true
    for i in $(seq 1 240); do
      [ -f data/teacher/banking77.jsonl ] && [ -f data/teacher/massive_it.jsonl ] && [ -f data/teacher/ottavo.jsonl ] && break
      sleep 60
    done
    python -m dmstudy.queue --plan gpu_v3 || true
  } 2>&1 | tee -a /workspace/queue_v3.log
  date -Is > /workspace/QUEUE3_FINISHED
  eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | sed 's/^/export /')"
  if [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null; then
    runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null 2>&1 || true
    runpodctl stop pod "$RUNPOD_POD_ID"
  fi
  ;;
queue4)
  # addendum 8: aspetta le etichette di Gemini Decision 1 (max 3 ore), addestra i tre studenti 9B; a fine coda aspetta 2 ore
  # (tempo per scaricare i risultati) e poi ferma il pod, se nessuno l'ha già eliminato
  {
    for i in $(seq 1 180); do [ -f data/teacher/cfpb-gemini1.jsonl ] && break; sleep 60; done
    python -m dmstudy.queue --plan gpu_v4 || true
  } 2>&1 | tee -a /workspace/queue_v4.log
  date -Is > /workspace/QUEUE4_FINISHED
  sleep 7200
  eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | sed 's/^/export /')"
  if [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null; then
    runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null 2>&1 || true
    runpodctl stop pod "$RUNPOD_POD_ID"
  fi
  ;;
dsmoke)
  # blocco D: prova del codice con il modello piccolo e pochi esempi (risultati scartati)
  export CLS_RESULTS=/workspace/smoke_d
  python -m dmstudy.general_decision train --model qwen3.5-0.8b --limit 64 2>&1 | grep -v -i warn | tail -4
  python -m dmstudy.general_decision eval --limit 16 2>&1 | grep -v -i warn | tail -6
  python -m dmstudy.general_decision baseline --model qwen3.5-0.8b --limit 4 2>&1 | grep -v -i warn | tail -6
  ;;
dqueue)
  # blocco D completo (addendum 2), poi il pod si ferma da solo
  { python -m dmstudy.general_decision train && python -m dmstudy.general_decision eval; \
    python -m dmstudy.general_decision baseline; } 2>&1 | grep -v -i "warn" | tee -a /workspace/blockd.log || true
  date -Is > /workspace/BLOCKD_FINISHED
  eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | sed 's/^/export /')"
  if [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null; then
    runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null 2>&1 || true
    runpodctl stop pod "$RUNPOD_POD_ID"
  fi
  ;;
dall)
  # blocco D senza supervisione: installazione, prova breve (se fallisce, ci si ferma) e run completo; poi stop del pod
  {
    bash "$0" setup
    if CLS_RESULTS=/workspace/smoke_d python -m dmstudy.general_decision train --model qwen3.5-0.8b --limit 64 && \
       CLS_RESULTS=/workspace/smoke_d python -m dmstudy.general_decision eval --limit 16 && \
       CLS_RESULTS=/workspace/smoke_d python -m dmstudy.general_decision baseline --model qwen3.5-0.8b --limit 4; then
      echo "PROVA BREVE OK"
      bash "$0" dqueue
      exit 0
    fi
    echo "PROVA BREVE FALLITA: niente run completo"
  } 2>&1 | grep -v -i "warn" | tee -a /workspace/blockd_all.log
  date -Is > /workspace/BLOCKD_FINISHED
  eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | sed 's/^/export /')"
  runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null 2>&1 || true
  runpodctl stop pod "$RUNPOD_POD_ID" || true
  ;;
*) echo "uso: $0 setup|smoke|queue|queue3|dsmoke|dqueue|dall"; exit 1 ;;
esac
