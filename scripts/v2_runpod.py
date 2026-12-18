"""Gestione del pod RunPod per la v2 (dal PC locale). La chiave è in RUNPOD_API_KEY (mai nei file del progetto).

  python scripts/v2_runpod.py gpus                 # GPU da 80 GB disponibili e prezzi (gratuito)
  python scripts/v2_runpod.py create               # crea il pod (inizia a costare)
  python scripts/v2_runpod.py status               # stato, costo orario, indirizzo SSH
  python scripts/v2_runpod.py push                 # copia codice e dati sul pod
  python scripts/v2_runpod.py run setup|smoke|queue   # esegue scripts/v2_pod.sh sul pod (queue in background)
  python scripts/v2_runpod.py pull                 # scarica i risultati in results_v2/
  python scripts/v2_runpod.py stop | resume | terminate

L'identificativo del pod è salvato in .runpod_pod (escluso da git).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
POD_FILE = ROOT / ".runpod_pod"
GPU = os.environ.get("V2_GPU", "NVIDIA A100-SXM4-80GB")
IMAGE = "runpod/pytorch:3.1.0-cu1281-torch280-ubuntu2404"
REMOTE = "/workspace/code"


def gql(query, variables=None):
    r = httpx.post("https://api.runpod.io/graphql", timeout=60,
                   headers={"Authorization": f"Bearer {os.environ['RUNPOD_API_KEY']}"},
                   json={"query": query, "variables": variables or {}})
    d = r.json()
    if d.get("errors"):
        raise SystemExit(json.dumps(d["errors"], indent=1))
    return d["data"]


def pod_id():
    if not POD_FILE.exists():
        raise SystemExit("nessun pod: prima 'create'")
    return POD_FILE.read_text().strip()


def info():
    return gql("""query($id:String!){ pod(input:{podId:$id}){ id name desiredStatus costPerHr
      runtime{ uptimeInSeconds ports{ ip isIpPublic privatePort publicPort } gpus{ gpuUtilPercent memoryUtilPercent } } } }""",
               {"id": pod_id()})["pod"]


def ssh_target():
    p = info()
    for port in (p.get("runtime") or {}).get("ports") or []:
        if port["privatePort"] == 22 and port["isIpPublic"]:
            return port["ip"], str(port["publicPort"])
    raise SystemExit("SSH non ancora disponibile: riprova tra poco ('status')")


def ssh(cmd, check=True):
    ip, port = ssh_target()
    return subprocess.run(["ssh", "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=20", "-p", port,
                           f"root@{ip}", cmd], check=check)


def ssh_cmd():
    ip, port = ssh_target()
    return ["ssh", "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=20", "-p", port, f"root@{ip}"]


def upload(names, remote_dir):
    """tar locale -> ssh -> tar remoto (niente rsync: non è installato in locale)."""
    tar = subprocess.Popen(["tar", "czf", "-", "-C", str(ROOT), *names], stdout=subprocess.PIPE)
    subprocess.run([*ssh_cmd(), f"mkdir -p {remote_dir} && tar xzf - --no-same-owner -C {remote_dir}"], stdin=tar.stdout, check=True)
    tar.wait()


def download(remote_parent, names, local_dir):
    ssh = subprocess.Popen([*ssh_cmd(), f"tar czf - --ignore-failed-read -C {remote_parent} {' '.join(names)} 2>/dev/null"], stdout=subprocess.PIPE)
    subprocess.run(["tar", "xzf", "-", "-C", str(local_dir)], stdin=ssh.stdout, check=True)
    ssh.wait()


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "gpus":
        d = gql("query { gpuTypes { id memoryInGb communityPrice lowestPrice(input:{gpuCount:1}){ stockStatus } } }")
        for g in d["gpuTypes"]:
            if (g["memoryInGb"] or 0) >= 80 and g["communityPrice"]:
                print(f"{g['id']:40s} {g['communityPrice']:>5} $/h  stock={(g['lowestPrice'] or {}).get('stockStatus')}")
    elif cmd == "create":
        if POD_FILE.exists():
            raise SystemExit(f"esiste già un pod ({POD_FILE.read_text().strip()}): usa status/resume o terminate")
        d = gql("""mutation($gpu:String!,$img:String!,$disk:Int!,$cloud:CloudTypeEnum!){ podFindAndDeployOnDemand(input:{
            cloudType: $cloud, gpuCount: 1, gpuTypeId: $gpu, name: "dmstudy-v2", imageName: $img,
            containerDiskInGb: $disk, volumeInGb: 20, volumeMountPath: "/workspace", ports: "22/tcp", startSsh: true
          }){ id costPerHr desiredStatus } }""", {"gpu": GPU, "img": IMAGE, "disk": int(os.environ.get("V2_DISK", "100")), "cloud": os.environ.get("V2_CLOUD", "COMMUNITY")})["podFindAndDeployOnDemand"]
        POD_FILE.write_text(d["id"])
        print(json.dumps(d))
    elif cmd == "status":
        print(json.dumps(info(), indent=1))
    elif cmd == "push":
        sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        (ROOT / "GIT_COMMIT").write_text(sha)
        upload(["dmstudy", "data", "scripts", "protocol_v2.md", "GIT_COMMIT"], REMOTE)
        (ROOT / "GIT_COMMIT").unlink()
    elif cmd == "run":
        step = sys.argv[2]
        if step in ("queue", "dqueue", "dall", "queue3", "queue4"):  # in background: sopravvive alla chiusura della connessione
            ssh(f"cd {REMOTE} && setsid nohup bash scripts/v2_pod.sh {step} > /workspace/{step}_stdout.log 2>&1 < /dev/null &")
            print("coda avviata in background; log: /workspace/queue_v2.log")
        else:
            ssh(f"cd {REMOTE} && bash scripts/v2_pod.sh {step}")
    elif cmd == "pull":
        download("/workspace", ["results_v2", "queue_v2.log", "blockd.log", "queue_v3.log", "queue_v4.log"], ROOT)  # i file assenti sono ignorati  # -> results_v2/ e queue_v2.log nel progetto
    elif cmd == "log":
        ssh("tail -n 30 /workspace/queue_v2.log; ls /workspace/results_v2/done 2>/dev/null | wc -l", check=False)
    elif cmd in ("stop", "resume", "terminate"):
        q = {"stop": "mutation($id:String!){ podStop(input:{podId:$id}){ id desiredStatus } }",
             "resume": "mutation($id:String!){ podResume(input:{podId:$id, gpuCount:1}){ id desiredStatus costPerHr } }",
             "terminate": "mutation($id:String!){ podTerminate(input:{podId:$id}) }"}[cmd]
        print(json.dumps(gql(q, {"id": pod_id()})))
        if cmd == "terminate":
            POD_FILE.unlink()
    elif cmd == "balance":
        print(json.dumps(gql("query { myself { clientBalance currentSpendPerHr } }")["myself"]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
