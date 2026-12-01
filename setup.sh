#!/usr/bin/env bash
# setup.sh — rent a 1x A100 80GB on Vast.ai and bring up a vLLM server with Qwen3-8B.
# Run from your local machine (Mac/Linux). Requires: curl, python3, ssh, scp.
#
#   ./setup.sh            # full setup (rent + install vllm + serve)
#   ./teardown.sh         # destroy the instance (stops billing)
#
# Cost: ~$0.87/hr while running. ALWAYS run teardown.sh when done.

set -euo pipefail
cd "$(dirname "$0")"

KEY=$(cat .vast_api_key)
TEMPLATE_HASH="cd01fef018f5123708641836aaedffc7"   # "PyTorch (Vast)"
DISK_GB=60
MODEL="${MODEL:-Qwen/Qwen3-8B}"
API="https://console.vast.ai/api/v0"

echo "== 1/5 Searching cheapest verified 1x A100 80GB =="
OFFER=$(python3 vast_search.py | head -1)
echo "   $OFFER"
OFFER_ID=$(echo "$OFFER" | awk '{print $2}')

echo "== 2/5 Renting offer $OFFER_ID =="
INSTANCE=$(curl -s -X PUT -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d "{\"client_id\":\"me\",\"template_hash_id\":\"$TEMPLATE_HASH\",\"disk\":$DISK_GB}" \
  "$API/asks/$OFFER_ID/" | python3 -c "import json,sys;print(json.load(sys.stdin)['new_contract'])")
echo "$INSTANCE" > .instance_id
echo "   instance: $INSTANCE"

echo "== 3/5 Attaching SSH key + waiting for boot =="
curl -s -X POST -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d "{\"ssh_key\":\"$(cat vast_ed25519.pub)\"}" "$API/instances/$INSTANCE/ssh/" > /dev/null

for i in $(seq 1 40); do
  INFO=$(curl -s -H "Authorization: Bearer $KEY" "$API/instances/$INSTANCE/")
  STATUS=$(echo "$INFO" | python3 -c "import json,sys;d=json.load(sys.stdin);i=d.get('instances',d);print(i.get('actual_status',''))" 2>/dev/null || true)
  if [ "$STATUS" = "running" ]; then
    IP=$(echo "$INFO" | python3 -c "import json,sys;d=json.load(sys.stdin);i=d.get('instances',d);print(i['public_ipaddr'])")
    PORT=$(echo "$INFO" | python3 -c "import json,sys;d=json.load(sys.stdin);i=d.get('instances',d);print((i.get('ports',{}).get('22/tcp') or [{}])[0]['HostPort'])")
    break
  fi
  echo "   status: ${STATUS:-loading} ($i)"
  sleep 15
done
[ "${IP:-}" ] || { echo "instance failed to boot"; exit 1; }
echo "$IP $PORT" > .instance_addr
SSH="ssh -i vast_ed25519 -o StrictHostKeyChecking=accept-new -p $PORT root@$IP"
echo "   ready: $IP:$PORT"

echo "== 4/5 Installing vLLM (this takes ~3-5 min) =="
$SSH "pip install --break-system-packages --ignore-installed PyJWT -q vllm > /root/install.log 2>&1"
$SSH "python3 -c 'import vllm; print(\"vllm\", vllm.__version__)'"

echo "== 5/5 Starting server: $MODEL =="
scp -i vast_ed25519 -P "$PORT" benchmark.py "root@$IP:/root/" > /dev/null
$SSH "nohup vllm serve $MODEL --port 8000 > /root/vllm_server.log 2>&1 & echo started"
echo "   server starting in background; watch with:"
echo "   $SSH 'tail -f /root/vllm_server.log'"
echo ""
echo "DONE. When 'Application startup complete' appears, run benchmarks with:"
echo "   $SSH 'python3 /root/benchmark.py'"
echo ""
echo "⚠ Billing \$0.87/hr until you run:  ./teardown.sh"
