#!/usr/bin/env bash
# teardown.sh — destroy the current Vast.ai instance (stops all billing).
set -euo pipefail
cd "$(dirname "$0")"

KEY=$(cat .vast_api_key)
[ -f .instance_id ] || { echo "no .instance_id found — nothing to destroy"; exit 0; }
INSTANCE=$(cat .instance_id)

curl -s -X DELETE -H "Authorization: Bearer $KEY" \
  "https://console.vast.ai/api/v0/instances/$INSTANCE/"
echo ""
rm -f .instance_id .instance_addr
CREDIT=$(curl -s -H "Authorization: Bearer $KEY" "https://console.vast.ai/api/v0/users/current/" \
  | python3 -c "import json,sys;print('%.2f' % json.load(sys.stdin)['credit'])")
echo "instance $INSTANCE destroyed. Credit remaining: \$$CREDIT"
