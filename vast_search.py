#!/usr/bin/env python3
"""Search Vast.ai offers: 1x A100 80GB, cheapest first."""
import json, urllib.request, urllib.parse, pathlib

KEY = pathlib.Path(__file__).with_name(".vast_api_key").read_text().strip()

q = {
    "verified": {"eq": True},
    "rentable": {"eq": True},
    "num_gpus": {"eq": 1},
    "gpu_ram": {"gte": 80000},
    "gpu_name": {"in": ["A100 PCIE", "A100 SXM4"]},
    "order": [["dph_total", "asc"]],
    "limit": 8,
    "type": "on-demand",
}
url = "https://console.vast.ai/api/v0/bundles/?q=" + urllib.parse.quote(json.dumps(q))
req = urllib.request.Request(url, headers={"Authorization": f"Bearer {KEY}"})
with urllib.request.urlopen(req) as r:
    data = json.load(r)

for o in data.get("offers", []):
    ram = o.get("gpu_ram", 0)
    ram_gb = ram / 1024 if ram > 1000 else ram
    print(
        f"offer {o['id']} | {o['gpu_name']:10s} | {ram_gb:.0f}GB | "
        f"${o['dph_total']:.3f}/hr | {o.get('geolocation','?')} | "
        f"rel {o.get('reliability2', 0)*100:.1f}% | cuda<= {o.get('cuda_max_good')}"
    )
