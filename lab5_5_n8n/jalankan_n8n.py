"""Lab 5.5: mengirim teks ke webhook n8n lalu menampilkan balasannya.

Jalankan (workflow harus aktif di n8n):
    python jalankan_n8n.py
    python jalankan_n8n.py --text "Pelayanannya lambat dan mengecewakan."
    python jalankan_n8n.py --test     # kalau memakai tombol "Listen for test event"
"""
import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parent / "workflow.json"


def webhook_path():
    """Ambil ID webhook langsung dari file workflow supaya tidak perlu disalin manual."""
    nodes = json.loads(WORKFLOW.read_text(encoding="utf-8"))["nodes"]
    return next(n["parameters"]["path"] for n in nodes if n["type"].endswith(".webhook"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="http://localhost:5678")
    parser.add_argument("--text", default="The new update is great, but the app still crashes every morning.")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    url = f"{args.host}/{'webhook-test' if args.test else 'webhook'}/{webhook_path()}"
    request = urllib.request.Request(url, data=json.dumps({"text": args.text}).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            print(f"Berhasil ({response.status}): {response.read().decode()}")
    except urllib.error.HTTPError as error:
        print(f"n8n membalas {error.code}: {error.read().decode()[:300]}")
    except urllib.error.URLError:
        print(f"Tidak bisa terhubung ke {args.host}. Jalankan n8n dulu dengan: npx n8n")


if __name__ == "__main__":
    main()
