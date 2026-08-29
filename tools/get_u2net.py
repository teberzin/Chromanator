"""Download the official U2Net saliency weights (~176 MB) to models/u2net.pth.

Usage:
    python tools/get_u2net.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.saliency import (
    download_u2net_weights, u2net_weights_available, U2NET_WEIGHTS_PATH
)


def main():
    if u2net_weights_available():
        print(f"U2Net weights already present: {U2NET_WEIGHTS_PATH}")
        return 0

    print(f"Downloading U2Net weights (~176 MB) to {U2NET_WEIGHTS_PATH} ...")
    last_pct = [-1]

    def cb(frac, msg):
        pct = int(frac * 100)
        if pct != last_pct[0]:
            last_pct[0] = pct
            sys.stdout.write(f"\r{msg}   ")
            sys.stdout.flush()

    try:
        download_u2net_weights(progress_cb=cb)
    except Exception as e:
        print(f"\nDownload failed: {e}")
        print("Manual option: download u2net.pth from the official U-2-Net "
              "repository (https://github.com/xuebinqin/U-2-Net) and place it at:")
        print(f"  {U2NET_WEIGHTS_PATH}")
        return 1

    print("\nDone. The GUI and CLI will now use the real U2Net backend.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
