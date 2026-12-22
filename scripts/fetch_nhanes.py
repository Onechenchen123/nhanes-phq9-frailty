"""NHANES XPT 下载 + 列名探查。

用法: python fetch.py D J
周期字母 -> 起始年: D=2005 E=2007 F=2009 G=2011 H=2013 I=2015 J=2017 P=2017(至2020-3)
文件: https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/<year>/DataFiles/<FILE>_<CYCLE>.xpt
"""
import sys
import os
import urllib.request

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{fname}"
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

CYCLE_YEAR = {"D": 2005, "E": 2007, "F": 2009, "G": 2011,
              "H": 2013, "I": 2015, "J": 2017, "P": 2017}

FILES = ["DEMO", "DPQ", "MCQ", "PFQ", "KIQ_U", "SLQ", "WHQ",
         "OSQ", "CDQ", "DIQ", "BPQ", "HUQ", "HOQ", "BMX",
         "SMQ", "ALQ", "PAQ", "RXQ_RX"]


def get(cycle, name):
    year = CYCLE_YEAR[cycle]
    fname = f"{name}_{cycle}.xpt"
    url = BASE.format(year=year, fname=fname)
    dest = os.path.join(DATA, fname)
    if os.path.exists(dest) and os.path.getsize(dest) > 1000:
        return dest, "cached"
    try:
        with urllib.request.urlopen(url, timeout=45) as r:
            blob = r.read()
    except Exception as e:  # noqa: BLE001
        return None, f"ERR {type(e).__name__}: {e}"
    with open(dest, "wb") as f:
        f.write(blob)
    return dest, f"ok {len(blob):,}B"


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    cycles = sys.argv[1:] or ["D", "J"]
    for c in cycles:
        print(f"=== cycle {c} (year {CYCLE_YEAR[c]}) ===")
        for name in FILES:
            path, status = get(c, name)
            print(f"  {name}_{c}: {status}")
