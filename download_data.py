import json
import urllib.request
import urllib.error
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

FILES = [
    "olist_orders_dataset.csv",
    "olist_customers_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_products_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_sellers_dataset.csv",
    "product_category_name_translation.csv",
]

BASE_URLS = [
    "https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets",
    "https://raw.githubusercontent.com/Ganesh7699/Brazilian-E-Commerce-OList/main",
    "https://raw.githubusercontent.com/Ganesh7699/Brazilian-E-Commerce-OList/master",
    "https://raw.githubusercontent.com/Ganesh7699/Brazilian-E-Commerce-OList/main/data",
    "https://raw.githubusercontent.com/Ganesh7699/Brazilian-E-Commerce-OList/master/data",
    "https://raw.githubusercontent.com/xor9237/brazil_ecommerce/master",
    "https://raw.githubusercontent.com/xor9237/brazil_ecommerce/master/data",
    "https://raw.githubusercontent.com/seyedehsara/olist-ecommerce-pipeline/main/data",
    "https://raw.githubusercontent.com/dlsouza42/olist-product-recommendation-system/main/data",
    "https://raw.githubusercontent.com/dlsouza42/olist-product-recommendation-system/master/data",
]


def discover_from_repo_tree(repo: str):
    """Query GitHub public tree API (unauthenticated) to locate exact CSV paths if needed."""
    found = {}
    for branch in ("main", "master"):
        api_url = f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1"
        try:
            req = urllib.request.Request(api_url, headers={"User-Agent": "olist-downloader/1.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                tree = json.loads(resp.read().decode("utf-8")).get("tree", [])
                for item in tree:
                    path = item.get("path", "")
                    name = path.split("/")[-1]
                    if name in FILES and name not in found:
                        found[name] = f"https://raw.githubusercontent.com/{repo}/{branch}/{path}"
                if found:
                    return found
        except Exception:
            continue
    return found


def try_download(url: str, dest: Path) -> bool:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "olist-downloader/1.0"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = resp.read()
            # Sanity check: valid CSV header, not HTML or Git LFS pointer
            head = data[:200].decode("utf-8", errors="ignore")
            if len(data) < 200 or head.startswith("version https://git-lfs") or "<html" in head.lower():
                return False
            dest.write_bytes(data)
            return True
    except Exception:
        return False


def main():
    discovered = {}
    for repo in [
        "olist/work-at-olist-data",
        "Ganesh7699/Brazilian-E-Commerce-OList",
        "xor9237/brazil_ecommerce",
        "seyedehsara/olist-ecommerce-pipeline",
        "dlsouza42/olist-product-recommendation-system",
    ]:
        for k, v in discover_from_repo_tree(repo).items():
            discovered.setdefault(k, []).append(v)

    for fname in FILES:
        dest = DATA_DIR / fname
        if dest.exists() and dest.stat().st_size > 500:
            print(f"[SKIP] {fname} ({dest.stat().st_size / 1024:.1f} KB)")
            continue
        candidates = discovered.get(fname, []) + [f"{b}/{fname}" for b in BASE_URLS]
        ok = False
        for url in candidates:
            if try_download(url, dest):
                lines = dest.read_bytes().count(b"\n")
                print(f"[OK] {fname}: {dest.stat().st_size / 1024:.1f} KB (~{lines} lines) from {url}")
                ok = True
                break
        if not ok:
            print(f"[FAIL] Could not download {fname}")


if __name__ == "__main__":
    main()
