"""Download the Maxar Open Data tiles used by this project into data/.

    python download_tiles.py                      # Helene + Brazil, all assets
    python download_tiles.py --dry-run            # list files and sizes, download nothing
    python download_tiles.py --event HurricaneHelene-Oct24 --assets visual ms_analytic
    python download_tiles.py --event Marshall-Fire-21-Update

Files land in data/<event>/<catalog id>/<quadkey>/. Existing complete files are
skipped, so an interrupted run can be repeated. Tile lists come from a local
checkout of opengeos/maxar-open-data if one exists next to this script, and
otherwise are fetched from GitHub, so a fresh clone needs no extra setup.
"""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen, urlretrieve

REPO = Path(__file__).resolve().parent
CATALOG_CHECKOUT = REPO / "maxar-open-data" / "datasets"
CATALOG_RAW = "https://raw.githubusercontent.com/opengeos/maxar-open-data/master/datasets"

# Event -> the single catalog (image strip) the project uses.
EVENTS = {
    "HurricaneHelene-Oct24": "1030010105AA2600",
    "Brazil-Flooding-May24": "10300100887C0F00",
    "Marshall-Fire-21-Update": "10200100BCB1A500",
}
DEFAULT_EVENTS = ["HurricaneHelene-Oct24", "Brazil-Flooding-May24"]
ALL_ASSETS = ["visual", "ms_analytic", "pan_analytic", "data-mask"]


def load_tiles(event, catalog_id):
    """Return the tile records (GeoJSON features) for one event catalog."""
    local = CATALOG_CHECKOUT / event / f"{catalog_id}.geojson"
    if local.is_file():
        with local.open() as f:
            return json.load(f)["features"]
    url = f"{CATALOG_RAW}/{event}/{catalog_id}.geojson"
    print(f"No local catalog checkout; fetching {url}")
    with urlopen(url, timeout=60) as resp:
        return json.load(resp)["features"]


def remote_size(url):
    with urlopen(Request(url, method="HEAD"), timeout=15) as resp:
        return int(resp.headers["Content-Length"])


def download_event(event, catalog_id, assets, dry_run=False):
    """Download one event's tiles. Returns total bytes still to fetch (or fetched)."""
    features = load_tiles(event, catalog_id)
    out_dir = REPO / "data" / event / catalog_id
    print(f"\n{event} / {catalog_id}: {len(features)} tiles -> {out_dir}")
    pending = 0

    for feature in features:
        props = feature["properties"]
        quadkey = props["quadkey"]
        tile_dir = out_dir / quadkey

        for key in assets:
            url = props.get(key)
            if not url:
                print(f"skip (not available): {key} for {quadkey}")
                continue
            dest = tile_dir / url.rsplit("/", 1)[-1]
            size = remote_size(url)

            # Some copies (e.g. from the shared Drive) add a letter to the catalog id,
            # as in 1030010105AA2600i-visual.tif. Treat a same-size copy as complete.
            suffix = dest.name.split("-", 1)[1]
            existing = [p for p in tile_dir.glob(f"{catalog_id}*-{suffix}") if p.stat().st_size == size]
            if existing:
                print(f"skip (complete): {existing[0].relative_to(REPO)}")
                continue
            pending += size
            if dry_run:
                print(f"would download ({size / 1e6:.0f} MB): {dest.relative_to(REPO)}")
                continue

            print(f"downloading ({size / 1e6:.0f} MB): {url} -> {dest.relative_to(REPO)}")
            tile_dir.mkdir(parents=True, exist_ok=True)
            partial = dest.with_name(dest.name + ".part")
            urlretrieve(url, partial)
            partial.replace(dest)   # only a finished download gets the real name
    return pending


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--event", nargs="+", choices=sorted(EVENTS), default=DEFAULT_EVENTS,
                        help="events to download (default: Helene and Brazil)")
    parser.add_argument("--assets", nargs="+", choices=ALL_ASSETS, default=ALL_ASSETS,
                        help="asset types to download (default: all four)")
    parser.add_argument("--dry-run", action="store_true",
                        help="list what would be downloaded, with sizes, and download nothing")
    args = parser.parse_args()

    total = sum(download_event(event, EVENTS[event], args.assets, args.dry_run) for event in args.event)
    verb = "To download" if args.dry_run else "Downloaded"
    print(f"\n{verb}: {total / 1e9:.2f} GB. Done.")


if __name__ == "__main__":
    main()
