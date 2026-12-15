"""Download daily GNSS positions (UNR/NGL, IGS20, North America plate-fixed .tenv3) of the stations inside a bounding box, and NGL's step database, into data/gnss/<tag>/.

Stations are selected from NGL's station list before downloading; downloads run in parallel workers and resume after an interruption.
Outputs: series/<STA>.npz (per station), raw/ (downloaded files), station_lists/, manifest.json (stations, coverage, steps, hashes) and grid_<start>_<end>_cov<c>.npz (disp_mm and sigma_mm (S, 3, T) on a daily grid for the stations with coverage >= c).
"""
import datetime as dt
import gzip
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "gnss"

CONFIG = {
    "tag": "cascadia_2006_2025",
    "bbox": {"lat": [40.0, 50.0], "lon": [-128.0, -118.0]},
    "store_window": ["2006-01-01", "2025-12-31"],                 # days kept in series/
    "main_window": ["2008-01-01", "2025-12-31"],                  # gridded file
    "coverage_min": 0.90,                                         # fraction of days present (gridded file)
    "prefilter_min_years": 8.0,       # holdings must overlap main_window by at least this long (when the list says)
    "plate": "NA",
    "station_list_urls": ["https://geodesy.unr.edu/NGLStationPages/DataHoldings.txt",
                          "https://geodesy.unr.edu/NGLStationPages/llh.out"],
    "directory_url": "https://geodesy.unr.edu/gps_timeseries/IGS20/tenv3/NA/",
    "series_url_patterns": ["https://geodesy.unr.edu/gps_timeseries/IGS20/tenv3/NA/{sta}.NA.tenv3",
                            "https://geodesy.unr.edu/gps_timeseries/tenv3/plates/NA/{sta}.NA.tenv3"],
    "steps_url": "https://geodesy.unr.edu/NGLStationPages/steps.txt",
    "workers": 4,
    "request_delay_s": 0.2,           # pause after every request, per worker
    "timeout_s": 60,
    "retries": 3,
    "keep_raw": True,
    "max_stations": None,             # None: all stations that pass the filters
    "dry_run": False,                 # True: station selection and counts only, no series downloaded
    "rebuild_only": False,            # True: no downloads; rebuild manifest and grid from series/ already on disk
}

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
STA_RE = re.compile(r"^[A-Z0-9]{4}$")
MJD0 = dt.date(1858, 11, 17)


# Files
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, (Path, dt.date)):
        return str(o)
    return o


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w") as f:
        json.dump(jsonable(obj), f, indent=1)
    os.replace(tmp, path)


def fmt_duration(sec):
    if sec < 60:
        return "%.1f s" % sec
    if sec < 3600:
        return "%dm %04.1fs" % (sec // 60, sec % 60)
    return "%dh %02dm %02ds" % (sec // 3600, (sec % 3600) // 60, sec % 60)


# HTTP
_local = threading.local()


def http_get(url, cfg, binary=False):
    """GET with retries; returns (content or None, http status or error text)."""
    last = None
    for attempt in range(int(cfg["retries"])):
        try:
            try:
                import requests
                if not hasattr(_local, "session"):
                    _local.session = requests.Session()
                    _local.session.headers["User-Agent"] = "gnss_download (research; daily tenv3)"
                r = _local.session.get(url, timeout=cfg["timeout_s"])
                code = r.status_code
                body = r.content if binary else r.text
            except ImportError:
                import urllib.error
                import urllib.request
                try:
                    with urllib.request.urlopen(url, timeout=cfg["timeout_s"]) as r:
                        code, raw = r.status, r.read()
                except urllib.error.HTTPError as e:
                    code, raw = e.code, b""
                body = raw if binary else raw.decode("utf-8", "replace")
            if code == 200:
                return body, 200
            last = code
            if code == 404:
                return None, 404
        except Exception as exc:  # network error: retry
            last = "%s: %s" % (type(exc).__name__, exc)
        time.sleep(1.0 + 2.0 * attempt)
    return None, last


# Station selection
def parse_station_list(text):
    """Tolerant parser for NGL station lists (DataHoldings.txt or llh.out); returns {sta: {lat, lon, height, begin, end, n_sol}} (unknown fields None)."""
    out = {}
    for line in text.splitlines():
        tok = line.split()
        if len(tok) < 3 or not STA_RE.match(tok[0]):
            continue
        try:
            lat, lon = float(tok[1]), float(tok[2])
        except ValueError:
            continue
        if lon > 180.0:
            lon -= 360.0
        rec = {"lat": lat, "lon": lon, "height": None, "begin": None, "end": None, "n_sol": None}
        try:
            rec["height"] = float(tok[3])
        except (IndexError, ValueError):
            pass
        di = [i for i, t in enumerate(tok) if DATE_RE.match(t)]
        if len(di) >= 2:
            rec["begin"], rec["end"] = tok[di[0]], tok[di[1]]
            j = (di[2] + 1) if len(di) >= 3 else (di[1] + 1)
            if j < len(tok):
                try:
                    rec["n_sol"] = int(tok[j])
                except ValueError:
                    pass
        out[tok[0]] = rec
    return out


def to_date(s):
    return dt.date.fromisoformat(s)


def overlap_days(b, e, w0, w1):
    lo, hi = max(b, w0), min(e, w1)
    return max(0, (hi - lo).days + 1)


def select_stations(cfg, root):
    lists_dir = root / "station_lists"
    lists_dir.mkdir(parents=True, exist_ok=True)
    stations, source = None, None
    for url in cfg["station_list_urls"]:
        text, code = http_get(url, cfg)
        if text:
            parsed = parse_station_list(text)
            print("station list %s: HTTP %s, %d stations parsed" % (url, code, len(parsed)))
            if parsed:
                (lists_dir / Path(url).name).write_text(text)
                stations, source = parsed, url
                break
        else:
            print("station list %s: unavailable (%s)" % (url, code))
    if not stations:
        raise RuntimeError("no NGL station list could be read; check the URLs in CONFIG['station_list_urls']")
    html, code = http_get(cfg["directory_url"], cfg)
    available = None
    if html:
        available = set(re.findall(r'href="([A-Z0-9]{4})\.%s\.tenv3"' % cfg["plate"], html))
        (lists_dir / "NA_directory_listing.html").write_text(html)
        print("NA directory listing: %d station files" % len(available))
    else:
        print("NA directory listing unavailable (%s): stations are not checked against it" % code)

    (la0, la1), (lo0, lo1) = cfg["bbox"]["lat"], cfg["bbox"]["lon"]
    w0, w1 = (to_date(x) for x in cfg["main_window"])
    min_days = cfg["prefilter_min_years"] * 365.25
    have_dates = sum(1 for r in stations.values() if r["begin"]) > 0.5 * len(stations)
    counts = {"in_list": len(stations), "in_bbox": 0, "not_in_NA_directory": 0, "short_overlap": 0,
              "few_solutions": 0, "selected": 0}
    sel = []
    for sta, r in stations.items():
        if not (la0 <= r["lat"] <= la1 and lo0 <= r["lon"] <= lo1):
            continue
        counts["in_bbox"] += 1
        if available is not None and sta not in available:
            counts["not_in_NA_directory"] += 1
            continue
        ov = None
        if have_dates and r["begin"] and r["end"]:
            ov = overlap_days(to_date(r["begin"]), to_date(r["end"]), w0, w1)
            if ov < min_days:
                counts["short_overlap"] += 1
                continue
            if r["n_sol"] is not None and r["n_sol"] < cfg["coverage_min"] * min_days:
                counts["few_solutions"] += 1
                continue
        sel.append((sta, ov if ov is not None else 0))
    sel.sort(key=lambda x: (-x[1], x[0]))                       # longest overlap first (best stations if stopped)
    if cfg["max_stations"]:
        sel = sel[:int(cfg["max_stations"])]
    counts["selected"] = len(sel)
    print("selection (bbox lat %s, lon %s; main window %s..%s; >= %.1f years of holdings inside it%s): %s"
          % (cfg["bbox"]["lat"], cfg["bbox"]["lon"], cfg["main_window"][0], cfg["main_window"][1],
             cfg["prefilter_min_years"], "" if have_dates else " NOT APPLIED (no dates in the list)", counts))
    return [s for s, _ in sel], stations, source, counts


# One station
def parse_tenv3(text, w0, w1):
    """Rows inside [w0, w1] of an NGL .tenv3 file (columns: README_tenv3.txt)."""
    m0, m1 = (w0 - MJD0).days, (w1 - MJD0).days
    rows = []
    for line in text.splitlines():
        p = line.split()
        if len(p) < 20 or not STA_RE.match(p[0]):
            continue
        try:
            mjd = int(round(float(p[3])))
            if mjd < m0 or mjd > m1:
                continue
            rows.append([mjd, float(p[2]), float(p[7]) + float(p[8]), float(p[9]) + float(p[10]),
                         float(p[11]) + float(p[12]), float(p[13]), float(p[14]), float(p[15]), float(p[16]),
                         float(p[17]), float(p[18]), float(p[19]),
                         float(p[20]) if len(p) > 22 else np.nan, float(p[21]) if len(p) > 22 else np.nan,
                         float(p[22]) if len(p) > 22 else np.nan])
        except (ValueError, IndexError):
            continue
    if not rows:
        return None
    a = np.array(rows, dtype=np.float64)
    a = a[np.argsort(a[:, 0], kind="stable")]
    keep = np.r_[True, np.diff(a[:, 0]) > 0]                     # one solution per day
    return a[keep]


def fetch_station(sta, cfg, root, w0, w1):
    out = root / "series" / ("%s.npz" % sta)
    if out.exists():
        return sta, "exists", None
    text, code, used = None, None, None
    for pat in cfg["series_url_patterns"]:
        url = pat.format(sta=sta)
        text, code = http_get(url, cfg)
        time.sleep(cfg["request_delay_s"])
        if text:
            used = url
            break
    if not text:
        return sta, "failed", str(code)
    a = parse_tenv3(text, w0, w1)
    if a is None:
        return sta, "no days in window", used
    if cfg["keep_raw"]:
        raw = root / "raw" / ("%s.%s.tenv3.gz" % (sta, cfg["plate"]))
        with gzip.open(str(raw) + ".tmp", "wt") as f:
            f.write(text)
        os.replace(str(raw) + ".tmp", raw)
    lat, lon, hgt = (float(np.nanmedian(a[:, k])) if np.isfinite(a[:, k]).any() else np.nan for k in (12, 13, 14))
    if lon > 180.0:
        lon -= 360.0
    dates = np.array([(MJD0 + dt.timedelta(days=int(m))).isoformat() for m in a[:, 0]])
    tmp = root / "series" / ("%s.tmp.npz" % sta)
    np.savez_compressed(tmp, mjd=a[:, 0].astype(np.int32), date=dates, decyr=a[:, 1], east_m=a[:, 2],
                        north_m=a[:, 3], up_m=a[:, 4], antenna_m=a[:, 5], sig_east_m=a[:, 6], sig_north_m=a[:, 7],
                        sig_up_m=a[:, 8], corr_en=a[:, 9], corr_eu=a[:, 10], corr_nu=a[:, 11], lat=lat, lon=lon,
                        height=hgt, url=used)
    os.replace(tmp, out)
    return sta, "ok", used


# Steps, coverage, manifest, grid
def parse_steps(text, w0, w1):
    """Lines of NGL's step database (steps.txt) by station inside the stored window: {sta: [{date, code, line}]}."""
    out = {}
    for line in text.splitlines():
        p = line.split()
        if len(p) < 3 or not STA_RE.match(p[0]):
            continue
        try:
            d = dt.datetime.strptime(p[1].upper(), "%y%b%d").date()
        except ValueError:
            continue
        if w0 <= d <= w1:
            out.setdefault(p[0], []).append({"date": d.isoformat(), "code": p[2], "line": line.strip()})
    return out


def coverage(mjd, w0, w1):
    m0, m1 = (w0 - MJD0).days, (w1 - MJD0).days
    days = mjd[(mjd >= m0) & (mjd <= m1)]
    n = m1 - m0 + 1
    if len(days) == 0:
        return 0.0, n, n
    gaps = np.diff(np.r_[m0 - 1, days, m1 + 1]) - 1
    return len(days) / float(n), int(gaps.max()), n


def build_outputs(cfg, root, sel_info):
    w0, w1 = (to_date(x) for x in cfg["store_window"])
    steps_path = root / "station_lists" / "steps.txt"
    steps = parse_steps(steps_path.read_text(), w0, w1) if steps_path.exists() else {}
    files = sorted((root / "series").glob("*.npz"))
    files = [f for f in files if not f.name.endswith(".tmp.npz")]
    stations = {}
    for f in files:
        z = np.load(f)
        sta = f.stem
        rec = {"lat": float(z["lat"]), "lon": float(z["lon"]), "height": float(z["height"]), "url": str(z["url"]),
               "first_day": str(z["date"][0]), "last_day": str(z["date"][-1]), "n_days_stored": int(len(z["mjd"])),
               "file": "series/%s" % f.name, "sha256": sha256_file(f), "coverage": {}, "longest_gap_days": {},
               "steps_in_store_window": steps.get(sta, [])}
        for a, b in [cfg["main_window"]]:
            c, g, _ = coverage(z["mjd"], to_date(a), to_date(b))
            rec["coverage"]["%s..%s" % (a, b)] = round(c, 4)
            rec["longest_gap_days"]["%s..%s" % (a, b)] = g
        stations[sta] = rec
    print("\nstations downloaded: %d" % len(stations))

    # Gridded main window
    a, b = (to_date(x) for x in cfg["main_window"])
    k = "%s..%s" % tuple(cfg["main_window"])
    keep = sorted(s for s, r in stations.items() if r["coverage"][k] >= cfg["coverage_min"])
    m0 = (a - MJD0).days
    T = (b - a).days + 1
    disp = np.full((len(keep), 3, T), np.nan, np.float32)
    sig = np.full((len(keep), 3, T), np.nan, np.float32)
    for i, sta in enumerate(keep):
        z = np.load(root / stations[sta]["file"])
        idx = z["mjd"] - m0
        ok = (idx >= 0) & (idx < T)
        for c, (pk, sk) in enumerate((("north_m", "sig_north_m"), ("east_m", "sig_east_m"), ("up_m", "sig_up_m"))):
            v = z[pk][ok]
            disp[i, c, idx[ok]] = ((v - np.median(v)) * 1000.0).astype(np.float32)
            sig[i, c, idx[ok]] = (z[sk][ok] * 1000.0).astype(np.float32)
    grid_name = "grid_%s_%s_cov%.2f.npz" % (cfg["main_window"][0], cfg["main_window"][1], cfg["coverage_min"])
    dates = np.array([(a + dt.timedelta(days=j)).isoformat() for j in range(T)])
    if keep:
        np.savez_compressed(root / grid_name, disp_mm=disp, sigma_mm=sig, components=np.array(["north", "east", "up"]),
                            dates=dates, mjd=np.arange(m0, m0 + T, dtype=np.int32), stations=np.array(keep),
                            lat=np.array([stations[s]["lat"] for s in keep]),
                            lon=np.array([stations[s]["lon"] for s in keep]))
        n_steps = sum(1 for s in keep for st in stations[s]["steps_in_store_window"] if a.isoformat() <= st["date"] <= b.isoformat())
        print("\ngrid %s: %d stations x 3 components x %d days; %.2f%% of values missing; %d steps (NGL database) "
              "inside the window" % (grid_name, len(keep), T, 100.0 * np.isnan(disp).mean(), n_steps))
    else:
        print("\nno station meets coverage %.2f in %s: no grid written" % (cfg["coverage_min"], k))
    man = {"tag": cfg["tag"], "created": dt.datetime.now().isoformat(timespec="seconds"), "config": cfg,
           "source": "UNR Nevada Geodetic Laboratory, IGS20 daily final solutions, %s plate-fixed (.tenv3)" % cfg["plate"],
           "columns_reference": "https://geodesy.unr.edu/gps_timeseries/readmes/README_tenv3.txt",
           "selection": sel_info,
           "grid": {"file": grid_name if keep else None, "stations": keep,
                    "values": "disp_mm = position minus its median over the window, mm; NaN = missing day",
                    "sha256": sha256_file(root / grid_name) if keep else None},
           "stations": stations}
    write_json(root / "manifest.json", man)
    print("manifest: %s" % (root / "manifest.json"))


# Main
def main(cfg=CONFIG):
    root = DATA_ROOT / cfg["tag"]
    for sub in ("series", "raw", "station_lists"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    print("data folder: %s" % root)
    print("config: %s" % json.dumps(jsonable(cfg)))
    sel_info = {}
    sel_path = root / "station_lists" / "selected.json"
    if cfg["rebuild_only"] and sel_path.exists():
        with open(sel_path) as f:
            sel_info = json.load(f)
    if not cfg["rebuild_only"]:
        print("\nstation selection", flush=True)
        sel, _, source, counts = select_stations(cfg, root)
        sel_info = {"station_list_source": source, "counts": counts, "selected": sel}
        write_json(root / "station_lists" / "selected.json", sel_info)
        print("\nstep database", flush=True)
        text, code = http_get(cfg["steps_url"], cfg)
        if text:
            (root / "station_lists" / "steps.txt").write_text(text)
            print("steps.txt: %d lines" % len(text.splitlines()))
        else:
            print("steps.txt unavailable (%s); continuing without steps" % code)
        if cfg["dry_run"]:
            n_todo = sum(1 for s in sel if not (root / "series" / ("%s.npz" % s)).exists())
            print("\ndry run: %d stations selected, %d not yet on disk" % (len(sel), n_todo))
            return
        print("\nseries download", flush=True)
        w0, w1 = (to_date(x) for x in cfg["store_window"])
        todo = [s for s in sel if not (root / "series" / ("%s.npz" % s)).exists()]
        print("%d selected, %d already on disk, %d to download with %d workers"
              % (len(sel), len(sel) - len(todo), len(todo), cfg["workers"]), flush=True)
        results = {"ok": [], "failed": {}, "no days in window": []}
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=int(cfg["workers"])) as pool:
            futs = [pool.submit(fetch_station, s, cfg, root, w0, w1) for s in todo]
            for i, fu in enumerate(as_completed(futs), 1):
                sta, status, info = fu.result()
                if status == "ok":
                    results["ok"].append(sta)
                elif status == "failed":
                    results["failed"][sta] = info
                elif status == "no days in window":
                    results["no days in window"].append(sta)
                if i % 25 == 0 or i == len(todo):
                    el = time.time() - t0
                    print("  %d/%d done (ok %d, failed %d, empty %d); %s elapsed, about %s left"
                          % (i, len(todo), len(results["ok"]), len(results["failed"]),
                             len(results["no days in window"]), fmt_duration(el),
                             fmt_duration(el / i * (len(todo) - i))), flush=True)
        sel_info["download"] = results
        if results["failed"]:
            print("failed stations (HTTP status or error): %s" % results["failed"])
    print("\ncoverage, manifest and grid", flush=True)
    build_outputs(cfg, root, sel_info)


if __name__ == "__main__":
    main()
