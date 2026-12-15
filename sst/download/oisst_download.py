"""Download daily NOAA OISST v2.1 (AVHRR-only, 0.25 deg) subsets from ERDDAP servers into data/sst/<region>/.

The first listed server that covers a chunk of days is used, and any day it lacks is taken from the next one; the source of every day is recorded.
Outputs: oisst_<region>_<start>_<end>.npz (sst, err, dates, lat, lon, present, source, land) and manifest_<region>.json; raw NetCDF chunks are kept in data/sst/raw/ and reused on re-runs.
Requirements: numpy, scipy.
"""
import hashlib
import http.client
import json
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "sst"

CONFIG = {
    "start": "1982-01-01",
    "end": "2025-12-31",
    "regions": {
        "eqpac_140w": {"lat": [-5.0, 10.0], "lon": [-145.0, -135.0], "stride": 1, "variables": ["sst", "err"]},
    },
    "sources": [
        {"name": "coastwatch", "server": "https://coastwatch.pfeg.noaa.gov/erddap", "dataset": "ncdcOisst21Agg"},
        {"name": "upwell", "server": "https://upwell.pfeg.noaa.gov/erddap", "dataset": "ncdcOisst21Agg"},
        {"name": "apdrc", "server": "https://apdrc.soest.hawaii.edu/erddap", "dataset": "hawaii_soest_afc8_9785_907e"},
    ],
    "chunk_days": None,
    "keep_raw": True,
    "dry_run": False,
    "timeout_s": 300,
    "retries": 4,
    "pause_s": 1.0,
}

GRID_RES, GRID_OFFSET = 0.25, 0.125  # OISST cell centres: -89.875 .. 89.875, 0.125 .. 359.875
USER_AGENT = "oisst-download/1.0 (python urllib; research data subset)"

import numpy as np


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
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, float) and not np.isfinite(o):
        return str(o)
    if isinstance(o, (Path, date)):
        return str(o)
    return o


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(jsonable(obj), f, indent=2)


def fmt_bytes(n):
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024 or unit == "GB":
            return ("%d %s" if unit == "B" else "%.1f %s") % (n, unit)
        n /= 1024.0


class ErddapNoData(Exception):
    pass


class ErddapError(Exception):
    pass


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


# HTTP and ERDDAP metadata
def http_get(url, cfg):
    last = None
    for attempt in range(int(cfg["retries"]) + 1):
        if attempt:
            wait = min(60.0, float(cfg["pause_s"]) * 2 ** attempt)
            log("  retry %d/%d in %.0f s (%s)" % (attempt, cfg["retries"], wait, last))
            time.sleep(wait)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=float(cfg["timeout_s"])) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            body = e.read()[:2000].decode("utf-8", "replace")
            if e.code == 404 and "no matching results" in body.lower():
                raise ErddapNoData(body.strip())
            if e.code in (400, 404, 413):
                raise ErddapError("HTTP %d: %s" % (e.code, " ".join(body.split())[:400]))
            last = "HTTP %d" % e.code
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError,
                http.client.IncompleteRead, http.client.RemoteDisconnected) as e:
            last = "%s: %s" % (type(e).__name__, e)
    raise ErddapError("giving up after %d attempts: %s" % (int(cfg["retries"]) + 1, last))


def erddap_info(src, cfg):
    """Dimensions, variables (with their dimension order), attributes and time coverage."""
    url = "%s/info/%s/index.json" % (src["server"], src["dataset"])
    rows = json.loads(http_get(url, cfg).decode("utf-8"))["table"]["rows"]
    dims, var_dims, attrs = {}, {}, {}
    for row_type, name, att, _dtype, value in rows:
        if row_type == "dimension":
            dims[name] = value
        elif row_type == "variable":
            var_dims[name] = [d.strip() for d in value.split(",")] if value else []
        elif row_type == "attribute":
            attrs.setdefault(name, {})[att] = value
    t0, t1 = [float(x) for x in attrs["time"]["actual_range"].split(",")]
    g = attrs.get("NC_GLOBAL", {})
    return {"url": url, "dims": dims, "var_dims": var_dims,
            "t_offset_s": int(round(t0 % 86400.0)),
            "coverage": (_day_of(t0), _day_of(t1)),
            "time_units": attrs["time"].get("units", ""),
            "global": {k: g.get(k) for k in ("title", "id", "institution", "infoUrl", "license",
                                              "references", "product_version", "summary",
                                              "time_coverage_start", "time_coverage_end") if k in g}}


def _day_of(seconds):
    return datetime.fromtimestamp(float(seconds), tz=timezone.utc).date()


# Grid and requests
def snap(lo, hi, stride):
    """Cell centres inside [lo, hi] on the 0.25 deg grid, every `stride` cells."""
    first = np.ceil((lo - GRID_OFFSET) / GRID_RES - 1e-9) * GRID_RES + GRID_OFFSET
    last = np.floor((hi - GRID_OFFSET) / GRID_RES + 1e-9) * GRID_RES + GRID_OFFSET
    if last < first:
        raise ValueError("no grid cells in [%g, %g]" % (lo, hi))
    n = int(np.floor((last - first) / (GRID_RES * stride) + 1e-9)) + 1
    return round(float(first), 4), round(float(first + (n - 1) * GRID_RES * stride), 4), n


def region_grid(reg):
    lat0, lat1 = float(min(reg["lat"])), float(max(reg["lat"]))
    lon0, lon1 = [float(x) % 360.0 for x in reg["lon"]]
    if lon1 <= lon0:
        raise ValueError("longitude range %s crosses 0 deg E (not supported); give it in 0..360 order"
                         % reg["lon"])
    s = int(reg.get("stride", 1))
    la0, la1, nla = snap(lat0, lat1, s)
    lo0, lo1, nlo = snap(lon0, lon1, s)
    return {"lat": (la0, la1, nla), "lon": (lo0, lo1, nlo), "stride": s}


def _iso(d, offset_s):
    return "%sT%02d:%02d:%02dZ" % (d.isoformat(), offset_s // 3600, (offset_s % 3600) // 60, offset_s % 60)


def build_url(src, info, grid, d0, d1, variables, lat_descending=False):
    dims = info["var_dims"][variables[0]]
    parts = []
    for dim in dims:
        if dim == "time":
            parts.append("[(%s):1:(%s)]" % (_iso(d0, info["t_offset_s"]), _iso(d1, info["t_offset_s"])))
        elif dim in ("latitude", "lat"):
            a, b, _ = grid["lat"]
            if lat_descending:
                a, b = b, a
            parts.append("[(%.4f):%d:(%.4f)]" % (a, grid["stride"], b))
        elif dim in ("longitude", "lon"):
            a, b, _ = grid["lon"]
            parts.append("[(%.4f):%d:(%.4f)]" % (a, grid["stride"], b))
        else:  # e.g. zlev (one level, 0 m)
            parts.append("[0:1:0]")
    query = ",".join(v + "".join(parts) for v in variables)
    return "%s/griddap/%s.nc?%s" % (src["server"], src["dataset"], urllib.parse.quote(query, safe=","))


# NetCDF chunks
def read_nc(path, variables):
    """ERDDAP .nc (NetCDF-3) -> dates, ascending lat, lon (0..360), {var: [n, ny, nx] float32}."""
    from scipy.io import netcdf_file
    with netcdf_file(str(path), "r", mmap=False) as nc:
        tv = nc.variables["time"]
        units = tv.units.decode() if isinstance(tv.units, bytes) else str(tv.units)
        if not units.startswith("seconds since 1970-01-01"):
            raise ValueError("unexpected time units %r in %s" % (units, path))
        dates = [_day_of(t) for t in np.asarray(tv[:], dtype=np.float64)]
        latn = "latitude" if "latitude" in nc.variables else "lat"
        lonn = "longitude" if "longitude" in nc.variables else "lon"
        lat = np.asarray(nc.variables[latn][:], dtype=np.float64).copy()
        lon = np.asarray(nc.variables[lonn][:], dtype=np.float64).copy() % 360.0
        data = {}
        for v in variables:
            var = nc.variables[v]
            a = np.asarray(var[:], dtype=np.float32).copy()
            order = list(var.dimensions)
            for k in range(len(order) - 1, -1, -1):  # drop singleton extra axes (zlev)
                if order[k] not in ("time", latn, lonn):
                    if a.shape[k] != 1:
                        raise ValueError("%s has a non-singleton extra axis %s" % (v, order[k]))
                    a = a.take(0, axis=k)
                    del order[k]
            a = a.transpose([order.index("time"), order.index(latn), order.index(lonn)])
            att = var._attributes
            for key in ("_FillValue", "missing_value"):
                if key in att:
                    a[np.isclose(a, np.float32(att[key]), rtol=0, atol=1e-5)] = np.nan
            if "valid_min" in att:
                a[a < float(att["valid_min"]) - 1e-6] = np.nan
            if "valid_max" in att:
                a[a > float(att["valid_max"]) + 1e-6] = np.nan
            data[v] = a
    if lat.size > 1 and lat[1] < lat[0]:
        lat = lat[::-1]
        data = {v: a[:, ::-1, :] for v, a in data.items()}
    return {"dates": dates, "lat": lat, "lon": lon, "data": data}


def fetch_chunk(src, info, grid, d0, d1, variables, raw_dir, cfg):
    """Download one chunk (or reuse an identical earlier download). Returns path or None (no data)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / ("%s_%s.nc" % (d0.isoformat(), d1.isoformat()))
    side = path.with_suffix(".json")
    url = build_url(src, info, grid, d0, d1, variables)
    if path.exists() and side.exists():
        meta = json.loads(side.read_text())
        if meta.get("url") == url and meta.get("sha256") == sha256_file(path):
            try:
                read_nc(path, variables)
                log("  reuse %s" % path.name)
                return path
            except Exception as exc:
                log("  stale raw file %s (%s); downloading again" % (path.name, exc))
    time.sleep(float(cfg["pause_s"]))
    t0 = time.time()
    used = url
    try:
        blob = http_get(url, cfg)
    except ErddapNoData:
        log("  %s: no data for %s .. %s" % (src["name"], d0, d1))
        return None
    except ErddapError as exc:  # e.g. a server that stores latitude north -> south
        if "latitude" not in str(exc).lower() and "lat" not in str(exc).lower():
            raise
        used = build_url(src, info, grid, d0, d1, variables, lat_descending=True)
        log("  retrying with descending latitude (%s)" % str(exc)[:120])
        try:
            blob = http_get(used, cfg)
        except ErddapNoData:
            return None
    tmp = path.with_suffix(".part")
    tmp.write_bytes(blob)
    read_nc(tmp, variables)  # must parse before it is kept
    tmp.replace(path)
    write_json(side, {"url": url, "url_used": used, "url_lat_desc": used if used != url else None,
                        "source": src["name"], "bytes": len(blob), "sha256": sha256_file(path),
                        "seconds": time.time() - t0,
                        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    log("  %s %s .. %s: %s in %.1f s" % (src["name"], d0, d1, fmt_bytes(len(blob)), time.time() - t0))
    return path


# Assembly
def day_ranges(start, end, step=None):
    """Calendar years (step None) or blocks of `step` days."""
    d = start
    while d <= end:
        e = date(d.year, 12, 31) if not step else d + timedelta(days=int(step) - 1)
        e = min(end, e)
        yield d, e
        d = e + timedelta(days=1)


def gap_ranges(dates, present):
    out, i = [], 0
    n = len(dates)
    while i < n:
        if not present[i]:
            j = i
            while j + 1 < n and not present[j + 1]:
                j += 1
            out.append([dates[i].isoformat(), dates[j].isoformat(), j - i + 1])
            i = j + 1
        else:
            i += 1
    return out


def download_region(name, reg, infos, cfg, root, start, end, dry_run):
    grid = region_grid(reg)
    variables = list(reg.get("variables", ["sst"]))
    if variables[0] != "sst":
        variables = ["sst"] + [v for v in variables if v != "sst"]
    ny, nx = grid["lat"][2], grid["lon"][2]
    T = (end - start).days + 1
    dates = [start + timedelta(days=i) for i in range(T)]
    est = T * ny * nx * 4 * len(variables)
    log("region %s: lat %.3f .. %.3f (%d), lon %.3f .. %.3f E (%d), stride %d, %s, %d days -> ~%s"
        % (name, grid["lat"][0], grid["lat"][1], ny, grid["lon"][0], grid["lon"][1], nx, grid["stride"],
           variables, T, fmt_bytes(est)))
    names = [s["name"] for s in cfg["sources"]]
    if dry_run:
        for d0, d1 in day_ranges(start, end, cfg["chunk_days"]):
            for s in cfg["sources"]:
                info = infos.get(s["name"])
                if info and info["coverage"][0] <= d1 and info["coverage"][1] >= d0:
                    log("  plan %s .. %s from %s: %s" % (d0, d1, s["name"],
                        build_url(s, info, grid, max(d0, info["coverage"][0]), min(d1, info["coverage"][1]),
                                  [v for v in variables if v in info["var_dims"]])))
                    break
            else:
                log("  plan %s .. %s: no listed source covers it" % (d0, d1))
        return None

    arrays, lat, lon = {}, None, None
    present = np.zeros(T, dtype=bool)
    source = np.full(T, -1, dtype=np.int8)
    missing_var_days = {v: 0 for v in variables}
    for d0, d1 in day_ranges(start, end, cfg["chunk_days"]):
        i0, i1 = (d0 - start).days, (d1 - start).days
        for si, s in enumerate(cfg["sources"]):
            miss = [i for i in range(i0, i1 + 1) if not present[i]]
            if not miss:
                break
            info = infos.get(s["name"])
            if info is None:
                continue
            c0, c1 = info["coverage"]
            miss = [i for i in miss if c0 <= dates[i] <= c1]
            if not miss:
                continue
            avail = [v for v in variables if v in info["var_dims"]]
            if "sst" not in avail:
                log("  %s has no sst; skipped" % s["name"])
                continue
            a0, a1 = dates[miss[0]], dates[miss[-1]]
            path = fetch_chunk(s, info, grid, a0, a1, avail, root / "raw" / s["name"] / name, cfg)
            if path is None:
                continue
            r = read_nc(path, avail)
            if lat is None:
                lat, lon = r["lat"], r["lon"]
                if lat.size != ny or lon.size != nx:
                    log("  note: server grid %d x %d differs from the planned %d x %d" % (lat.size, lon.size, ny, nx))
                    ny, nx = lat.size, lon.size
                arrays = {v: np.full((T, ny, nx), np.nan, dtype=np.float32) for v in variables}
            elif not (np.allclose(r["lat"], lat, atol=1e-4) and np.allclose(r["lon"], lon, atol=1e-4)):
                raise RuntimeError("grid of %s (%s) differs from earlier chunks" % (path.name, s["name"]))
            for k, d in enumerate(r["dates"]):
                i = (d - start).days
                if 0 <= i < T and not present[i]:
                    for v in avail:
                        arrays[v][i] = r["data"][v][k]
                    for v in variables:
                        if v not in avail:
                            missing_var_days[v] += 1
                    present[i] = True
                    source[i] = si
            if not cfg["keep_raw"]:
                path.unlink()
                path.with_suffix(".json").unlink()
        n_ok = int(present[i0:i1 + 1].sum())
        by = {names[k]: int((source[i0:i1 + 1] == k).sum()) for k in range(len(names))}
        log("  %s .. %s: %d / %d days %s" % (d0, d1, n_ok, i1 - i0 + 1, {k: v for k, v in by.items() if v}))

    if lat is None:
        raise RuntimeError("region %s: no data downloaded" % name)
    out_dir = root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "oisst_%s_%s_%s" % (name, start.isoformat(), end.isoformat())
    out = out_dir / (stem + ".npz")
    if out.exists():
        out = out_dir / ("%s_%s.npz" % (stem, time.strftime("%Y%m%d-%H%M%S")))
        log("  %s exists; writing %s instead" % (stem + ".npz", out.name))
    sst = arrays["sst"]
    land = np.all(np.isnan(sst[present]), axis=0) if present.any() else np.ones((ny, nx), bool)
    lon_pm180 = ((lon + 180.0) % 360.0) - 180.0
    np.savez_compressed(out, dates=np.array([d.isoformat() for d in dates]), lat=lat, lon=lon,
                        lon_pm180=lon_pm180, present=present, source=source,
                        source_names=np.array(names), land=land, **arrays)
    ocean = ~land
    vals = sst[present][:, ocean]
    checks = {"ocean_cells": int(ocean.sum()), "land_cells": int(land.sum()),
              "nan_fraction_ocean_present_days": float(np.isnan(vals).mean()) if vals.size else None,
              "sst_min": float(np.nanmin(vals)) if vals.size else None,
              "sst_max": float(np.nanmax(vals)) if vals.size else None,
              "sst_mean": float(np.nanmean(vals)) if vals.size else None}
    if "err" in arrays:
        ev = arrays["err"][present][:, ocean]
        checks["err_median"] = float(np.nanmedian(ev)) if np.isfinite(ev).any() else None
    gaps = gap_ranges(dates, present)
    manifest = {
        "region": name, "request": reg, "variables": variables,
        "grid": {"lat": [float(lat[0]), float(lat[-1]), int(lat.size)],
                 "lon_0_360": [float(lon[0]), float(lon[-1]), int(lon.size)],
                 "lon_pm180": [float(lon_pm180[0]), float(lon_pm180[-1])],
                 "resolution_deg": GRID_RES * grid["stride"], "stride": grid["stride"]},
        "period": [start.isoformat(), end.isoformat()], "n_days": T,
        "n_present": int(present.sum()), "n_missing": int((~present).sum()),
        "days_by_source": {names[k]: int((source == k).sum()) for k in range(len(names))},
        "missing_ranges": gaps, "variable_missing_days": missing_var_days,
        "checks": checks,
        "sources": {s["name"]: {"server": s["server"], "dataset": s["dataset"],
                                "info": infos[s["name"]] if s["name"] in infos else None}
                    for s in cfg["sources"]},
        "file": out.name, "file_sha256": sha256_file(out), "file_bytes": out.stat().st_size,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "product": "NOAA OISST v2.1 (AVHRR-only), daily, 0.25 deg; DOI https://doi.org/10.25921/RE9P-PT57",
    }
    mpath = out_dir / ("manifest_%s.json" % name)
    if mpath.exists():
        mpath = out_dir / ("manifest_%s_%s.json" % (name, time.strftime("%Y%m%d-%H%M%S")))
    write_json(mpath, manifest)
    log("region %s done: %d / %d days present (%d missing in %d ranges), by source %s; %s (%s)"
        % (name, manifest["n_present"], T, manifest["n_missing"], len(gaps), manifest["days_by_source"],
           out, fmt_bytes(manifest["file_bytes"])))
    log("  checks: %s" % checks)
    return {"npz": out, "manifest": mpath, "n_missing": manifest["n_missing"]}


def main():
    cfg = CONFIG
    root = DATA_ROOT
    start, end = date.fromisoformat(cfg["start"]), date.fromisoformat(cfg["end"])
    log("config: %s" % json.dumps(jsonable(cfg)))
    infos = {}
    for s in cfg["sources"]:
        try:
            info = erddap_info(s, cfg)
        except Exception as exc:
            log("source %s unavailable: %s: %s" % (s["name"], type(exc).__name__, exc))
            continue
        infos[s["name"]] = info
        log("source %s: %s, coverage %s .. %s, time offset %d s, variables %s"
            % (s["name"], info["global"].get("title", s["dataset"]), info["coverage"][0],
               info["coverage"][1], info["t_offset_s"],
               {v: d for v, d in info["var_dims"].items() if v in ("sst", "err", "anom", "ice")}))
    if not infos:
        raise RuntimeError("no ERDDAP source reachable")
    for name, reg in cfg["regions"].items():
        download_region(name, reg, infos, cfg, root, start, end, cfg["dry_run"])


if __name__ == "__main__":
    main()
