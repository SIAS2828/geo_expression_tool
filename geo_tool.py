"""
GEO Expression Tool
Exports GEO data AS IT IS (no sample picking, no labeling, no log transform), plus
per-patient longitudinal sheets, probe audit, quality checks and the series' own description.
Run:  python -m streamlit run geo_tool.py
"""
try:  # makes Python trust the Windows certificate store (fixes SSL errors on some networks)
    import truststore

    truststore.inject_into_ssl()
except Exception:
    pass

import io
import os
import re
import time
import urllib.request

import GEOparse
import numpy as np
import pandas as pd
import streamlit as st
from Bio import Entrez

try:
    from scipy import stats
except ImportError:  # statistics tab needs scipy
    st.error("Please run:  pip install scipy   (then restart the app)")
    st.stop()

st.set_page_config(page_title="GEO Expression Tool", layout="wide")
SYMBOL_COLS = ["gene symbol", "gene_symbol", "symbol", "ilmn_gene", "gene_name"]
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) GEO-Expression-Tool"}
FROM_TEXT = "(from text)"
QC_NEAR = "NEAR BACKGROUND (median within 1 log2 of floor)"
QC_FLAT = "FLAT (sd < 0.3)"


# ------------------------------------------------------------------ search
def search_geo(keywords, retmax, email):
    Entrez.email = email
    q = (f'({keywords}) AND "Homo sapiens"[Organism] AND "gse"[Entry Type] '
         f'AND "Expression profiling by array"[DataSet Type]')
    h = Entrez.esearch(db="gds", term=q, retmax=retmax)
    ids = Entrez.read(h)["IdList"]
    h.close()
    if not ids:
        return pd.DataFrame()
    h = Entrez.esummary(db="gds", id=",".join(ids))
    recs = Entrez.read(h)
    h.close()
    return pd.DataFrame([{
        "GSE": r.get("Accession", ""), "Title": r.get("title", ""),
        "Platform": "GPL" + str(r.get("GPL", "")), "Samples": r.get("n_samples", ""),
        "Type": r.get("gdsType", "")} for r in recs])


# ------------------------------------------------------------------ download
def _soft_url(acc):
    stub = acc[:-3] + "nnn"
    return f"https://ftp.ncbi.nlm.nih.gov/geo/series/{stub}/{acc}/soft/{acc}_family.soft.gz"


def download(url, path, tries=3):
    """Download with size check and retries. Never leaves a 0 KB or half file behind."""
    tmp, last = path + ".part", None
    for attempt in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                expected = int(r.headers.get("Content-Length", 0))
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            size = os.path.getsize(tmp)
            if size == 0:
                raise RuntimeError("server sent 0 bytes")
            if expected and size != expected:
                raise RuntimeError(f"incomplete ({size} of {expected} bytes)")
            os.replace(tmp, path)
            return
        except Exception as e:
            last = e
            if os.path.exists(tmp):
                os.remove(tmp)
            time.sleep(2 * attempt)
    raise RuntimeError(f"download failed after {tries} tries ({last}). Download this link in a browser "
                       f"and put the file in the download folder, keeping its name: {url}")


@st.cache_resource(show_spinner=False)
def load_gse(acc, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{acc}_family.soft.gz")
    if os.path.exists(path) and os.path.getsize(path) == 0:
        os.remove(path)
    if not os.path.exists(path):
        download(_soft_url(acc), path)
    return GEOparse.get_GEO(filepath=path, silent=True)


# ------------------------------------------------------------------ parsing
def first(meta, key):
    v = meta.get(key, [""])
    return v[0] if v else ""


def sample_meta(g):
    """All original sample information, one column per 'key: value' characteristic."""
    m = g.metadata
    row = {"sample": g.name, "title": first(m, "title"), "source_name": first(m, "source_name_ch1")}
    others = []
    for item in m.get("characteristics_ch1", []):
        if ":" in item:
            k, v = item.split(":", 1)
            k, v = k.strip(), v.strip()
            key, n = k, 2
            while key in row:
                key, n = f"{k}_{n}", n + 1
            row[key] = v
        else:
            others.append(item)
    if others:
        row["characteristics_other"] = " | ".join(others)
    return row


def _join(v, limit=30000):
    s = " | ".join(map(str, v)) if isinstance(v, (list, tuple)) else str(v)
    return s[:limit]


def series_info(gse, gpl_id, gsms):
    """The series' own description: design, dates, platform and how the values were processed."""
    rows = [(f"series {k}", _join(gse.metadata.get(k, [])))
            for k in ["title", "summary", "overall_design", "type", "submission_date",
                      "last_update_date", "pubmed_id"]]
    gpl = gse.gpls[gpl_id]
    rows += [("platform", gpl_id), ("platform title", _join(gpl.metadata.get("title", []))),
             ("platform technology", _join(gpl.metadata.get("technology", [])))]
    proc = {}
    for g in gsms.values():
        for p in g.metadata.get("data_processing", []):
            proc[p] = proc.get(p, 0) + 1
    rows.append(("sample data_processing (how values were processed; count of samples)",
                 _join([f"{p} [{n} samples]" for p, n in proc.items()])))
    g0 = next(iter(gsms.values()))
    for k in ["molecule_ch1", "label_ch1", "extract_protocol_ch1"]:
        rows.append((f"sample {k} (first sample)", _join(g0.metadata.get(k, []))))
    return pd.DataFrame(rows, columns=["field", "value"])


def build_dataset(gse):
    counts = {}
    for g in gse.gsms.values():
        p = first(g.metadata, "platform_id")
        counts[p] = counts.get(p, 0) + 1
    gpl_id = max(counts, key=counts.get)

    cols, rows, gsms, coerced = {}, [], {}, 0
    for name, g in gse.gsms.items():
        if first(g.metadata, "platform_id") != gpl_id or g.table.empty:
            continue
        raw = g.table.set_index("ID_REF")["VALUE"]
        num = pd.to_numeric(raw, errors="coerce")
        coerced += int((raw.notna() & num.isna()).sum())  # text values turned into NaN
        cols[name] = num
        rows.append(sample_meta(g))
        gsms[name] = g
    expr = pd.DataFrame(cols)
    expr.index = expr.index.astype(str)

    ann = gse.gpls[gpl_id].table.copy()
    symcol = next((c for c in ann.columns if c.lower() in SYMBOL_COLS), None)
    if symcol is None and "gene_assignment" in ann.columns:  # e.g. Affymetrix Gene ST arrays
        def syms(s):
            out = []
            for part in str(s).split(" /// "):
                bits = part.split(" // ")
                if len(bits) > 1 and bits[1].strip() not in ("", "---"):
                    out.append(bits[1].strip())
            return " /// ".join(dict.fromkeys(out))
        symcol = "Gene Symbol (from gene_assignment)"
        ann[symcol] = ann["gene_assignment"].map(syms)

    meta = pd.DataFrame(rows)
    allv = expr.values[np.isfinite(expr.values)]
    flags = []
    if np.percentile(allv, 99) > 50:
        flags.append("raw intensities? (99th percentile > 50)")
    if allv.min() < 0:
        flags.append("negative values (log-ratio / z-score?)")
    if abs(np.median(allv)) < 0.5:
        flags.append("median near 0 (centered data?)")
    return {"expr": expr, "meta": meta, "gpl": gpl_id, "ann": ann, "symcol": symcol,
            "info": series_info(gse, gpl_id, gsms),
            "floor": float(np.nanpercentile(expr.median(axis=1), 5)),
            "scale": [float(np.percentile(allv, q)) for q in (1, 50, 99)],
            "scale_flags": flags, "n_missing": int(expr.isna().sum().sum()), "n_coerced": coerced,
            "other_platforms": {k: v for k, v in counts.items() if k != gpl_id}}


# ------------------------------------------------------------------ probes -> genes
def collapse(expr, ann, symcol, targets):
    a = ann[["ID", symcol]].copy()
    a.columns = ["probe", "symbol"]
    a["probe"] = a["probe"].astype(str)
    a["symbol"] = a["symbol"].astype(str).str.strip()
    a = a[~a["symbol"].isin(["", "nan", "None"])]
    a["multi"] = a["symbol"].str.contains("///", regex=False)
    a["gene"] = a["symbol"].str.split(r"\s*///\s*", regex=True)
    a = a.explode("gene")
    a["gene"] = a["gene"].str.strip().str.upper()
    tset = {g.upper() for g in targets}
    a = a[a["gene"].isin(tset)]
    on_platform = a.groupby("gene")["probe"].nunique()
    a = a[a["probe"].isin(expr.index)].reset_index(drop=True)  # probes missing here = filtered out by authors
    in_matrix = a.groupby("gene")["probe"].nunique()
    pcounts = {g: (int(n), int(in_matrix.get(g, 0))) for g, n in on_platform.items()}
    a["mean_expr"] = a["probe"].map(expr.mean(axis=1))
    a["low_quality"] = a["probe"].str.endswith(("_x_at", "_s_at"))
    a["min_probe_corr"] = np.nan
    a["chosen"] = False
    a["note"] = ""
    a.loc[a["multi"], "note"] = "excluded: maps to several genes"
    a.loc[a["low_quality"] & ~a["multi"], "note"] = "_x_at/_s_at probe: may cross-hybridize (flag only)"

    out = {}
    for gene, g in a.groupby("gene"):
        clean = g[~g["multi"]]
        if clean.empty:
            continue
        if len(clean) > 1:
            c = expr.loc[clean["probe"]].T.corr().values
            r = c[np.triu_indices(len(clean), 1)].min()
            a.loc[clean.index, "min_probe_corr"] = r
            if r < 0.3:
                a.loc[clean.index, "note"] += " | probes disagree (r<0.3), check manually"
        best = clean["mean_expr"].idxmax()  # highest mean expression wins
        a.loc[best, "chosen"] = True
        out[gene] = expr.loc[a.loc[best, "probe"]]
    collapsed = pd.DataFrame(out).T
    a["note"] = a["note"].str.strip().str.strip("|").str.strip()
    a = a.sort_values(["gene", "mean_expr"], ascending=[True, False]).reset_index(drop=True)
    missing = sorted(tset - set(collapsed.index))
    return collapsed, a, missing, pcounts


def qc_table(expr, audit, floor, centred=False):
    """Is the chosen probe actually measuring something in this dataset?"""
    rows = []
    for _, r in audit[audit["chosen"]].iterrows():
        v = expr.loc[r["probe"]].dropna()
        rows.append({"gene": r["gene"], "probe": r["probe"], "min": v.min(), "median": v.median(),
                     "90th pct": v.quantile(0.9), "max": v.max(), "sd": v.std(),
                     "dataset floor (5% of probes)": floor,
                     "% samples above floor+1": 100 * float((v > floor + 1.0).mean()),
                     QC_NEAR: False if centred else bool(v.median() <= floor + 1.0),
                     QC_FLAT: bool(v.std() < 0.3),
                     "floor check": "skipped: median-centred data has no meaningful floor" if centred else ""})
    return pd.DataFrame(rows)


def outcome_cols(meta):
    """Columns that look like survival / mortality information (name or values)."""
    out = []
    for c in meta.columns:
        if c == "sample":
            continue
        if re.search(r"mortality|outcome|surviv|death|died|dead", c, re.I) or \
                meta[c].astype(str).str.contains(r"surviv|died|deceased", case=False, regex=True).any():
            out.append(c)
    return out


# ------------------------------------------------------------------ longitudinal
def time_parse(v):
    """('D1', 1.0) from 'NS_D1' / 'Day 1' / '24 hr'. Label keeps the original wording of the time part."""
    t = str(v)
    m = (re.search(r"(?<![A-Za-z])(?:day|d|hours?|hrs?|h)[ _=:-]*(\d+(?:\.\d+)?)", t, re.I)
         or re.search(r"(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hours?)\b", t, re.I)
         or re.search(r"(\d+(?:\.\d+)?)", t))
    if not m:
        return t, np.nan
    return m.group(0).strip(), float(m.group(1))


def guess_cols(meta):
    cols = [c for c in meta.columns if c != "sample"]

    def find(pattern, exclude=()):
        return next((c for c in cols if re.search(pattern, c, re.I) and c not in exclude), None)

    subj = find(r"(^|[_ ])id$|patient|subject|individual|donor")  # from text only if YOU choose it
    time_c = find(r"day|time|hour|hrs|visit")
    if time_c is None and "title" in meta.columns and \
            meta["title"].astype(str).str.contains(r"day|\bd\d|\d+\s*h\b", case=False, regex=True).any():
        time_c = "title"
    grp = find(r"disease status|diagnos|endotype|outcome|mortality|sapsii|severity|status|group$|"
               r"condition|cohort|class", exclude=(subj, time_c))
    return subj, time_c, grp


# ------------------------------------------------------------------ patient / time helpers
def extract_ids(meta, src, rx):
    """Patient ID = first capture group of your regex, searched in a text column."""
    try:
        return meta[src].astype(str).str.extract(rx)[0], ""
    except Exception as e:
        return None, f"regex problem: {e} (the pattern needs one ( ) group, e.g. P(\\d+))"


def get_subject(meta, subj, id_src="title", id_rx="", combine=None):
    """Series with one patient ID per sample, or (None, reason)."""
    if not subj:
        return None, "no patient column chosen"
    if subj == FROM_TEXT:
        if not id_rx:
            return None, "type a regex for the patient ID"
        s, err = extract_ids(meta, id_src, id_rx)
        if s is None:
            return None, err
        s = s.fillna(meta["sample"]).astype(str)  # no match = treated as its own single-sample participant
    else:
        s = meta[subj].astype(str)
    if combine:  # same ID used in different groups (e.g. patient 12 in sepsis and in SIRS)
        s = meta[combine].astype(str) + "_" + s
    return s, ""


def time_info(meta, tcol):
    """Time label (original wording), raw number and number in DAYS (hours are divided by 24)."""
    if not tcol:
        return None
    col = meta[tcol]
    parsed = col.map(time_parse)
    lab = parsed.map(lambda x: x[0]).astype(object)
    num = parsed.map(lambda x: x[1]).astype(float)
    hrs = col.astype(str).str.contains(
        r"\d\s*(?:h|hr|hrs|hours?)\b|(?<![A-Za-z])(?:h|hr|hrs|hours?)[ _=:-]*\d", case=False, regex=True)
    days = num.where(~hrs, num / 24.0)
    missing = col.isna() | col.astype(str).str.strip().isin(["", "nan", "None"])
    lab[missing], num[missing], days[missing] = np.nan, np.nan, np.nan
    return pd.DataFrame({"t_label": lab, "t_raw": num, "t_days": days, "hours": hrs & ~missing})


def make_longitudinal(meta, gene_part, subj_s, tinfo, gcol, dup_mode="error"):
    """(long_df, wide_df, info) or (None, None, reason). Uses only original values."""
    if subj_s is None or tinfo is None:
        return None, None, "patient or time column not chosen"
    df = pd.concat([meta.reset_index(drop=True), gene_part.reset_index(drop=True)], axis=1)
    df["_s"] = subj_s.values
    df["_t"], df["_n"], df["_d"] = tinfo["t_label"].values, tinfo["t_raw"].values, tinfo["t_days"].values
    no_time = df["_t"].isna()
    n_no_time = int(no_time.sum())  # e.g. healthy controls sampled once: they stay in *_data only
    df = df[~no_time].reset_index(drop=True)
    if df.empty or df["_s"].nunique() == len(df):
        return None, None, "every patient has only one sample (no repeated measures)"
    genes = list(gene_part.columns)
    ndup = int(df.duplicated(["_s", "_t"]).sum())
    if ndup:
        if dup_mode != "average":  # never drop samples silently
            return None, None, (f"{ndup} samples share the same patient+time (replicates, or a wrong patient "
                                "column). Fix the patient ID, or choose 'average replicates' in Design check.")
        agg = {c: "first" for c in df.columns if c not in genes + ["_s", "_t"]}
        agg.update({g: "mean" for g in genes})
        df = df.groupby(["_s", "_t"], as_index=False).agg(agg)
    base = df
    lg = pd.DataFrame({"subject": base["_s"], "time": base["_t"], "time_number": base["_n"],
                       "time_days": base["_d"]})
    if gcol:
        lg["group"] = base[gcol].values
    lg["sample"] = base["sample"].values
    for g in genes:
        lg[g] = base[g].values
    lg = lg.sort_values(["subject", "time_days", "time"], kind="stable").reset_index(drop=True)

    order = base.drop_duplicates("_t").sort_values(["_d", "_t"], kind="stable")["_t"].tolist()
    wide = pd.DataFrame(index=sorted(base["_s"].unique(), key=lambda x: (len(x), x)))
    wide.index.name = "subject"
    if gcol:
        wide["group"] = base.groupby("_s")[gcol].first()
    srt = base.sort_values(["_d", "_t"], kind="stable")
    wide["n_samples"] = base.groupby("_s").size()
    wide["first_time"] = srt.groupby("_s")["_t"].first()
    wide["last_time"] = srt.groupby("_s")["_t"].last()  # who dropped out early (died / discharged)
    piv = base.pivot(index="_s", columns="_t", values=genes)
    for g in genes:
        for t in order:
            if (g, t) in piv.columns:
                wide[f"{g}_{t}"] = piv[(g, t)]
    return lg, wide, {"subjects": base["_s"].nunique(), "times": len(order), "no_time": n_no_time}


# ------------------------------------------------------------------ statistics (used by the audit tabs)
RNG = np.random.default_rng(2026)
MIN_N = 10  # groups smaller than this are flagged


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    if se == 0:
        return 0.0, np.nan, np.nan, np.nan
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    t = (a.mean() - b.mean()) / se
    return se, df, t, 2 * stats.t.sf(abs(t), df)


def perm_p(a, b, n=5000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    allv, na = np.concatenate([a, b]), len(a)
    obs = a.mean() - b.mean()
    cnt = 0
    for _ in range(n):
        RNG.shuffle(allv)
        cnt += abs(allv[:na].mean() - allv[na:].mean()) >= abs(obs) - 1e-12
    return (cnt + 1) / (n + 1)


def auroc(a, b):
    """Chance that a random A value is higher than a random B value (0.5 = no separation)."""
    return stats.mannwhitneyu(a, b).statistic / (len(a) * len(b))


def auroc_ci(a, b, n=1000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    v = [auroc(RNG.choice(a, len(a)), RNG.choice(b, len(b))) for _ in range(n)]
    return np.percentile(v, [2.5, 97.5])


def bh(p):
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    out = np.full(len(p), np.nan)
    if ok.sum():
        q = p[ok]
        o = np.argsort(q)
        adj = np.empty(len(q))
        adj[o] = np.minimum.accumulate((q[o] * len(q) / (np.arange(len(q)) + 1))[::-1])[::-1]
        out[ok] = np.minimum(adj, 1)
    return out


def hedges(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n1, n2 = len(a), len(b)
    sp = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    if sp == 0:
        return np.nan, np.nan
    g = (1 - 3 / (4 * (n1 + n2) - 9)) * (a.mean() - b.mean()) / sp
    return g, np.sqrt((n1 + n2) / (n1 * n2) + g ** 2 / (2 * (n1 + n2)))


def pool(y, se):
    """DerSimonian-Laird tau2, then Hartung-Knapp-Sidik-Jonkman interval (t, k-1 df)."""
    y, se = np.asarray(y, float), np.asarray(se, float)
    k = len(y)
    w = 1 / se ** 2
    mu_fe = (w * y).sum() / w.sum()
    Q = (w * (y - mu_fe) ** 2).sum()
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (se ** 2 + tau2)
    mu = (ws * y).sum() / ws.sum()
    q = (ws * (y - mu) ** 2).sum() / (k - 1)
    se_hk = np.sqrt(max(1.0, q) / ws.sum())
    tc = stats.t.ppf(0.975, k - 1)
    res = {"k": k, "pooled": mu, "HKSJ lo": mu - tc * se_hk, "HKSJ hi": mu + tc * se_hk,
           "HKSJ p": 2 * stats.t.sf(abs(mu / se_hk), k - 1),
           "I2 %": max(0.0, (Q - (k - 1)) / Q) * 100 if Q > 0 else 0.0, "tau2": tau2}
    if k >= 3:
        tp = stats.t.ppf(0.975, k - 2)
        res["prediction lo"] = mu - tp * np.sqrt(tau2 + se_hk ** 2)
        res["prediction hi"] = mu + tp * np.sqrt(tau2 + se_hk ** 2)
    return res


# ------------------------------------------------------------------ design verification
def design_summary(meta, subj_s, tinfo, gcol, scale_flags, has_outcome):
    """Facts about the design plus plain-language warnings. Nothing is decided for you."""
    info, flags, ct = {"samples": len(meta)}, [], None
    if subj_s is None:
        flags.append(("STOP", "Patient column not chosen: repeated sampling cannot be checked. "
                              "Do not trust any sample-level test yet."))
        return info, flags, ct
    spp = subj_s.value_counts()
    info.update(patients=len(spp), spp_min=int(spp.min()), spp_max=int(spp.max()),
                repeated=bool(spp.max() > 1))
    if info["repeated"]:
        flags.append(("WARN", f"Repeated measures: {int((spp > 1).sum())} of {len(spp)} patients have more "
                              "than one sample. Sample-level tests are NOT valid; use patient-level analyses."))
    if tinfo is not None:
        t = tinfo["t_label"]
        dup = int(pd.DataFrame({"s": subj_s.values, "t": t.values}).dropna(subset=["t"]).duplicated().sum())
        if dup:
            flags.append(("WARN", f"{dup} samples share the same patient and time (replicates, or a wrong patient ID)."))
        if int(t.isna().sum()):
            flags.append(("INFO", f"{int(t.isna().sum())} samples have no time value (e.g. controls sampled once)."))
        if tinfo["hours"].any():
            flags.append(("INFO", "Some time labels look like hours; slopes are expressed per DAY (hours / 24)."))
    elif info["repeated"]:
        flags.append(("WARN", "Time column not chosen although patients have several samples."))
    if gcol:
        g = meta[gcol].astype(str)
        per = pd.DataFrame({"s": subj_s.values, "g": g.values}).groupby("g")["s"].nunique()
        small = per[per < MIN_N]
        if len(small):
            flags.append(("WARN", f"Small groups (fewer than {MIN_N} patients): "
                                  + ", ".join(f"{k} ({v})" for k, v in small.items())))
        chg = pd.DataFrame({"s": subj_s.values, "g": g.values}).groupby("s")["g"].nunique()
        if int((chg > 1).sum()):
            flags.append(("INFO", f"The group column changes inside {int((chg > 1).sum())} patients "
                                  "(it probably contains the day). Choose a column that is constant per patient "
                                  "for patient-level group comparisons."))
        if tinfo is not None:
            ct = pd.crosstab(g, tinfo["t_label"].fillna("(no time)"))
    for f in scale_flags:
        flags.append(("WARN", "Value scale: " + f))
    if not has_outcome:
        flags.append(("INFO", "No outcome / survival column in the GEO metadata of this series."))
    return info, flags, ct


def gene_flags(qc, audit):
    out = {}
    for _, r in qc.iterrows():
        f = []
        if r[QC_NEAR]:
            f.append("near background")
        if r[QC_FLAT]:
            f.append("flat (sd<0.3)")
        out[r["gene"]] = f
    for _, r in audit[audit["chosen"]].iterrows():
        if pd.notna(r["min_probe_corr"]) and r["min_probe_corr"] < 0.3:
            out.setdefault(r["gene"], []).append("probes disagree")
    return out


# ------------------------------------------------------------------ patient-level tables
def patient_table(tab, genes, subj_s, tinfo, dup_mode="error"):
    """One row per patient+time. Returns (df, number of duplicate patient+time rows)."""
    df = tab.reset_index(drop=True).copy()
    df["_subject"] = subj_s.values
    df["_t_label"] = tinfo["t_label"].values if tinfo is not None else np.nan
    df["_t_days"] = tinfo["t_days"].values if tinfo is not None else np.nan
    timed = df["_t_label"].notna()
    ndup = int(df[timed].duplicated(["_subject", "_t_label"]).sum())
    if ndup:
        if dup_mode != "average":
            return None, ndup
        a, rest = df[timed], df[~timed]
        agg = {c: "first" for c in a.columns if c not in list(genes) + ["_subject", "_t_label"]}
        agg.update({g: "mean" for g in genes})
        df = pd.concat([a.groupby(["_subject", "_t_label"], as_index=False).agg(agg), rest], ignore_index=True)
    return df, ndup


def pick_rows(pt, rule, label=None):
    """first = earliest sample of each patient | label = one time label | all = every row."""
    timed = pt["_t_days"].notna()
    if rule == "label":
        return pt[pt["_t_label"] == label]
    if rule == "first":
        idx = pt[timed].groupby("_subject")["_t_days"].idxmin()
        chosen = pt.loc[idx]
        rest = pt[~timed & ~pt["_subject"].isin(chosen["_subject"])]
        return pd.concat([chosen, rest])
    return pt


def slope_table(sub, g, gcol=None):
    """One row per patient with at least 2 different days: OLS slope per day."""
    rows = []
    for s, z in sub.dropna(subset=["_t_days", g]).groupby("_subject"):
        if z["_t_days"].nunique() < 2:
            continue
        z = z.sort_values("_t_days")
        t, y = z["_t_days"].values.astype(float), z[g].values.astype(float)
        tc = t - t.mean()
        rows.append({"subject": s, "slope": np.polyfit(t, y, 1)[0], "first": y[0], "n": len(z),
                     "span": t[-1] - t[0], "last_t": t[-1], "num": (tc * (y - y.mean())).sum(),
                     "den": (tc ** 2).sum(), "group": z[gcol].iloc[0] if gcol else None})
    return pd.DataFrame(rows)


def covar_matrix(sub, covars):
    X = pd.DataFrame(index=sub.index)
    for c in covars:
        v = pd.to_numeric(sub[c], errors="coerce")
        if v.notna().mean() > 0.8:
            X[c] = v
        else:
            X = X.join(pd.get_dummies(sub[c].astype(str), prefix=c, drop_first=True, dtype=float))
    return X


def balance_table(sub, gcol, A, B, covars):
    """Standardised mean difference of every covariate between the two groups."""
    rows = []
    if not covars:
        return pd.DataFrame(columns=["covariate", "mean A", "mean B", "SMD"])
    X = covar_matrix(sub, covars)
    ina = (sub[gcol].astype(str) == A).values
    for c in X.columns:
        a, b = X.loc[ina, c].dropna(), X.loc[~ina, c].dropna()
        if len(a) < 2 or len(b) < 2:
            continue
        sd = np.sqrt((a.var() + b.var()) / 2)
        rows.append({"covariate": c, "mean A": a.mean(), "mean B": b.mean(),
                     "SMD": (a.mean() - b.mean()) / sd if sd > 0 else np.nan})
    return pd.DataFrame(rows)


def adjusted_diff(sub, g, gcol, A, covars):
    """Group difference after adjusting for covariates (ordinary least squares)."""
    X = covar_matrix(sub, covars)
    X.insert(0, "is_A", (sub[gcol].astype(str) == A).astype(float).values)
    y = pd.to_numeric(sub[g], errors="coerce")
    ok = X.notna().all(axis=1) & y.notna()
    X, y = X[ok], y[ok]
    n, k = len(y), X.shape[1] + 1
    if n <= k + 2:
        return np.nan, np.nan, np.nan, n
    M = np.column_stack([np.ones(n), X.values])
    beta = np.linalg.lstsq(M, y.values, rcond=None)[0]
    r = y.values - M @ beta
    cov = (r @ r / (n - k)) * np.linalg.inv(M.T @ M)
    se = np.sqrt(cov[1, 1])
    return beta[1], se, 2 * stats.t.sf(abs(beta[1] / se), n - k), n


# ------------------------------------------------------------------ the three guided analyses
READING = ("Exploratory result from ONE dataset. It is not a biomarker claim: check sample size, effect size "
           "with its uncertainty, confounding, and replication in other datasets first.")


def _flags_text(parts):
    return "; ".join(p for p in parts if p) or "none raised"


def analyse_groups(sel, genes, gcol, A, B, covars, gflags, centred):
    """Two groups at ONE sample per patient: effect size with CI, tests, AUROC, covariate adjustment."""
    sub = sel[sel[gcol].astype(str).isin([A, B])]
    ina = sub[gcol].astype(str) == A
    bal = balance_table(sub, gcol, A, B, covars)
    imb = [f"{r.covariate} SMD {r.SMD:.2f}" for r in bal.itertuples() if pd.notna(r.SMD) and abs(r.SMD) > 0.3]
    rows = []
    for g in genes:
        x = pd.to_numeric(sub.loc[ina, g], errors="coerce").dropna()
        y = pd.to_numeric(sub.loc[~ina, g], errors="coerce").dropna()
        row = {"gene": g, "n_A": len(x), "n_B": len(y)}
        if len(x) < 2 or len(y) < 2:
            row["flags"] = "fewer than 2 samples in a group"
            rows.append(row)
            continue
        gg, se = hedges(x, y)
        lo, hi = auroc_ci(x, y)
        row.update({"mean_A": x.mean(), "mean_B": y.mean(), "median_A": x.median(), "median_B": y.median(),
                    "difference": x.mean() - y.mean(), "effect (Hedges g)": gg, "effect_se": se,
                    "g CI lo": gg - 1.96 * se, "g CI hi": gg + 1.96 * se,
                    "p Welch": welch(x, y)[3], "p Mann-Whitney": stats.mannwhitneyu(x, y).pvalue,
                    "AUROC": auroc(x, y), "AUROC lo": lo, "AUROC hi": hi})
        if covars:
            ad, ase, ap, nu = adjusted_diff(sub, g, gcol, A, covars)
            row.update({"adjusted difference": ad, "adjusted p": ap, "n used in adjustment": nu})
        parts = []
        if min(len(x), len(y)) < MIN_N:
            parts.append(f"small n (<{MIN_N} per group)")
        parts += [f"imbalance: {t}" for t in imb]
        parts += gflags.get(g, [])
        if centred:
            parts.append("median-centred values: effect sizes are not on the same scale as other platforms")
        row["flags"] = _flags_text(parts)
        rows.append(row)
    out = pd.DataFrame(rows)
    out["p Welch, BH over genes"] = bh(out["p Welch"].values) if "p Welch" in out else np.nan
    out["reading"] = READING
    return out, bal


def analyse_trajectory(pt, genes, gcol, include, gflags, centred):
    """Change over time inside patients: one slope per patient, tested across patients."""
    sub = pt if not gcol or not include else pt[pt[gcol].astype(str).isin(include)]
    rows = []
    for g in genes:
        s = slope_table(sub, g)
        row = {"gene": g, "n_patients": len(s)}
        if len(s) < 3:
            row["flags"] = "fewer than 3 patients with 2+ time points"
            rows.append(row)
            continue
        m, sd = s["slope"].mean(), s["slope"].std(ddof=1)
        se = sd / np.sqrt(len(s))
        sd0 = s["first"].std(ddof=1)
        tmax = s["last_t"].max()
        parts = []
        if len(s) < MIN_N:
            parts.append(f"small n (<{MIN_N} patients)")
        short = int((s["last_t"] < tmax - 1e-9).sum())
        if short:
            parts.append(f"{short} patients stop before the last time point (dropout / death / discharge)")
        parts += gflags.get(g, [])
        if centred:
            parts.append("median-centred values: effect sizes are not on the same scale as other platforms")
        row.update({"mean slope per day": m, "slope_se": se, "p one-sample t": 2 * stats.t.sf(abs(m / se), len(s) - 1),
                    "% patients falling": 100 * float((s["slope"] < 0).mean()), "baseline SD": sd0,
                    "effect (std slope, SD/day)": m / sd0 if sd0 > 0 else np.nan,
                    "effect_se": se / sd0 if sd0 > 0 else np.nan, "median samples per patient": s["n"].median(),
                    "median span (days)": s["span"].median(), "flags": _flags_text(parts)})
        rows.append(row)
    out = pd.DataFrame(rows)
    if "p one-sample t" in out:
        out["p, BH over genes"] = bh(out["p one-sample t"].values)
    out["reading"] = READING
    return out


def analyse_slope_diff(pt, genes, gcol, A, B, gflags, centred, n_perm=5000):
    """Do the patient slopes differ between two groups (e.g. died vs survived)?"""
    sub = pt[pt[gcol].astype(str).isin([A, B])]
    rows = []
    for g in genes:
        s = slope_table(sub, g, gcol)
        row = {"gene": g}
        if s.empty:
            row.update({"n_A": 0, "n_B": 0, "flags": "no patient has 2+ time points"})
            rows.append(row)
            continue
        s["group"] = s["group"].astype(str)
        a, b = s[s.group == A], s[s.group == B]
        row.update({"n_A": len(a), "n_B": len(b)})
        if len(a) < 3 or len(b) < 3:
            row["flags"] = "fewer than 3 patients with a slope in a group"
            rows.append(row)
            continue
        se, df, t, pw = welch(a["slope"], b["slope"])
        sd0 = s["first"].std(ddof=1)
        diff = a["slope"].mean() - b["slope"].mean()
        lo, hi = auroc_ci(a["slope"].values, b["slope"].values)
        isA = (s.group == A).values
        f = lambda m: s.loc[m, "num"].sum() / s.loc[m, "den"].sum()
        wdiff = f(isA) - f(~isA)
        perm_hits = 0
        for _ in range(n_perm):
            m = RNG.permutation(isA)
            perm_hits += abs(f(m) - f(~m)) >= abs(wdiff) - 1e-12
        base_p = welch(a["first"], b["first"])[3]
        parts = []
        if min(len(a), len(b)) < MIN_N:
            parts.append(f"small n (<{MIN_N} patients per group)")
        if pd.notna(base_p) and base_p < 0.1:
            parts.append(f"groups differ at baseline (p {base_p:.2f}): slope difference may reflect regression to the mean")
        if a["n"].mean() - b["n"].mean() > 0.75 or b["n"].mean() - a["n"].mean() > 0.75:
            parts.append("groups have different numbers of samples per patient (unequal follow-up)")
        parts += gflags.get(g, [])
        if centred:
            parts.append("median-centred values: effect sizes are not on the same scale as other platforms")
        row.update({"mean slope A": a["slope"].mean(), "mean slope B": b["slope"].mean(), "difference per day": diff,
                    "se (patients)": se, "df": df, "p Welch t": pw,
                    "p permutation (patient-weighted slope)": (perm_hits + 1) / (n_perm + 1),
                    "weighted difference per day": wdiff, "p Mann-Whitney": stats.mannwhitneyu(a["slope"], b["slope"]).pvalue,
                    "AUROC of slope (A>B)": auroc(a["slope"].values, b["slope"].values),
                    "AUROC lo": lo, "AUROC hi": hi, "baseline SD": sd0,
                    "effect (std diff, SD/day)": diff / sd0 if sd0 > 0 else np.nan,
                    "effect_se": se / sd0 if sd0 > 0 else np.nan, "baseline difference p": base_p,
                    "flags": _flags_text(parts)})
        rows.append(row)
    out = pd.DataFrame(rows)
    if "p Welch t" in out:
        out["p Welch, BH over genes"] = bh(out["p Welch t"].values)
    out["reading"] = READING
    return out


# ------------------------------------------------------------------ across datasets
def meta_table(res, ids):
    """res: stored result rows (one per dataset/analysis/gene). Pools the chosen analyses gene by gene."""
    sel = res[res["analysis_id"].isin(ids)].dropna(subset=["effect", "effect_se"])
    rows = []
    for g, d in sel.groupby("gene"):
        d = d.drop_duplicates("analysis_id")
        if len(d) < 2:
            continue
        r = pool(d["effect"].values, d["effect_se"].values)
        signs = np.sign(d["effect"].values)
        loo = []
        if len(d) >= 3:
            for i in range(len(d)):
                m = np.ones(len(d), bool)
                m[i] = False
                loo.append(pool(d["effect"].values[m], d["effect_se"].values[m])["pooled"])
        r.update({"gene": g, "datasets": ", ".join(d["dataset"]), "same direction": f"{int((signs == np.sign(r['pooled'])).sum())} of {len(d)}",
                  "leave-one-out pooled min": min(loo) if loo else np.nan,
                  "leave-one-out pooled max": max(loo) if loo else np.nan})
        warn = []
        if len(d) < 3:
            warn.append("k < 3: interval is very wide; descriptive only")
        elif len(d) < 5:
            warn.append("k < 5: heterogeneity (I2, tau2) is unstable")
        if r["I2 %"] > 75:
            warn.append("high heterogeneity: one pooled number is not meaningful")
        r["flags"] = "; ".join(warn) or "none raised"
        rows.append(r)
    out = pd.DataFrame(rows)
    if len(out):
        out["HKSJ p, BH over genes"] = bh(out["HKSJ p"].values)
        out["reading"] = "Exploratory pooling of a few cohorts; not evidence of a validated biomarker."
        lead = ["gene", "datasets", "k", "pooled", "HKSJ lo", "HKSJ hi", "HKSJ p", "HKSJ p, BH over genes",
                "I2 %", "tau2", "same direction", "leave-one-out pooled min", "leave-one-out pooled max",
                "prediction lo", "prediction hi", "flags", "reading"]
        out = out[[c for c in lead if c in out.columns]]
    return out


# ------------------------------------------------------------------ bookkeeping
KINDS = {"groups": "Compare two groups at one time point (one sample per patient)",
         "trajectory": "Change over time inside patients (trajectory)",
         "slopediff": "Do patient slopes differ between two groups (e.g. died vs survived)"}
EFFECT_COL = {"groups": "effect (Hedges g)", "trajectory": "effect (std slope, SD/day)",
              "slopediff": "effect (std diff, SD/day)"}
COVAR_RX = r"age|gender|sex|bmi|apache|sapsii|saps|sofa|neutro|lymph|severity|site|comorbid|lactate"


def finish(out, kind):
    out = out.copy()
    out["effect"] = out[EFFECT_COL[kind]] if EFFECT_COL[kind] in out else np.nan
    if "effect_se" not in out:
        out["effect_se"] = np.nan
    return out


def collect(ds):
    frames = []
    for acc, d in ds.items():
        for r in d.get("results", []):
            df = r["df"].copy()
            df.insert(0, "analysis_id", r["id"])
            df.insert(0, "dataset", acc)
            df["kind"] = r["kind"]
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def get_tab(d, genes):
    """Original sample info + one value per gene (the chosen probe), cached until genes change."""
    key = (tuple(genes), d["symcol"])
    if d.get("_tkey") != key:
        collapsed, audit, missing, pcounts = collapse(d["expr"], d["ann"], d["symcol"], genes)
        gene_part = collapsed.T.reindex(d["meta"]["sample"]).reset_index(drop=True)
        centred = any("centered" in f for f in d["scale_flags"])
        d.update(_tkey=key, _tab=pd.concat([d["meta"].reset_index(drop=True), gene_part], axis=1),
                 _audit=audit, _qc=qc_table(d["expr"], audit, d["floor"], centred), _pc=pcounts,
                 _missing=missing, _genes=list(collapsed.index), _centred=centred)
    return d["_tab"]


def roles(d):
    """Patient IDs and time information chosen in the Design check tab."""
    combine = d.get("grp_col") if d.get("subj_combine") else None
    subj_s, err = get_subject(d["meta"], d.get("subj_col"), d.get("id_src", "title"), d.get("id_rx", ""), combine)
    tinfo = time_info(d["meta"], d["time_col"]) if d.get("time_col") else None
    return subj_s, err, tinfo


def id_check(d, subj_s, tinfo):
    if subj_s is None:
        return None
    s = subj_s[tinfo["t_label"].notna()] if tinfo is not None else subj_s
    vc = s.value_counts()
    if vc.empty:
        return None
    return {"patients": len(vc), "samples": int(vc.sum()), "min": int(vc.min()), "max": int(vc.max())}


METHODS = [
    "Nothing is filtered, labeled, log-transformed or merged across platforms: *_data holds the original values.",
    "Design check: you confirm patient ID, time and group columns. Tests are only offered for the design you verified.",
    "Patient is the unit of analysis. Several samples of one patient are never treated as independent people.",
    "Two groups at one time: Hedges g with 95% CI, Welch t-test, Mann-Whitney, AUROC with bootstrap CI; "
    "optional covariate adjustment by ordinary least squares; Benjamini-Hochberg over the genes.",
    "Trajectory: OLS slope per patient per day (hours are converted to days), one-sample t-test across patients.",
    "Slope difference between groups: Welch t on patient slopes, patient-weighted slope difference with a patient-level "
    "permutation test, Mann-Whitney, AUROC; baseline imbalance and unequal follow-up are flagged.",
    "Across datasets: DerSimonian-Laird tau2 with the Hartung-Knapp-Sidik-Jonkman t interval (k-1 df), leave-one-out, "
    "prediction interval when k >= 3, Benjamini-Hochberg over genes.",
    "The software never labels a gene a biomarker. Every result carries flags (sample size, imbalance, probe quality, "
    "scale, follow-up) and the sentence: exploratory, needs replication.",
    "A gene that passes none of these checks is not proof of a biomarker, and one that passes them in a single "
    "dataset is not validated. Early diagnosis needs samples taken BEFORE onset, which most GEO series do not have."]


# ------------------------------------------------------------------ excel
def build_excel(ds, genes, meta_tables):
    buf = io.BytesIO()
    summary, audit_rows = [], []
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for acc, d in ds.items():
            if d["symcol"] is None:
                summary.append({"GSE": acc, "status": "SKIPPED: gene symbol column not found"})
                continue
            tab = get_tab(d, genes)
            meta = d["meta"].reset_index(drop=True)
            gene_part = tab[[c for c in tab.columns if c not in meta.columns]]
            tab.to_excel(xw, sheet_name=f"{acc}_data", index=False)
            subj_s, err, tinfo = roles(d)
            lg, wide, info = make_longitudinal(meta, gene_part, subj_s, tinfo, d.get("grp_col"),
                                               d.get("dup_mode", "error"))
            if lg is not None:
                lg.to_excel(xw, sheet_name=f"{acc}_long", index=False)
                wide.to_excel(xw, sheet_name=f"{acc}_wide")
                long_note = (f"{info['subjects']} patients, {info['times']} time points"
                             + (f"; {info['no_time']} samples without a time value left out"
                                if info["no_time"] else ""))
            else:
                long_note = f"not made: {info}"

            audit, qc, pcounts, missing = d["_audit"], d["_qc"], d["_pc"], d["_missing"]
            probes = audit.groupby("probe")["gene"].apply(lambda s: ";".join(sorted(set(s))))
            if len(probes):
                pv = d["expr"].loc[probes.index].T
                pv.columns = [f"{p} ({g})" for p, g in probes.items()]
                pv.index.name = "sample"
                pv.to_excel(xw, sheet_name=f"{acc}_probe_values")
            audit.to_excel(xw, sheet_name=f"{acc}_audit", index=False)
            qc.to_excel(xw, sheet_name=f"{acc}_qc", index=False)
            d["info"].to_excel(xw, sheet_name=f"{acc}_info", index=False)
            res = collect({acc: d})
            if len(res):
                res.to_excel(xw, sheet_name=f"{acc}_analysis", index=False)

            near = qc.loc[qc[QC_NEAR] | qc[QC_FLAT], "gene"].tolist() if len(qc) else []
            dis = audit.loc[audit["chosen"] & (audit["min_probe_corr"] < 0.3), "gene"].tolist()
            probe_ct = "; ".join(f"{g}: {a}/{b}" + (" (some filtered out)" if b < a else "")
                                 for g, (a, b) in sorted(pcounts.items()))
            sd_txt = "; ".join(f"{r['gene']} {r['sd']:.2f}" for _, r in qc.iterrows())
            oc = outcome_cols(meta)
            s1, s50, s99 = d["scale"]
            summary.append({
                "GSE": acc, "status": "OK", "platform": d["gpl"], "samples": len(meta),
                "metadata columns": len(meta.columns) - 1, "genes found": len(d["_genes"]),
                "genes missing": ", ".join(missing),
                "genes near background or flat (check _qc)": ", ".join(near),
                "genes whose probes disagree (r<0.3)": ", ".join(dis),
                "probes per gene: on platform / in matrix": probe_ct, "chosen probe sd": sd_txt,
                "longitudinal sheets": long_note,
                "design verified by user": "yes" if d.get("verified") else "NO",
                "outcome / survival columns": ", ".join(oc) if oc else "NONE FOUND in GEO metadata",
                "all-probe values 1% / median / 99%": f"{s1:.1f} / {s50:.1f} / {s99:.1f}",
                "scale flags": "; ".join(d["scale_flags"]) if d["scale_flags"] else "none",
                "missing / non-numeric values": f"{d['n_missing']} missing, {d['n_coerced']} non-numeric",
                "samples on other platforms (not included)": str(d["other_platforms"]) or ""})
            ds_info, flags, _ = design_summary(meta, subj_s, tinfo, d.get("grp_col"), d["scale_flags"], bool(oc))
            audit_rows.append({"GSE": acc, "patient column": d.get("subj_col") or "", "time column": d.get("time_col") or "",
                               "group column": d.get("grp_col") or "", "patients": ds_info.get("patients", ""),
                               "samples per patient (min-max)": f"{ds_info.get('spp_min', '')}-{ds_info.get('spp_max', '')}",
                               "repeated measures": ds_info.get("repeated", ""), "verified by user": bool(d.get("verified")),
                               "warnings": " | ".join(f"{a}: {b}" for a, b in flags)})
        pd.DataFrame(summary).to_excel(xw, sheet_name="Summary", index=False)
        if audit_rows:
            pd.DataFrame(audit_rows).to_excel(xw, sheet_name="Design_audit", index=False)
        for i, (label, mt) in enumerate(meta_tables.items(), 1):
            mt.to_excel(xw, sheet_name=f"Meta_{i}"[:31], index=False)
        if meta_tables:
            pd.DataFrame({"sheet": [f"Meta_{i}" for i in range(1, len(meta_tables) + 1)],
                          "pooled analyses": list(meta_tables)}).to_excel(xw, sheet_name="Meta_index", index=False)
        pd.DataFrame({"method / policy": METHODS}).to_excel(xw, sheet_name="README_methods", index=False)
    return buf.getvalue()


# ------------------------------------------------------------------ UI
st.title("GEO Expression Tool")
st.caption("Exports every sample with its original GEO information, exactly as published, and guides the "
           "statistics: you verify the design first, the software then offers only the tests that fit it and "
           "shows sample size, effect size, uncertainty and warnings. It never declares a biomarker.")
if "ds" not in st.session_state:
    st.session_state.ds = {}
if "meta_tables" not in st.session_state:
    st.session_state.meta_tables = {}

with st.sidebar:
    email = st.text_input("Your email (NCBI requires this)", "")
    genes_txt = st.text_area("Gene symbols (one per line or comma separated)",
                             "CD177\nS100A8\nS100A9\nMMP8\nSIGLEC9")
    genes = [g.strip().upper() for g in re.split(r"[,\n ]+", genes_txt) if g.strip()]
    keywords = st.text_input("Search keywords", 'sepsis OR "septic shock"')
    retmax = st.slider("Max results", 10, 100, 30)
    cache_dir = st.text_input("Download folder", "geo_cache")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["1. Search and download", "2. Design check", "3. Guided analysis",
                                        "4. Across datasets", "5. Export Excel"])

# ---------------------------------------------------------------- tab 1
with tab1:
    if st.button("Search GEO"):
        if not email:
            st.error("Enter your email in the sidebar first.")
        else:
            with st.spinner("Searching..."):
                st.session_state.results = search_geo(keywords, retmax, email)
    res = st.session_state.get("results")
    if res is not None:
        if res.empty:
            st.warning("Nothing found. Try different keywords.")
        else:
            st.dataframe(res, hide_index=True)
    chosen = st.multiselect("Select datasets", [] if res is None or res.empty else res["GSE"].tolist())
    extra = st.text_input("Or type GSE IDs (comma separated)", "")
    chosen += [x.strip().upper() for x in extra.split(",") if x.strip()]
    if st.button("Download and prepare"):
        for acc in chosen:
            with st.spinner(f"{acc}: downloading (large series can take several minutes)..."):
                try:
                    st.session_state.ds[acc] = build_dataset(load_gse(acc, cache_dir))
                    st.success(f"{acc} ready")
                except Exception as e:
                    st.error(f"{acc} failed: {e}")

# ---------------------------------------------------------------- tab 2
with tab2:
    st.caption("Every GEO series has its own design. Confirm what the columns mean before any test is offered.")
    if not st.session_state.ds:
        st.info("Download a dataset first.")
    for acc, d in st.session_state.ds.items():
        with st.expander(f"{acc} | {d['gpl']} | {len(d['meta'])} samples | "
                         f"{len(d['meta'].columns) - 1} info columns", expanded=True):
            if d["other_platforms"]:
                st.warning(f"This series has samples on other platforms {d['other_platforms']}; "
                           f"only {d['gpl']} is used.")
            if d["symcol"] is None:
                d["symcol"] = st.selectbox("Gene symbol column not found, pick one:",
                                           list(d["ann"].columns), key=f"sc_{acc}")
            else:
                st.caption(f"Gene symbol column: {d['symcol']}")
            info = dict(zip(d["info"]["field"], d["info"]["value"]))
            st.caption("Series: " + info.get("series title", ""))
            proc = [v for k, v in info.items() if k.startswith("sample data_processing")]
            if proc and proc[0]:
                st.caption("How values were processed (from GEO): " + proc[0][:600])
            oc = outcome_cols(d["meta"])
            st.caption("Outcome / survival columns: " + (", ".join(oc) if oc else "NONE found in this series"))

            opts = ["(none)", FROM_TEXT] + [c for c in d["meta"].columns if c != "sample"]
            if "subj_col" not in d:
                d["subj_col"], d["time_col"], d["grp_col"] = guess_cols(d["meta"])

            def pick(label, key, cur):
                i = opts.index(cur) if cur in opts else 0
                v = st.selectbox(label, opts, index=i, key=f"{key}_{acc}")
                return None if v == "(none)" else v

            c1, c2, c3 = st.columns(3)
            with c1:
                d["subj_col"] = pick("Patient ID column", "sj", d["subj_col"])
            with c2:
                d["time_col"] = pick("Time / day column", "tm", d["time_col"])
            with c3:
                d["grp_col"] = pick("Group column", "gp", d["grp_col"])
            if d["subj_col"] == FROM_TEXT:
                r1, r2 = st.columns([1, 2])
                with r1:
                    srcs = [c for c in d["meta"].columns if c != "sample"]
                    cur = d.get("id_src", "title")
                    d["id_src"] = st.selectbox("Search patient ID in", srcs,
                                               index=srcs.index(cur) if cur in srcs else 0, key=f"is_{acc}")
                with r2:
                    d["id_rx"] = st.text_input(
                        "Patient ID pattern (regex, ID = the part in brackets)", d.get("id_rx", ""),
                        key=f"ir_{acc}", help="Examples: Blood_P001_H00 -> P(\\d+)   |   "
                                              "Blood-NS_081_D03 -> _(\\d{3})_   |   patient 001, H0 -> patient (\\d+)")
            o1, o2 = st.columns(2)
            with o1:
                d["subj_combine"] = st.checkbox("Same patient ID appears in different groups: make IDs unique "
                                                "by adding the group", value=d.get("subj_combine", False),
                                                key=f"cb_{acc}")
            with o2:
                d["dup_mode"] = "average" if st.checkbox(
                    "Average replicates (same patient and same time)", value=d.get("dup_mode") == "average",
                    key=f"dm_{acc}") else "error"

            subj_s, err, tinfo = roles(d)
            if err:
                st.info("Patient IDs: " + err)
            dinfo, flags, ct = design_summary(d["meta"], subj_s, tinfo, d["grp_col"], d["scale_flags"], bool(oc))
            chk = id_check(d, subj_s, tinfo)
            if chk:
                st.caption(f"Patients: {chk['patients']} from {chk['samples']} samples with a time value; "
                           f"samples per patient {chk['min']} to {chk['max']}.")
            for level, msg in flags:
                {"STOP": st.error, "WARN": st.warning}.get(level, st.info)(msg)
            if ct is not None:
                st.caption("Samples by group and time (check that this matches the paper's design)")
                st.dataframe(ct)

            if d["symcol"] is not None:
                get_tab(d, genes)
                lost = [g for g, (a, b) in d["_pc"].items() if b < a]
                if lost:
                    st.info("Some probes on the platform are not in this matrix (filtered by the authors): "
                            + ", ".join(lost))
                qc = d["_qc"]
                if len(qc):
                    bad = qc[qc[QC_NEAR] | qc[QC_FLAT]]["gene"].tolist()
                    if bad:
                        st.warning("Quality check: these genes look near background or flat in this "
                                   f"dataset, so differences may be hidden: {', '.join(bad)}")
                    st.dataframe(qc.round(2), hide_index=True)
            st.dataframe(d["meta"].head(30), hide_index=True)
            d["verified"] = st.checkbox(
                "I checked this design (patients, time, groups) and I understand which tests fit it.",
                value=d.get("verified", False), key=f"vf_{acc}")

# ---------------------------------------------------------------- tab 3
with tab3:
    st.caption("Software calculates; you judge. Results show sample size, effect size, uncertainty, warnings; "
               "no gene is called a biomarker.")
    ready = {a: d for a, d in st.session_state.ds.items() if d.get("verified") and d["symcol"] is not None}
    if not ready:
        st.info("Verify a dataset's design in tab 2 first.")
    for acc, d in ready.items():
        with st.expander(f"{acc}: analyses", expanded=False):
            tab = get_tab(d, genes)
            gl = d["_genes"]
            subj_s, err, tinfo = roles(d)
            if subj_s is None:
                st.error("Patient column: " + err)
                continue
            pt, ndup = patient_table(tab, gl, subj_s, tinfo, d.get("dup_mode", "error"))
            if pt is None:
                st.error(f"{ndup} rows share the same patient and time. Fix the patient column, or choose "
                         "'average replicates' in Design check.")
                continue
            gfl = gene_flags(d["_qc"], d["_audit"])
            candidates = [c for c in tab.columns if c not in gl and c != "sample"]
            lowcard = [c for c in candidates if 2 <= tab[c].nunique(dropna=True) <= 12] or candidates
            kind = st.radio("What do you want to ask?", list(KINDS), format_func=KINDS.get, key=f"kd_{acc}")
            gdef = d.get("grp_col") if d.get("grp_col") in lowcard else lowcard[0]
            gcol = st.selectbox("Group column", lowcard, index=lowcard.index(gdef), key=f"gc_{acc}")
            fopts = ["(none)"] + [c for c in lowcard if c != gcol]
            fcol = st.selectbox("Limit to patients where (optional, e.g. disease = Sepsis)", fopts, key=f"fc_{acc}")
            pt_use, flt = pt, ""
            if fcol != "(none)":
                fvals = sorted(pt[fcol].dropna().astype(str).unique())
                keepv = st.multiselect(f"{fcol} is one of", fvals, default=fvals[:1], key=f"fv_{acc}")
                pt_use = pt[pt[fcol].astype(str).isin(keepv)]
                flt = f"{fcol} in [{', '.join(keepv)}]"
            vals = sorted(pt_use[gcol].dropna().astype(str).unique())
            settings = {"kind": kind, "group column": gcol, "limited to": flt}
            ok_to_run, label = True, ""
            if kind in ("groups", "slopediff"):
                a1, a2 = st.columns(2)
                with a1:
                    A = st.selectbox("Group A (case)", vals, key=f"ga_{acc}")
                with a2:
                    B = st.selectbox("Group B (reference)", vals, index=min(1, max(len(vals) - 1, 0)), key=f"gb_{acc}")
                if A == B:
                    st.warning("Group A and B are the same.")
                    ok_to_run = False
                settings.update({"A": A, "B": B})
                label = f"{gcol}: {A} vs {B}"
            if kind == "groups":
                rule = st.radio("Which sample of each patient?", ["first", "label", "all"], key=f"tr_{acc}",
                                format_func={"first": "The earliest sample of each patient",
                                             "label": "A specific time label",
                                             "all": "All samples (only if every patient has one sample)"}.get)
                lab = None
                if rule == "label":
                    labs = sorted(pt_use["_t_label"].dropna().unique().tolist())
                    lab = st.selectbox("Time label", labs, key=f"tl_{acc}") if labs else None
                covc = [c for c in candidates if re.search(COVAR_RX, c, re.I) and c != gcol]
                covars = st.multiselect("Adjust for (optional)", [c for c in candidates if c != gcol],
                                        default=covc[:3], key=f"cv_{acc}")
                settings.update({"time rule": rule + (f" {lab}" if lab else ""), "covariates": ", ".join(covars)})
                label += f" | {rule}{' ' + str(lab) if lab else ''}"
            if kind == "trajectory":
                inc = st.multiselect("Include patients whose group is", vals, default=vals, key=f"in_{acc}")
                settings["included groups"] = ", ".join(inc)
                label = f"{gcol} in [{', '.join(inc)}]"
            aid = f"{acc} | {KINDS[kind].split(' (')[0]} | {label}" + (f" | only {flt}" if flt else "")
            if st.button("Run this analysis", key=f"run_{acc}") and ok_to_run:
                if kind == "groups":
                    sel = pick_rows(pt_use, rule, lab)
                    if rule == "all" and sel["_subject"].duplicated().any():
                        st.error("Some patients have several samples, so 'all samples' would treat one person as "
                                 "many. Choose the earliest sample or a specific time.")
                        out, bal = None, None
                    else:
                        out, bal = analyse_groups(sel, gl, gcol, A, B, covars, gfl, d["_centred"])
                elif kind == "trajectory":
                    out, bal = analyse_trajectory(pt_use, gl, gcol, inc, gfl, d["_centred"]), None
                else:
                    out, bal = analyse_slope_diff(pt_use, gl, gcol, A, B, gfl, d["_centred"]), None
                if out is not None:
                    out = finish(out, kind)
                    for k, v in settings.items():
                        out[k] = v
                    d.setdefault("results", [])
                    d["results"] = [r for r in d["results"] if r["id"] != aid] + [
                        {"id": aid, "kind": kind, "df": out, "balance": bal}]
            for r in d.get("results", []):
                st.markdown(f"**{r['id']}**")
                show = r["df"].drop(columns=[c for c in ("reading", "kind", "effect", "effect_se")
                                             if c in r["df"]]).round(4)
                st.dataframe(show, hide_index=True)
                if r.get("balance") is not None and len(r["balance"]):
                    st.caption("Covariate balance between the groups (SMD above 0.3 = notable imbalance)")
                    st.dataframe(r["balance"].round(3), hide_index=True)
            if d.get("results") and st.button("Clear this dataset's results", key=f"cl_{acc}"):
                d["results"] = []
            if d.get("results"):
                st.caption(READING)

# ---------------------------------------------------------------- tab 4
with tab4:
    st.caption("Pool the SAME question across datasets. Few cohorts give very wide intervals; "
               "read the flags, the leave-one-out range and the direction count, not only the p-value.")
    allres = collect(st.session_state.ds)
    if allres.empty:
        st.info("Run analyses in tab 3 first.")
    else:
        ids = sorted(allres["analysis_id"].unique())
        pick_ids = st.multiselect("Analyses to pool (same type of question)", ids)
        if pick_ids:
            kinds_sel = set(allres[allres["analysis_id"].isin(pick_ids)]["kind"])
            if len(kinds_sel) > 1:
                st.error("These analyses ask different questions. Pool only analyses of the same type.")
            elif len(pick_ids) < 2:
                st.info("Choose at least two analyses.")
            else:
                plats = {a: st.session_state.ds[a]["gpl"] for a in allres[allres["analysis_id"].isin(pick_ids)]["dataset"].unique()}
                st.caption("Platforms: " + ", ".join(f"{a} = {p}" for a, p in plats.items()))
                if len(set(plats.values())) > 1:
                    st.warning("Different platforms: only standardised effect sizes are pooled, never raw values. "
                               "Check that group definitions mean the same thing in every dataset.")
                mt = meta_table(allres, pick_ids)
                if mt.empty:
                    st.info("No gene has results in two or more of the chosen analyses.")
                else:
                    st.dataframe(mt.round(4), hide_index=True)
                    name = st.text_input("Name for this pooled analysis", "pooled analysis")
                    if st.button("Keep this pooled table for the Excel file"):
                        st.session_state.meta_tables[name] = mt
                        st.success("Kept.")
        if st.session_state.meta_tables:
            st.caption("Kept for export: " + ", ".join(st.session_state.meta_tables))

# ---------------------------------------------------------------- tab 5
with tab5:
    st.write(f"Genes: {', '.join(genes)}")
    unver = [a for a, d in st.session_state.ds.items() if not d.get("verified")]
    if unver:
        st.warning("Design not verified yet for: " + ", ".join(unver) + " (Summary will say so).")
    if st.button("Build Excel"):
        if not st.session_state.ds:
            st.error("No datasets loaded.")
        else:
            for a, d in st.session_state.ds.items():
                if d["symcol"] is not None:
                    get_tab(d, genes)
            data = build_excel(st.session_state.ds, genes, st.session_state.meta_tables)
            st.download_button("Download Excel", data, "geo_genes.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            st.caption("Per dataset: *_data, *_long / *_wide, *_probe_values, *_audit, *_qc, *_info, *_analysis "
                       "(your guided analyses). Also Summary, Design_audit, Meta_*, README_methods.")
