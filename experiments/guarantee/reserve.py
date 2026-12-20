"""Sets aside 2,000 packages of the unopened 2008-2013 pool for the repeat-run study. Reads identifiers, dates and labels only."""
import numpy as np, pandas as pd, os, sys
D = os.environ.get("KRONO_DIR", "../maldroid_cccs_kronodroid") + "/"
r, e = (pd.read_parquet(D + f"kronodroid-2021-{w}-v1.parquet", columns=["sha256"] + (["Package", "Malware", "HighestModDate"] if w == "real" else [])).drop_duplicates("sha256", keep=False) for w in ("real", "emu"))
for x in (r, e): x["sha256"] = x.sha256.astype(str).str.lower().str.strip()
r = r[r.sha256.isin(set(e.sha256))]; pk = r.Package.astype(str).str.strip(); s = r.sha256.str[0].isin(list("cdef")); k = s & ~pk.isin(set(pk[~s])) & pd.to_datetime(r.HighestModDate.astype(str), errors="coerce").dt.year.between(2008, 2013)
z = r[k].assign(pkg=pk[k]).sort_values("sha256"); assert len(z) == 8253 and z.pkg.nunique() == 8149
u = np.random.default_rng(20261219).choice(np.sort(z.pkg.unique()), 2000, replace=False); q = z[z.pkg.isin(u)]
q[["sha256"]].to_csv(os.path.dirname(os.path.abspath(__file__)) + "/reserved_for_repeat_runs.csv", index=False); print(len(q), "apps", q.Malware.sum(), "malware; left", len(z) - len(q), "apps", z.pkg.nunique() - 2000, "packages", z.Malware.sum() - q.Malware.sum(), "malware")
