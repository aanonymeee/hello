"""Pairwise dependence research toolkit (two financial assets).

Input: dated spot, IV, Smile and Curve observations for two assets. No data are
loaded and no research is executed at import time. Functions are independent
of the source/vendor and accept pandas objects. Only pandas, numpy, scipy,
statsmodels, scikit-learn and matplotlib are required.

Conventions
-----------
* Each row is an observation at an agreed information timestamp. Date labels
  alone do not synchronize closing times in different markets.
* Spot -> log return; IV -> difference (volatility points) or log difference;
  Smile/Curve -> difference, since they can be negative. Levels are descriptive
  unless stationarity/cointegration assumptions are justified.
* Lag +k means X_t is compared with Y_(t+k), NOT causal proof.
* Inference uses paired moving/circular blocks or approximate circular shifts,
  not random i.i.d. shuffling. These require approximately stationary series
  and are not generally valid across structural breaks. Missing rows must not
  silently turn long gaps into ordinary one-session lags.
* All calibration functions are descriptive by default; use an explicit training
  boundary for genuinely out-of-sample dynamic model estimates.

References: Engle (2002), Dynamic Conditional Correlation, JBES,
https://doi.org/10.1198/073500102288618487 ; Székely et al. (2007), Measuring
and Testing Dependence by Correlation of Distances, Annals of Statistics,
https://doi.org/10.1214/009053607000000505 ; Benjamini and Yekutieli (2001),
https://doi.org/10.1214/aos/1013699998 .
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import warnings
import numpy as np
import pandas as pd
from scipy import stats, optimize, special
from sklearn.feature_selection import mutual_info_regression
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller, kpss, coint
from statsmodels.tsa.api import VAR

MATURITIES = ('1M', '2M', '3M', '6M', '12M')
PARAMETERS = ('IV', 'SMILE', 'CURVE')
SURFACE_COLUMNS = tuple(f'{p}_{m}' for p in PARAMETERS for m in MATURITIES)
DEFAULT_COLUMNS = ('SPOT',) + SURFACE_COLUMNS
METHODS = ('pearson', 'spearman', 'kendall', 'mutual_information', 'distance_correlation')


def standardize_asset(data: pd.DataFrame, column_map: Mapping[str, str] | None = None,
                      date_col: str | None = 'Date', iv_unit: str = 'decimal',
                      required: Sequence[str] = DEFAULT_COLUMNS) -> pd.DataFrame:
    """Normalize one asset into a sorted DatetimeIndex and canonical columns.

    Parameters
    ----------
    data : DataFrame
        Raw table for ONE asset; date in a column or DatetimeIndex.
    column_map : dict, optional
        Mapping RAW name -> canonical name, e.g. {'close':'SPOT', 'vol1':'IV_1M'}.
        Unmapped canonical names are accepted. Date is specified separately.
    date_col : str or None
        Raw date column; None uses the existing index. Dates must be unique.
    iv_unit : {'decimal','percent'}
        Percent input is divided by 100 for IV only (20 -> .20).
        Smile and Curve retain their original units: verify definitions first.
    required : sequence of str
        Canonical fields to keep; default is spot and 15 surface parameters.
    Returns
    -------
    DataFrame : numeric canonical values; invalid nonpositive spot/IV -> NaN
        with a warning. No filling, winsorizing or deletion of crisis observations.
    """
    if iv_unit not in ('decimal', 'percent'):
        raise ValueError('iv_unit must be decimal or percent')
    raw = data.copy()
    if date_col is not None:
        dates = pd.to_datetime(raw.pop(date_col), errors='raise')
    else:
        if isinstance(raw.index, pd.RangeIndex):
            raise ValueError('Supply a real date column or a date index.')
        dates = pd.to_datetime(raw.index, errors='raise')
    raw.index = pd.DatetimeIndex(dates, name='Date')
    if raw.index.hasnans or raw.index.has_duplicates:
        raise ValueError('Missing or duplicate dates: resolve explicitly before analysis.')
    raw = raw.rename(columns=dict(column_map or {}))
    if raw.columns.has_duplicates:
        raise ValueError('Duplicate column names after mapping.')
    absent = set(required) - set(raw.columns)
    if absent:
        raise ValueError(f'Missing canonical columns: {sorted(absent)}')
    out = raw.loc[:, list(required)].apply(pd.to_numeric, errors='raise').sort_index()
    out = out.astype(float).replace([np.inf, -np.inf], np.nan)
    for c in out.columns:
        if c.startswith('IV_') and iv_unit == 'percent':
            out[c] /= 100
        if c == 'SPOT' or c.startswith('IV_'):
            bad = out[c].le(0)
            if bad.any():
                warnings.warn(f'{c}: {bad.sum()} nonpositive observations set to NaN.', stacklevel=2)
                out.loc[bad, c] = np.nan
    return out


def data_quality(data: pd.DataFrame, mad_threshold: float = 8.0) -> pd.DataFrame:
    """Report completeness, variation, extremes and robust MAD flags per column.

    Input: numeric asset table; mad_threshold is absolute robust z-score cutoff.
    Output: one row per feature. Flags are diagnostic, NOT deletion instructions.
    """
    rows = []
    for c, s in data.items():
        s = s.replace([np.inf, -np.inf], np.nan)
        med = s.median(); mad = (s-med).abs().median()
        robust_z = (s-med).abs() / (1.4826*mad) if mad > 0 else pd.Series(np.nan, index=s.index)
        rows.append(dict(feature=c, n=len(s), missing=int(s.isna().sum()),
                         missing_pct=s.isna().mean()*100, unique=s.nunique(),
                         mean=s.mean(), std=s.std(), min=s.min(), max=s.max(),
                         skew=s.skew(), excess_kurtosis=s.kurt(),
                         mad_flags=int((robust_z > mad_threshold).sum())))
    return pd.DataFrame(rows).set_index('feature')


def prepare_pair(a: pd.DataFrame, b: pd.DataFrame, mode: str = 'changes',
                 iv_change: str = 'difference', max_gap_days: int | None = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align two canonical asset tables BEFORE computing changes.

    a, b : output of standardize_asset (same timezone / information convention).
    mode : 'changes' or 'levels'. For changes, SPOT -> log return, IV ->
        difference or log difference, Smile/Curve -> arithmetic difference.
    iv_change : 'difference' (decimal vol points) or 'log_difference'.
    max_gap_days : mask changes spanning > this many calendar days; None disables.
    Returns : two tables on the SAME intersection of date labels. Missing raw
        values propagate to changes; no forward filling. The first row is NaN
        in changes mode. A common session can span a holiday in either market;
        use a synchronized calendar or timestamps for interregional inference.
    """
    if mode not in ('levels', 'changes') or iv_change not in ('difference', 'log_difference'):
        raise ValueError('Invalid transformation mode')
    for d in (a, b):
        if not isinstance(d.index, pd.DatetimeIndex) or d.index.has_duplicates:
            raise ValueError('Use unique DatetimeIndex inputs from standardize_asset')
    if a.index.tz != b.index.tz:
        raise ValueError('Normalize information timestamps to the same timezone first.')
    idx = a.index.intersection(b.index).sort_values()
    if len(idx) < 3:
        raise ValueError('Insufficient overlapping dates')
    a, b = a.reindex(idx), b.reindex(idx)
    if mode == 'levels':
        return a.copy(), b.copy()
    def transform(d):
        out = d.diff()
        for c in d.columns:
            if c == 'SPOT' or (c.startswith('IV_') and iv_change == 'log_difference'):
                out[c] = np.log(d[c].where(d[c] > 0)).diff()
        if max_gap_days is not None:
            out.loc[idx.to_series().diff() > pd.Timedelta(days=max_gap_days)] = np.nan
        return out
    return transform(a), transform(b)


def pair_sample(x, y, min_n: int = 20, warn_gaps: bool = True) -> pd.DataFrame:
    """Return aligned finite X/Y sample; Series align by index, arrays by position.

    x, y : one-dimensional Series or equal-length arrays (do not mix types).
    min_n : minimum paired observations. warn_gaps warns about INTERNAL missing
        rows in the overlapping index (not leading/trailing warm-up rows).
    Returns DataFrame ['X','Y']; constant series raise ValueError. For lagged
    models, ensure the resulting index represents consecutive common sessions.
    """
    if isinstance(x, pd.Series) != isinstance(y, pd.Series):
        raise TypeError('Use two Series or two arrays, not a mixture.')
    if not isinstance(x, pd.Series):
        x, y = np.asarray(x), np.asarray(y)
        if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
            raise ValueError('Arrays must be one-dimensional and equally long')
        x, y = pd.Series(x), pd.Series(y)
    if x.index.has_duplicates or y.index.has_duplicates:
        raise ValueError('Duplicate sample index')
    raw = pd.concat([x.rename('X'), y.rename('Y')], axis=1, join='inner').sort_index()
    raw = raw.astype(float).replace([np.inf, -np.inf], np.nan)
    valid = raw.notna().all(axis=1).to_numpy()
    ids = np.flatnonzero(valid)
    if warn_gaps and len(ids) and not valid[ids[0]:ids[-1]+1].all():
        warnings.warn('Internal missing rows removed. Check session gaps before time-series inference.', stacklevel=2)
    out = raw.dropna()
    if len(out) < min_n or (out.nunique() < 2).any():
        raise ValueError(f'Need >= {min_n} valid pairs and two nonconstant series; n={len(out)}')
    return out


def stationarity_report(data: pd.DataFrame, regression: str = 'c', lags: int = 10,
                        alpha: float = .05) -> pd.DataFrame:
    """ADF, KPSS, Jarque-Bera, Ljung-Box and ARCH-LM per numeric feature.

    data : levels or changes (run separately); regression : 'c' or 'ct';
    lags : lag for Ljung-Box/ARCH-LM; alpha : diagnostic decision threshold.
    Returns table of statistics/p-values and ADF/KPSS interpretation. KPSS
    tabulated p-values may be bounded; serial tests assume regular sessions.
    Rejection/non-rejection is evidence, not proof; breaks can distort tests.
    """
    if regression not in ('c', 'ct') or lags < 1:
        raise ValueError('regression must be c/ct, lags positive')
    rows = []
    for name, s in data.items():
        v = s.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
        row = dict(feature=name, n=len(v))
        if len(v) < max(30, 3*lags+3) or np.std(v) == 0:
            row['status'] = 'insufficient / constant'; rows.append(row); continue
        for label, func in [('adf', lambda: adfuller(v, regression=regression, autolag='AIC')[:2]),
                            ('kpss', lambda: kpss(v, regression=regression, nlags='auto')[:2]),
                            ('jb', lambda: stats.jarque_bera(v)),
                            ('ljung_box', lambda: acorr_ljungbox(v, lags=[lags], return_df=True).iloc[-1].to_numpy()),
                            ('arch_lm', lambda: het_arch(v-v.mean(), nlags=lags)[:2])]:
            try:
                st, p = func(); row.update({f'{label}_stat':st, f'{label}_p':p})
            except (ValueError, np.linalg.LinAlgError) as exc:
                row[f'{label}_error'] = str(exc)
        adf, kp = row.get('adf_p', np.nan), row.get('kpss_p', np.nan)
        row['stationarity'] = ('consistent with stationarity' if adf < alpha <= kp else
            'consistent with nonstationarity' if kp < alpha <= adf else 'inconclusive')
        row['status'] = 'ok'; rows.append(row)
    return pd.DataFrame(rows).set_index('feature')


def _dcor(x: np.ndarray, y: np.ndarray, chunk: int = 256) -> float:
    # Biased (nonnegative) sample distance correlation, exact O(n^2) time,
    # O(chunk*n) memory. Center distance matrices using row means.
    n = len(x); mx = np.empty(n); my = np.empty(n)
    for i in range(0,n,chunk):
        j = min(i+chunk,n)
        mx[i:j] = np.abs(x[i:j,None]-x).mean(axis=1)
        my[i:j] = np.abs(y[i:j,None]-y).mean(axis=1)
    cross = xx = yy = 0.
    for i in range(0,n,chunk):
        j = min(i+chunk,n)
        ax = np.abs(x[i:j,None]-x)-mx[i:j,None]-mx+mx.mean()
        ay = np.abs(y[i:j,None]-y)-my[i:j,None]-my+my.mean()
        cross += np.sum(ax*ay); xx += np.sum(ax*ax); yy += np.sum(ay*ay)
    return float(np.sqrt(np.clip(cross / np.sqrt(xx*yy), 0, 1))) if xx*yy > 0 else np.nan


def _measure(x, y, method, k=5, seed=42):
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    if method == 'pearson': return float(np.corrcoef(x,y)[0,1])
    if method == 'spearman': return float(stats.spearmanr(x,y).statistic)
    if method == 'kendall': return float(stats.kendalltau(x,y).statistic)
    if method == 'distance_correlation': return _dcor(x,y)
    if method == 'mutual_information':
        if not 1 <= k < len(x): raise ValueError('Require 1 <= k < sample size')
        # Symmetrize two finite-sample KNN estimates; MI in nats, not [0,1].
        f = lambda u,v: mutual_info_regression(u.reshape(-1,1),v, discrete_features=False,
                                             n_neighbors=k, random_state=seed)[0]
        return float((f(x,y)+f(y,x))/2)
    raise ValueError(f'Unknown method: {method}')


def dependence_measures(x, y, methods: Sequence[str] = METHODS, k: int = 5,
                        seed: int = 42) -> pd.DataFrame:
    """Static dependence estimates for one feature pair.

    x, y : aligned Series or arrays; methods : pearson, spearman, kendall,
    mutual_information (KNN, nats), distance_correlation (biased V-statistic).
    k : number of MI neighbors; seed : MI jitter reproducibility.
    Returns DataFrame indexed by method, with estimate and effective n.
    No i.i.d. p-values are attached: use dependence_inference for time series.
    Distance correlation is O(n^2); restrict to a documented contiguous period
    if repeated calculations are too expensive.
    """
    d = pair_sample(x,y); u,v = d.to_numpy().T
    return pd.DataFrame([dict(method=m, estimate=_measure(u,v,m,k,seed), n=len(d))
                         for m in methods]).set_index('method')


def _block_indices(n, block_length, rng):
    if not 2 <= block_length <= n//2:
        raise ValueError('Require 2 <= block_length <= n//2')
    starts = rng.integers(0,n,size=int(np.ceil(n/block_length)))
    return ((starts[:,None]+np.arange(block_length))%n).ravel()[:n]


def _interval(values, confidence):
    values = np.asarray(values,float); values = values[np.isfinite(values)]
    if len(values) < 10: return np.nan, np.nan, len(values)
    lo, hi = np.quantile(values, [(1-confidence)/2, (1+confidence)/2])
    return float(lo), float(hi), len(values)


def adjust_pvalues(pvalues, method: str = 'fdr_by', alpha: float = .05) -> pd.DataFrame:
    """Adjust one prespecified family of p-values; NaNs remain NaN.

    pvalues : Series or 1-D array. method : fdr_by (default, arbitrary
    dependence), fdr_bh (independence/positive dependence), holm (FWER), etc.
    Returns DataFrame p_raw, p_adjusted, reject (nullable Boolean).
    """
    p = pd.Series(pvalues,dtype=float); ok = p.notna()
    if ((p[ok]<0)|(p[ok]>1)).any(): raise ValueError('p-values must lie in [0,1]')
    out = pd.DataFrame({'p_raw':p,'p_adjusted':np.nan,'reject':pd.Series(pd.NA,index=p.index,dtype='boolean')})
    if ok.any():
        reject, adj, _, _ = multipletests(p[ok], alpha=alpha, method=method)
        out.loc[ok,'p_adjusted'] = adj; out.loc[ok,'reject'] = reject
    return out


def dependence_inference(x, y, methods: Sequence[str] = ('pearson','spearman','kendall'),
                         n_boot: int = 499, n_shift: int = 499, block_length: int = 20,
                         confidence: float = .95, min_shift: int | None = None,
                         correction: str = 'fdr_by', k: int = 5, seed: int = 42) -> pd.DataFrame:
    """Estimate dependence, paired circular-block confidence intervals and shift tests.

    x,y : stationary aligned observations. n_boot : paired block replicates;
        n_shift : number of circular-shift surrogates (0 disables each procedure).
    block_length : sessions per block. min_shift : minimum cyclic displacement
        of Y relative to X (defaults to block_length). confidence : CI coverage.
    correction : multiplicity method across requested measures; k : MI neighbors.
    seed : RNG seed. Returns estimate, CI, approximate shift p, adjusted p, n,
        number of valid replicates. Signed measures use two-sided |statistic|.
    Null: no special contemporaneous association relative to displaced series;
    shifts preserve marginal serial dependence but destroy time alignment.
    This is approximate under stationarity/mixing; common trends, periodicity,
    structural breaks and long lead-lag dependence invalidate simple calibration.
    Percentile intervals are exploratory for boundary/bias-prone MI/dCor.
    Never use a paired bootstrap distribution as the independence null.
    """
    d = pair_sample(x,y); u,v = d.to_numpy().T; n=len(d)
    if not 0 < confidence < 1 or n_boot < 0 or n_shift < 0:
        raise ValueError('Invalid confidence or number of replicates')
    if n_boot and not 2 <= block_length <= n//2:
        raise ValueError('Invalid block_length')
    ms = block_length if min_shift is None else min_shift
    if n_shift and not 1 <= ms <= n//2: raise ValueError('Invalid min_shift')
    rng=np.random.default_rng(seed)
    # Sample without replacement; enumerate all admissible shifts if requested.
    shifts = rng.choice(np.arange(ms,n-ms+1),size=min(n_shift,n-2*ms+1),replace=False) if n_shift else []
    boot_ids = [_block_indices(n,block_length,rng) for _ in range(n_boot)]
    rows=[]
    for m in methods:
        f=lambda a,b: _measure(a,b,m,k,seed)
        est=f(u,v)
        lo,hi,nb=_interval([f(u[i],v[i]) for i in boot_ids],confidence)
        null=np.array([f(u,np.roll(v,int(j))) for j in shifts]); null=null[np.isfinite(null)]
        p=(1+np.sum(np.abs(null)>=abs(est)))/(1+len(null)) if len(null) else np.nan
        rows.append(dict(method=m,estimate=est,ci_low=lo,ci_high=hi,p_shift=p,n=n,
                         valid_boot=nb,valid_shifts=len(null),block_length=block_length))
    out=pd.DataFrame(rows).set_index('method'); adj=adjust_pvalues(out.p_shift,correction,1-confidence)
    return out.join(adj[['p_adjusted','reject']])


def cross_asset_matrix(a: pd.DataFrame, b: pd.DataFrame, method: str = 'pearson',
                       columns_a: Sequence[str] = SURFACE_COLUMNS, columns_b: Sequence[str] = SURFACE_COLUMNS,
                       min_n: int = 60, common_sample: bool = True, n_shift: int = 0,
                       min_shift: int = 20, correction: str = 'fdr_by', k: int = 5,
                       seed: int = 42, p_method: str = 'shift', hac_lags: int = 20) -> dict:
    """Cross-asset feature-by-feature matrix (15 x 15 by default).

    a,b : prepared tables; method : any supported dependence measure.
    columns_a/b : explicit feature lists; min_n : valid pairs per cell.
    common_sample : use identical complete dates across all chosen fields;
        False uses pairwise deletion (sample sizes differ; not a PSD estimator).
    n_shift : 0 for estimates only; >0 computes approximate circular shift p-values.
    min_shift : exclusion zone; correction : across ALL tested cells for this method.
    p_method : shift (default), hac (Pearson only; asymptotic) or none.
    hac_lags : HAC bandwidth; with p_method=hac, n_shift is not used.
    Shift p-value resolution is bounded by the number of admissible shifts;
    for 225 tests, BY can be very conservative.
    Returns dict estimate, n_obs, p_raw, p_adjusted, reject (DataFrames), long
        (tidy table). Missing/constant cells remain NaN with status explanation.
    Nonlinear methods and resampling across 225 cells can be expensive.
    """
    if method not in METHODS or p_method not in ('shift','hac','none') or (p_method=='hac' and method!='pearson'):
        raise ValueError('Invalid matrix method or inference option')
    aa,bb=a.loc[:,list(columns_a)].align(b.loc[:,list(columns_b)],join='inner',axis=0)
    if common_sample:
        good=aa.replace([np.inf,-np.inf],np.nan).notna().all(axis=1)&bb.replace([np.inf,-np.inf],np.nan).notna().all(axis=1)
        aa,bb=aa.loc[good],bb.loc[good]
    rows=[]
    for ca in columns_a:
        for cb in columns_b:
            row=dict(feature_a=ca,feature_b=cb,estimate=np.nan,n_obs=0,p_raw=np.nan,status='ok')
            try:
                row['n_obs']=int((aa[ca].replace([np.inf,-np.inf],np.nan).notna() & bb[cb].replace([np.inf,-np.inf],np.nan).notna()).sum())
                d=pair_sample(aa[ca],bb[cb],min_n,warn_gaps=False); u,v=d.to_numpy().T
                row['estimate']=_measure(u,v,method,k,seed)
                if p_method=='hac':
                    row['p_raw']=pearson_hac_test(d.X,d.Y,hac_lags=hac_lags)['p_hac']
                elif p_method=='shift' and n_shift:
                    tab=dependence_inference(d.X,d.Y,[method],n_boot=0,n_shift=n_shift,
                                             block_length=min_shift,min_shift=min_shift,k=k,seed=seed)
                    row['p_raw']=tab.loc[method,'p_shift']
            except ValueError as exc:
                row['status']=str(exc)
            rows.append(row)
    long=pd.DataFrame(rows); adj=adjust_pvalues(long.p_raw,correction)
    long['p_adjusted']=adj.p_adjusted; long['reject']=adj.reject
    out={'long':long}
    for col in ('estimate','n_obs','p_raw','p_adjusted','reject'):
        out[col]=long.pivot(index='feature_a',columns='feature_b',values=col).reindex(index=columns_a,columns=columns_b)
    return out


def matched_dependence(a: pd.DataFrame, b: pd.DataFrame, method: str = 'pearson',
                       columns: Sequence[str] = DEFAULT_COLUMNS, min_n: int = 60) -> pd.DataFrame:
    """Compare like-for-like features (SPOT, IV_1M, ..., CURVE_12M).

    a,b : prepared tables; method : supported measure; columns : matched fields;
    min_n : required pairs. Returns one row per parameter/maturity with estimate,
    n_obs, status. Use common_sample matrix for strict same-date comparisons.
    """
    rows=[]
    for c in columns:
        row=dict(feature=c,estimate=np.nan,n_obs=0,status='ok')
        try:
            d=pair_sample(a[c],b[c],min_n); row.update(estimate=_measure(*d.to_numpy().T,method),n_obs=len(d))
        except ValueError as exc: row['status']=str(exc)
        rows.append(row)
    return pd.DataFrame(rows).set_index('feature')


def compare_correlations(x1,y1,x2,y2, method: str = 'pearson', n_boot: int = 999,
                         block_length: int = 20, confidence: float = .95,
                         seed: int = 42) -> dict:
    """Test a difference of two correlations on the same dates, e.g. IV vs spot.

    x1,y1,x2,y2 : four dated Series; all four are jointly aligned and resampled
        in identical circular blocks, retaining dependence across estimates.
    method : pearson/spearman/kendall; n_boot : replicates; block_length : sessions;
    confidence : CI coverage; seed : RNG. Returns correlations, difference,
        paired percentile CI, centered bootstrap two-sided approximate p-value.
    Null: population correlations are equal. No independent Fisher-z assumption.
    Assumes roughly stationary joint data; use changes, not unrelated level trends.
    """
    if method not in ('pearson','spearman','kendall') or n_boot < 20 or not 0<confidence<1:
        raise ValueError('Invalid method, replicates or confidence')
    if not all(isinstance(s,pd.Series) for s in (x1,y1,x2,y2)):
        raise TypeError('Supply four indexed Series')
    d=pd.concat([s.rename(str(i)) for i,s in enumerate((x1,y1,x2,y2))],axis=1,join='inner').sort_index().replace([np.inf,-np.inf],np.nan).dropna()
    if len(d)<30 or (d.nunique()<2).any(): raise ValueError('Insufficient joint observations')
    z=d.to_numpy(float); rng=np.random.default_rng(seed)
    f=lambda q: _measure(q[:,0],q[:,1],method)-_measure(q[:,2],q[:,3],method)
    r1=_measure(z[:,0],z[:,1],method); r2=_measure(z[:,2],z[:,3],method); est=r1-r2
    boot=np.array([f(z[_block_indices(len(z),block_length,rng)]) for _ in range(n_boot)])
    lo,hi,nb=_interval(boot,confidence); boot=boot[np.isfinite(boot)]
    p=(1+np.sum(np.abs(boot-est)>=abs(est)))/(1+len(boot)) if nb else np.nan
    return dict(corr_1=r1,corr_2=r2,difference=est,ci_low=lo,ci_high=hi,p_bootstrap=p,n=len(z),valid_boot=nb)


def _pseudo_obs(x):
    return stats.rankdata(x,method='average')/(len(x)+1.)


def _tail(u,v,q,side):
    a,b=(u>=q,v>=q) if side=='upper' else (u<=1-q,v<=1-q)
    both=int(np.sum(a&b)); nx=int(a.sum()); ny=int(b.sum())
    return both/nx if nx else np.nan, both/ny if ny else np.nan, both,nx,ny


def tail_dependence(x,y, quantiles: Sequence[float] = (.90,.95,.975), n_boot: int = 499,
                    block_length: int = 20, confidence: float = .95,
                    min_exceedances: int = 20, seed: int = 42) -> pd.DataFrame:
    """Finite-threshold upper/lower tail co-exceedance probabilities.

    x,y : aligned changes or standardized innovations; quantiles : high
        thresholds in (.5,1), e.g. .95 tests upper 5% / lower 5%.
    n_boot : paired block replicates (0 skips CIs); block_length : sessions;
    confidence : interval level; min_exceedances : reliability warning cutoff.
    Returns P(Y extreme | X extreme), reverse probability, counts and percentile
        block CIs for both. Ranks are recomputed inside each bootstrap replicate.
    These are FINITE-threshold estimates, not asymptotic tail coefficients.
    Independence benchmark is approximately 1-q; sparse extremes/ties matter.
    """
    if not 0<confidence<1 or n_boot<0: raise ValueError('Invalid bootstrap settings')
    d=pair_sample(x,y,min_n=40); a,b=d.to_numpy().T; n=len(d)
    u,v=_pseudo_obs(a),_pseudo_obs(b); rng=np.random.default_rng(seed)
    boots=[]
    for _ in range(n_boot):
        i=_block_indices(n,block_length,rng); boots.append((_pseudo_obs(a[i]),_pseudo_obs(b[i])))
    rows=[]
    for q in quantiles:
        if not .5<q<1: raise ValueError('quantiles must lie in (.5,1)')
        for side in ('upper','lower'):
            yx,xy,both,nx,ny=_tail(u,v,q,side)
            reps=[_tail(ub,vb,q,side)[:2] for ub,vb in boots]
            c1=_interval([r[0] for r in reps],confidence); c2=_interval([r[1] for r in reps],confidence)
            rows.append(dict(quantile=q,tail=side,p_y_given_x=yx,p_x_given_y=xy,
                y_given_x_ci_low=c1[0],y_given_x_ci_high=c1[1],x_given_y_ci_low=c2[0],x_given_y_ci_high=c2[1],
                joint_count=both,x_count=nx,y_count=ny,n=n,independence_benchmark=1-q,
                sparse=min(nx,ny)<min_exceedances))
    return pd.DataFrame(rows).set_index(['quantile','tail'])


def fit_copulas(x,y, df_bounds: tuple[float,float] = (2.05,100.0)) -> pd.DataFrame:
    """Fit Gaussian and Student-t copulas by maximum pseudo-likelihood.

    x,y : paired stationary observations (ideally filtered innovations if
        interpreting innovation copulas). df_bounds : search interval for t df.
    Returns fitted rho, df, pseudo-loglikelihood, pseudo-AIC/BIC, asymptotic
        lower/upper tail dependence, convergence and n. Gaussian tails = 0
        for |rho|<1; t tail coefficient is symmetric. Pseudo-AIC/BIC are
        descriptive rankings on identical observations, not formal iid tests.
    Uses empirical rank margins, no parametric marginal distribution assumption.
    Serial dependence, ties and finite samples affect estimates; not a causal model.
    """
    if not 2<df_bounds[0]<df_bounds[1]: raise ValueError('Require 2 < lower < upper df')
    d=pair_sample(x,y,min_n=60); a,b=d.to_numpy().T; n=len(d)
    u=np.column_stack([_pseudo_obs(a),_pseudo_obs(b)]); z=stats.norm.ppf(u)
    def gauss_nll(r):
        rho=float(r); det=1-rho*rho
        q=(z[:,0]**2-2*rho*z[:,0]*z[:,1]+z[:,1]**2)/det
        return float(.5*np.sum(np.log(det)+q-(z*z).sum(axis=1)))
    g=optimize.minimize_scalar(gauss_nll,bounds=(-.995,.995),method='bounded')
    def t_nll(p):
        rho,nu=p; zz=stats.t.ppf(u,df=nu); det=1-rho*rho
        q=(zz[:,0]**2-2*rho*zz[:,0]*zz[:,1]+zz[:,1]**2)/det
        log_joint=(special.gammaln((nu+2)/2)-special.gammaln(nu/2)-np.log(nu*np.pi)
                   -.5*np.log(det)-(nu+2)/2*np.log1p(q/nu))
        return float(-np.sum(log_joint-stats.t.logpdf(zz,df=nu).sum(axis=1)))
    fits=[optimize.minimize(t_nll,[g.x,np.clip(nu,*df_bounds)],bounds=[(-.995,.995),df_bounds],method='L-BFGS-B') for nu in (4.,10.,30.)]
    t=min([r for r in fits if r.success] or fits,key=lambda r:r.fun)
    rho,nu=t.x; tail=2*stats.t.cdf(-np.sqrt((nu+1)*(1-rho)/(1+rho)),df=nu+1)
    rows=[]
    for name,r,df,nll,k,td,success in [('Gaussian',g.x,np.inf,g.fun,1,0.,g.success),('Student_t',rho,nu,t.fun,2,tail,t.success)]:
        rows.append(dict(copula=name,rho=r,df=df,pseudo_loglik=-nll,pseudo_aic=2*k+2*nll,
                         pseudo_bic=np.log(n)*k+2*nll,lambda_lower=td,lambda_upper=td,converged=bool(success),n=n))
    return pd.DataFrame(rows).set_index('copula')


def rolling_dependence(x,y, windows: Sequence[int] = (21,63,126,252),
                       method: str = 'pearson', min_fraction: float = 1.) -> pd.DataFrame:
    """Trailing rolling Pearson or Spearman correlation, indexed at window end.

    x,y : Series or arrays; windows : lengths in common observations;
    method : pearson or spearman; min_fraction : fraction of valid pairs in each
    trailing window (default all). Returns DataFrame, one column per window.
    Preserves internal missing rows on shared index. Includes current observation;
    shift(1) if using this value before observing the current session.
    Rolling values are overlapping, so do not treat them as independent data.
    """
    if method not in ('pearson','spearman') or not 0<min_fraction<=1: raise ValueError('Invalid rolling options')
    pair_sample(x,y,min_n=3)
    if not isinstance(x,pd.Series): x,y=pd.Series(x),pd.Series(y)
    d=pd.concat([x.rename('X'),y.rename('Y')],axis=1,join='inner').sort_index().replace([np.inf,-np.inf],np.nan)
    out=pd.DataFrame(index=d.index)
    for w in windows:
        if w<3: raise ValueError('window must be >=3')
        minimum=max(3,int(np.ceil(w*min_fraction)))
        if method=='pearson': s=d.X.rolling(w,min_periods=minimum).corr(d.Y)
        else:
            vals=[]
            for i in range(len(d)):
                z=d.iloc[max(0,i-w+1):i+1].dropna()
                vals.append(_measure(*z.to_numpy().T,'spearman') if len(z)>=minimum else np.nan)
            s=pd.Series(vals,index=d.index)
        out[f'{method}_{w}']=s.clip(-1,1)
    return out


def ewma_dependence(x,y, decay: float = .94, warmup: int = 30) -> pd.DataFrame:
    """Exponentially weighted covariance and correlation (zero-mean shocks).

    x,y : stationary shock series; decay : EWMA lambda in (0,1); warmup :
        initial historical observations. Returns covariance, variance_x/y and
        correlation, indexed at t; each row uses shocks through t-1 only.
    Initial warmup rows are NaN. No parameter fit. For materially nonzero-mean
    series, demean using training data or fit an explicit mean model first.
    """
    if not 0<decay<1 or warmup<5: raise ValueError('Invalid EWMA settings')
    d=pair_sample(x,y,min_n=warmup+2); z=d.to_numpy(); cov=z[:warmup].T@z[:warmup]/warmup
    records=np.full((len(z),4),np.nan)
    for t in range(warmup,len(z)):
        records[t]=cov[0,1],cov[0,0],cov[1,1],cov[0,1]/np.sqrt(cov[0,0]*cov[1,1])
        cov=decay*cov+(1-decay)*np.outer(z[t],z[t])
    return pd.DataFrame(records,index=d.index,columns=['covariance','variance_x','variance_y','correlation'])


def lead_lag_dependence(x,y, max_lag: int = 10, method: str = 'pearson', n_shift: int = 499,
                        min_shift: int = 20, correction: str = 'fdr_by', seed: int = 42) -> pd.DataFrame:
    """Cross-correlation function with approximate time-shift inference.

    x,y : stationary series on a consecutive synchronized common session index.
    max_lag : lags -K,...,+K. Positive k means X_t vs Y_(t+k), X leads Y.
    method : pearson/spearman/kendall. n_shift : cyclic surrogate count;
    min_shift : exclusion zone (at least max_lag+1); correction : across lags.
    Returns lag, estimate, n_obs, p_shift, p_adjusted, reject.
    No causality claim: market close timing, common factors and autocorrelation
    may generate lead-lag patterns. Internal missing rows raise a warning.
    """
    if max_lag<0 or n_shift<0 or method not in ('pearson','spearman','kendall'): raise ValueError('Invalid lead-lag settings')
    d=pair_sample(x,y,min_n=max(30,2*max_lag+10)); a,b=d.to_numpy().T; n=len(d)
    ms=max(min_shift,max_lag+1)
    if n_shift and ms>n//2: raise ValueError('Not enough observations for requested shifts')
    rng=np.random.default_rng(seed)
    shifts=rng.choice(np.arange(ms,n-ms+1),min(n_shift,n-2*ms+1),replace=False) if n_shift else []
    def align(u,v,k):
        if k>0:return u[:-k],v[k:]
        if k<0:return u[-k:],v[:k]
        return u,v
    rows=[]
    for lag in range(-max_lag,max_lag+1):
        u,v=align(a,b,lag); est=_measure(u,v,method)
        null=np.array([_measure(*align(a,np.roll(b,int(s)),lag),method) for s in shifts]); null=null[np.isfinite(null)]
        p=(1+(np.abs(null)>=abs(est)).sum())/(1+len(null)) if len(null) else np.nan
        rows.append(dict(lag=lag,estimate=est,n_obs=len(u),p_shift=p,valid_shifts=len(null)))
    out=pd.DataFrame(rows).set_index('lag'); return out.join(adjust_pvalues(out.p_shift,correction)[['p_adjusted','reject']])


def partial_dependence(x: pd.Series,y: pd.Series, controls: pd.DataFrame,
                       hac_lags: int = 10, n_boot: int = 499, block_length: int = 20,
                       confidence: float = .95, seed: int = 42) -> dict:
    """Linear partial correlation and HAC regression conditional on controls.

    x,y : indexed Series, controls : dated numeric DataFrame (e.g. spot returns
        or benchmark factors observable at the same time); no duplicate names.
    hac_lags : Newey-West bandwidth; n_boot : paired block replicates (0 skips);
    block_length : sessions; confidence : CI coverage; seed : random seed.
    Returns residual Pearson correlation, block CI, coefficient of X in
        Y ~ X + controls, HAC SE and p-value, regression R2, n.
    The coefficient is a conditional sensitivity, not the partial correlation.
    Conditioning on simultaneous controls does not establish causal effects.
    """
    if controls.columns.has_duplicates or controls.shape[1]==0 or hac_lags<0 or n_boot<0 or not 0<confidence<1: raise ValueError('Invalid controls/settings')
    c=controls.copy(); c.columns=[f'C{i}' for i in range(c.shape[1])]
    d=pd.concat([x.rename('X'),y.rename('Y'),c],axis=1,join='inner').sort_index().replace([np.inf,-np.inf],np.nan).dropna()
    if len(d)<max(30,5*(c.shape[1]+2)): raise ValueError('Insufficient observations for controls')
    z=d.to_numpy(float)
    def resid_corr(v):
        ctrl=np.column_stack([np.ones(len(v)),v[:,2:]])
        if np.linalg.matrix_rank(ctrl)<ctrl.shape[1]: return np.nan
        res=v[:,:2]-ctrl@np.linalg.lstsq(ctrl,v[:,:2],rcond=None)[0]
        if np.any(np.std(res,axis=0)<1e-12*np.maximum(1e-12,np.std(v[:,:2],axis=0))): return np.nan
        return _measure(res[:,0],res[:,1],'pearson')
    est=resid_corr(z)
    design=sm.add_constant(d.drop(columns='Y'),has_constant='add')
    if np.linalg.matrix_rank(design)<design.shape[1] or not np.isfinite(est): raise ValueError('Collinear controls or zero residual variance')
    fit=sm.OLS(d.Y,design).fit(cov_type='HAC',cov_kwds={'maxlags':min(hac_lags,len(d)-1)},use_t=True)
    rng=np.random.default_rng(seed); ci=_interval([resid_corr(z[_block_indices(len(z),block_length,rng)]) for _ in range(n_boot)],confidence)
    return dict(partial_corr=est,ci_low=ci[0],ci_high=ci[1],beta_x=fit.params['X'],hac_se=fit.bse['X'],
                p_hac=fit.pvalues['X'],r2=fit.rsquared,n=len(d),valid_boot=ci[2],model=fit)


def var_granger(x,y, max_lag: int = 10, criterion: str = 'bic', force_min_lag: bool = False,
                correction: str = 'holm') -> dict:
    """Bivariate VAR and bidirectional Granger predictability tests.

    x,y : stationary series on consecutive common sessions. max_lag : upper
        lag bound; criterion : aic/bic/hqic/fpe; force_min_lag : if chosen lag
        is zero, optionally fit VAR(1) as explicit exploratory override.
    correction : p-value adjustment over both directions. Returns lag selection,
        fitted model, stability flag, residual whiteness test, directional F tests.
    If lag 0 is selected and not overridden, directional tests are not performed.
    Conventional VAR F tests rely on model assumptions (e.g. well-behaved errors);
    interpret cautiously under heteroskedasticity or post-selection. Use the HAC
    lag regression below as an additional robustness check. No structural causality.
    """
    if criterion not in ('aic','bic','hqic','fpe') or max_lag<1: raise ValueError('Invalid VAR settings')
    d=pair_sample(x,y,min_n=max(60,5*max_lag+10)); d=(d-d.mean())/d.std()
    model=VAR(d.reset_index(drop=True)); selection=model.select_order(maxlags=max_lag)
    selected=int(selection.selected_orders[criterion]); lag=max(1,selected) if force_min_lag else selected
    fit=model.fit(lag); rows=[]
    for cause,effect in [('X','Y'),('Y','X')]:
        if lag==0: st=p=np.nan
        else:
            test=fit.test_causality(effect,[cause],kind='f'); st,p=float(test.test_statistic),float(test.pvalue)
        rows.append(dict(direction=f'{cause} -> {effect}',statistic=st,p_raw=p))
    tab=pd.DataFrame(rows).set_index('direction'); tab=tab.join(adjust_pvalues(tab.p_raw,correction)[['p_adjusted','reject']])
    whiteness=None
    if lag>0:
        try: whiteness=fit.test_whiteness(nlags=max(lag+1,min(20,lag+10)),adjusted=True)
        except (ValueError,np.linalg.LinAlgError): pass
    return dict(selected_lag=selected,fitted_lag=lag,stable=bool(fit.is_stable()) if lag else True,
                whiteness_p=float(whiteness.pvalue) if whiteness is not None else np.nan,
                tests=tab,selection=selection,model=fit,n=len(d))


def hac_granger(x,y, lags: int = 5, hac_lags: int = 10, correction: str = 'holm') -> pd.DataFrame:
    """HAC-robust joint Wald test of lagged predictive coefficients in both directions.

    x,y : stationary consecutive-session series. lags : prespecified VAR order;
    hac_lags : Newey-West bandwidth; correction : adjust two directional tests.
    Tests H0: all coefficients on lags of cause are zero, conditional on own lags.
    Returns Wald chi-square, p_raw, adjusted p, reject, n. Asymptotic inference;
    select lags on a separate training period for confirmatory inference.
    """
    if lags<1 or hac_lags<0: raise ValueError('Invalid lag settings')
    d=pair_sample(x,y,min_n=max(60,5*lags+10)); d=(d-d.mean())/d.std()
    lagged=pd.concat([d]+[d.shift(i).add_suffix(f'_L{i}') for i in range(1,lags+1)],axis=1).dropna()
    design=sm.add_constant(lagged.drop(columns=['X','Y']),has_constant='add')
    if np.linalg.matrix_rank(design)<design.shape[1]: raise ValueError('Singular lag design')
    rows=[]
    for cause,effect in [('X','Y'),('Y','X')]:
        fit=sm.OLS(lagged[effect],design).fit(cov_type='HAC',cov_kwds={'maxlags':min(hac_lags,len(lagged)-1)})
        r=np.zeros((lags,len(design.columns)))
        for i in range(1,lags+1):r[i-1,design.columns.get_loc(f'{cause}_L{i}')]=1
        w=fit.wald_test(r,use_f=False,scalar=True)
        rows.append(dict(direction=f'{cause} -> {effect}',wald=float(w.statistic),p_raw=float(w.pvalue),n=len(lagged)))
    tab=pd.DataFrame(rows).set_index('direction'); return tab.join(adjust_pvalues(tab.p_raw,correction)[['p_adjusted','reject']])


def cointegration_test(x,y, trend: str = 'c', maxlag: int | None = None,
                       autolag: str = 'aic') -> dict:
    """Optional Engle-Granger cointegration test of TWO I(1) level series.

    x,y : levels believed I(1), NOT returns or stationary features. trend :
    deterministic component (c/ct/ctt/n); maxlag, autolag : residual ADF settings.
    Returns statistic, MacKinnon p-value and critical values. H0: no cointegration.
    Verify integration order and structural stability FIRST. Test is asymmetric;
    specify dependent variable x ex ante. Do not select direction by minimum p.
    """
    d=pair_sample(x,y,min_n=60); st,p,crit=coint(d.X,d.Y,trend=trend,maxlag=maxlag,autolag=autolag)
    return dict(statistic=float(st),p_value=float(p),critical_1pct=crit[0],critical_5pct=crit[1],critical_10pct=crit[2],n=len(d))


def _garch_variance(e, omega, alpha, beta, h0):
    from scipy.signal import lfilter
    h=np.empty(len(e)); h[0]=h0
    if len(e)>1:
        h[1:]=lfilter([1.],[1.,-beta],omega+alpha*e[:-1]**2,zi=[beta*h0])[0]
    return np.maximum(h,1e-12)


def _fit_garch(e, maxiter):
    h0=max(float(np.mean(e**2)),1e-8)
    def loss(p):
        h=_garch_variance(e,*p,h0)
        return .5*np.mean(np.log(h)+e**2/h)
    cons={'type':'ineq','fun':lambda p:.999-p[1]-p[2]}
    candidates=[optimize.minimize(loss,[h0*(1-a-b),a,b],method='SLSQP',
                    bounds=[(1e-8,10*h0),(0.,.998),(0.,.998)],constraints=cons,
                    options={'maxiter':maxiter,'ftol':1e-10}) for a,b in [(0.05,.90),(.15,.65),(.02,.2)]]
    valid=[r for r in candidates if r.success and np.isfinite(r.fun) and r.x[1]+r.x[2]<=.999001]
    if not valid: raise RuntimeError('GARCH optimization failed; inspect data or simplify model.')
    return min(valid,key=lambda r:r.fun).x,h0


def _dcc_path(z, a, b, qbar):
    from scipy.signal import lfilter
    n=len(z); q=np.empty((n,2,2)); q[0]=qbar
    if n>1:
        shock=z[:-1,:,None]*z[:-1,None,:]
        drive=(1-a-b)*qbar+a*shock
        q[1:]=lfilter([1.],[1.,-b],drive,axis=0,zi=(b*qbar)[None,:,:])[0]
    return np.clip(q[:,0,1]/np.sqrt(q[:,0,0]*q[:,1,1]),-.999999,.999999)


def _corr_loss(z,r):
    det=1-r*r
    return .5*(np.log(det)+(z[:,0]**2-2*r*z[:,0]*z[:,1]+z[:,1]**2)/det)


def dcc_garch(x,y, train_end=None, maxiter: int = 300, diagnostic_lag: int = 10) -> dict:
    """Bivariate Gaussian DCC(1,1)-GARCH(1,1), two-step quasi-ML.

    x,y : aligned stationary shocks (e.g. changes of IV or returns). At least
        120 training observations; considerably more recommended.
    train_end : inclusive date/index label of calibration end. None calibrates
        the whole sample (DESCRIPTIVE, not out-of-sample). If provided, all
        scaling, means, GARCH coefficients, Qbar and DCC parameters use only
        dates <= train_end. Test states update recursively from past shocks.
    maxiter : optimizer iteration limit; diagnostic_lag : residual test lag.
    Returns dict:
        path : dated rho_t, CCC benchmark rho, conditional variances and
            covariance in input units, standardized shocks, joint Gaussian
            negative log-scores (lower better), sample label.
        garch_params : means, omega (original units), alpha, beta, persistence.
        dcc_params : a, b, persistence, training target correlation.
        diagnostics : Ljung-Box on z and z^2, ARCH-LM on z (training).
        score_summary : train/test mean joint log-score vs constant correlation.
        train_end, n_train, n_test, converged.
    Equations: h_t=omega+alpha*e_(t-1)^2+beta*h_(t-1);
    Q_t=(1-a-b)*Qbar+a*z_(t-1)z_(t-1)' + b*Q_(t-1), R_t=normalize(Q_t).
    rho_t/h_t use observations through t-1; in-sample parameters use the
    whole calibration window, so only TEST rows are genuine causal estimates.
    Stationarity constraints alpha+beta<1 and a+b<1 enforced. Gaussian QML
    is a useful benchmark, not a proof of Gaussian shocks. No parameter SEs
    (two-step inference requires extra care); compare out-of-sample scores.
    Initialization at sample variance and Qbar; check burn-in and sensitivity.
    """
    if maxiter<1 or diagnostic_lag<1: raise ValueError('Invalid optimization options')
    d=pair_sample(x,y,min_n=120); zraw=d.to_numpy(float)
    if train_end is None: nt=len(d)
    else:
        end=pd.Timestamp(train_end) if isinstance(d.index,pd.DatetimeIndex) else train_end
        nt=int((d.index<=end).sum())
    if nt<max(120,3*diagnostic_lag+3): raise ValueError('Insufficient GARCH calibration observations')
    mu=zraw[:nt].mean(axis=0); scale=zraw[:nt].std(axis=0)
    if np.any(scale<=0): raise ValueError('Constant training series')
    e=(zraw-mu)/scale; h=np.empty_like(e); pars=[]
    for i,name in enumerate(('X','Y')):
        p,h0=_fit_garch(e[:nt,i],maxiter); h[:,i]=_garch_variance(e[:,i],*p,h0)
        pars.append(dict(series=name,mean=mu[i],omega=p[0]*scale[i]**2,alpha=p[1],beta=p[2],persistence=p[1]+p[2]))
    z=e/np.sqrt(h); qbar=z[:nt].T@z[:nt]/nt
    if np.linalg.eigvalsh(qbar).min()<1e-8: raise ValueError('Nearly singular standardized shocks; DCC not identified')
    rho0=qbar[0,1]/np.sqrt(qbar[0,0]*qbar[1,1])
    def loss(p):return float(np.mean(_corr_loss(z[:nt],_dcc_path(z[:nt],*p,qbar))))
    cons={'type':'ineq','fun':lambda p:.999-p.sum()}
    fits=[optimize.minimize(loss,p,method='SLSQP',bounds=[(0.,.998),(0.,.998)],constraints=cons,
                 options={'maxiter':maxiter,'ftol':1e-10}) for p in ([.03,.94],[.1,.7],[.02,.1])]
    valid=[r for r in fits if r.success and np.isfinite(r.fun) and r.x.sum()<=.999001]
    if not valid: raise RuntimeError('DCC optimization failed; inspect residuals.')
    fit=min(valid,key=lambda r:r.fun); a,b=fit.x; rho=_dcc_path(z,a,b,qbar)
    var=h*scale**2
    base=np.log(2*np.pi)+.5*np.log(var).sum(axis=1)
    path=pd.DataFrame(dict(rho_dcc=rho,rho_ccc=rho0,variance_x=var[:,0],variance_y=var[:,1],
        covariance=rho*np.sqrt(var[:,0]*var[:,1]),z_x=z[:,0],z_y=z[:,1],
        nll_dcc=base+_corr_loss(z,rho),nll_ccc=base+_corr_loss(z,rho0),
        sample=np.where(np.arange(len(z))<nt,'train','test')),index=d.index)
    diag=[]
    for i,name in enumerate(('X','Y')):
        u=z[:nt,i]
        diag.append(dict(series=name,lb_z_p=acorr_ljungbox(u,lags=[diagnostic_lag],return_df=True).iloc[-1,1],
             lb_z2_p=acorr_ljungbox(u**2,lags=[diagnostic_lag],return_df=True).iloc[-1,1],
             arch_lm_p=het_arch(u,nlags=diagnostic_lag)[1]))
    summary=path.groupby('sample')[['nll_dcc','nll_ccc']].agg(['mean','count'])
    return dict(path=path,garch_params=pd.DataFrame(pars).set_index('series'),
                dcc_params=pd.Series(dict(a=a,b=b,persistence=a+b,target_rho=rho0)),
                diagnostics=pd.DataFrame(diag).set_index('series'),score_summary=summary,
                train_end=d.index[nt-1],n_train=nt,n_test=len(d)-nt,converged=True)


def plot_dependence_matrix(matrix: pd.DataFrame, title: str = 'Cross-asset dependence',
                           signed: bool = True, annotate: bool = False, ax=None):
    """Heatmap of a cross_asset_matrix()['estimate']; returns matplotlib Axes.

    signed=True uses [-1,1] diverging color scale for signed correlations.
    signed=False uses a nonnegative data-driven scale for MI/distance corr.
    annotate=True prints cell values; ax allows reuse in a larger figure.
    """
    import matplotlib.pyplot as plt
    if ax is None: _,ax=plt.subplots(figsize=(11,9))
    values=matrix.to_numpy(float)
    im=ax.imshow(values,cmap='RdBu_r' if signed else 'viridis',vmin=-1 if signed else 0,vmax=1 if signed else None,aspect='auto')
    ax.set_xticks(np.arange(len(matrix.columns)),labels=matrix.columns,rotation=70,ha='right')
    ax.set_yticks(np.arange(len(matrix.index)),labels=matrix.index)
    ax.set(xlabel='Asset B',ylabel='Asset A',title=title); ax.figure.colorbar(im,ax=ax,shrink=.8)
    if annotate:
        for i,j in np.ndindex(values.shape):
            if np.isfinite(values[i,j]): ax.text(j,i,f'{values[i,j]:.2f}',ha='center',va='center',fontsize=7)
    ax.figure.tight_layout(); return ax


def plot_dynamic_dependence(rolling: pd.DataFrame, ewma: pd.DataFrame | None = None,
                            dcc: dict | None = None, title: str = 'Dynamic dependence', ax=None):
    """Plot trailing rolling correlations, optional EWMA and DCC estimates.

    rolling : rolling_dependence output; ewma : ewma_dependence output;
    dcc : dcc_garch output. Returns Axes; marks calibration end when test exists.
    EWMA/DCC are pre-observation estimates; rolling includes current observation.
    """
    import matplotlib.pyplot as plt
    if ax is None: _,ax=plt.subplots(figsize=(12,4))
    rolling.plot(ax=ax,alpha=.75)
    if ewma is not None: ewma.correlation.rename('EWMA (t-1)').plot(ax=ax,linewidth=1.5)
    if dcc is not None:
        dcc['path'].rho_dcc.rename('DCC (t-1)').plot(ax=ax,linewidth=1.8)
        if dcc['n_test']: ax.axvline(dcc['train_end'],color='gray',linestyle='--',label='Calibration end')
    ax.axhline(0,color='gray',linewidth=.8); ax.set_ylim(-1.05,1.05); ax.set_title(title); ax.set_ylabel('Correlation'); ax.legend(); ax.figure.tight_layout(); return ax


def plot_lead_lag(table: pd.DataFrame, ax=None):
    """Plot lead_lag_dependence result; positive lag means X leads Y.

    Marks lags rejected after correction if available. Returns Axes.
    """
    import matplotlib.pyplot as plt
    if ax is None: _,ax=plt.subplots(figsize=(9,4))
    ax.bar(table.index,table.estimate,alpha=.7)
    if 'reject' in table:
        sig=table.reject.fillna(False).astype(bool)
        ax.scatter(table.index[sig],table.loc[sig,'estimate'],marker='*',s=90,label='Adjusted rejection')
        if sig.any(): ax.legend()
    ax.axhline(0,color='gray',linewidth=.8); ax.set(xlabel='Lag (+k: X leads Y)',ylabel='Dependence estimate',title='Cross-correlation'); ax.figure.tight_layout(); return ax


def synthetic_asset_pair(n: int = 1000, seed: int = 42) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Generate fictitious correlated spot/surface observations for smoke tests.

    n : business-day count; seed : reproducibility. Returns two canonical
    DataFrames. Includes common shocks, idiosyncratic noise, serial dynamics
    and positive IV. NOT a financial simulator or empirical market evidence.
    """
    if n<120: raise ValueError('n must be >=120')
    rng=np.random.default_rng(seed); dates=pd.bdate_range('2010-01-04',periods=n,name='Date')
    f=rng.standard_t(7,n); g=rng.standard_normal(n); scale=1+.8*(np.sin(np.arange(n)/55)>0)
    def asset():
        r=.007*scale*(.65*f+.75*rng.standard_normal(n))
        spot=100*np.exp(np.cumsum(r)); latent=np.zeros(n); asym=np.zeros(n)
        for t in range(1,n):
            latent[t]=.94*latent[t-1]+.025*(-.7*f[t]+.6*rng.normal())
            asym[t]=.90*asym[t-1]+.025*(.4*g[t]-.4*f[t]+rng.normal())
        out={'SPOT':spot}
        for j,m in enumerate(MATURITIES):
            out[f'IV_{m}']=.2*np.exp(latent*(1-.09*j)+.025*rng.normal(size=n)+.025*j)
            out[f'SMILE_{m}']=-.12+asym*(1-.1*j)+.015*rng.normal(size=n)
            out[f'CURVE_{m}']=.1+.35*latent+.018*rng.normal(size=n)+.003*j
        return pd.DataFrame(out,index=dates).loc[:,list(DEFAULT_COLUMNS)]
    return asset(),asset()


def pearson_hac_test(x,y,hac_lags: int = 20,confidence: float = .95) -> dict:
    """Asymptotic HAC inference for Pearson correlation under weak dependence.

    x,y : stationary paired series with finite fourth moments; hac_lags :
        Newey-West/Bartlett bandwidth in common sessions; confidence : CI level.
    Returns estimate, HAC standard error, Fisher-transformed approximate CI,
        two-sided normal Wald p-value for zero correlation, n. The HAC variance
        uses the delta-method influence series z_x*z_y - rho*(z_x^2+z_y^2)/2,
        where each z is sample standardized. Not an independence test (zero
        correlation permits nonlinear dependence). Degenerate perfect correlation
        has no regular Wald inference. Check bandwidth sensitivity, breaks, tails.
    Useful when finite circular-shift p-value resolution is too coarse after
    multiplicity correction. This is asymptotic, not a finite-sample exact test.
    """
    if hac_lags<0 or not 0<confidence<1: raise ValueError('Invalid HAC options')
    d=pair_sample(x,y,min_n=30); z=(d.to_numpy()-d.to_numpy().mean(axis=0))/d.to_numpy().std(axis=0); u,v=z.T
    r=float(np.clip(np.mean(u*v),-1,1)); n=len(z)
    influence=u*v-.5*r*(u*u+v*v)
    fit=sm.OLS(influence,np.ones((n,1))).fit(cov_type='HAC',cov_kwds={'maxlags':min(hac_lags,n-1),'use_correction':True})
    se=float(fit.bse[0]); lo=hi=p=np.nan
    if se>0 and abs(r)<1-1e-12:
        q=stats.norm.ppf((1+confidence)/2); center=np.arctanh(r); width=q*se/(1-r*r)
        lo,hi=np.tanh([center-width,center+width]); p=2*stats.norm.sf(abs(r/se))
    return dict(estimate=r,hac_se=se,ci_low=float(lo),ci_high=float(hi),p_hac=float(p),n=n,hac_lags=hac_lags)


def surface_dependence(a: pd.DataFrame,b: pd.DataFrame,columns_a: Sequence[str] = SURFACE_COLUMNS,
                       columns_b: Sequence[str] = SURFACE_COLUMNS,train_end=None,
                       ridge: float = .10,n_components: int = 3) -> dict:
    """Whole-surface association via RV coefficient and regularized CCA.

    a,b : prepared tables, one per asset; columns_a/b : surface feature lists.
    train_end : inclusive calibration-end date/index; None = descriptive fit on
        all observations. ridge : positive covariance regularization, in units
        of standardized training feature variance; n_components : number of
        canonical pairs. Fit standardization, weights and regularization on
        training dates only. Choose ridge/components using training validation
        if tuning; never use test correlations to select them.
    Returns canonical_corr (train/test Pearson correlations of paired canonical
        scores, regularized singular value), weights_a/b (on standardized
        inputs), scores_a/b (dated), rv (train/test RV coefficient), and training
        means/scales, sample sizes. RV = ||Sxy||_F^2 / (||Sxx||_F ||Syy||_F),
        bounded [0,1] and unsigned. Covariances for RV use training-standardized
        data and are centered within the evaluated subset. RV is a descriptive
        multivariate linear-association measure; no iid significance attached.
    CCA finds linear combinations of both surfaces that co-move. High in-sample
        correlation can arise from overfitting (15 vs 15 dimensions); inspect
        held-out correlation. Axes/signs are not unique when roots are repeated.
    """
    ca,cb=list(columns_a),list(columns_b)
    if ridge<=0 or not 1<=n_components<=min(len(ca),len(cb)):
        raise ValueError('Require positive ridge and valid component count')
    if len(set(ca))!=len(ca) or len(set(cb))!=len(cb): raise ValueError('Duplicate feature names')
    aa,bb=a.loc[:,ca].align(b.loc[:,cb],join='inner',axis=0)
    good=aa.replace([np.inf,-np.inf],np.nan).notna().all(axis=1)&bb.replace([np.inf,-np.inf],np.nan).notna().all(axis=1)
    aa,bb=aa.loc[good].sort_index(),bb.loc[good].sort_index()
    if aa.index.has_duplicates or bb.index.has_duplicates: raise ValueError('Duplicate dates')
    if train_end is None: nt=len(aa)
    else:
        end=pd.Timestamp(train_end) if isinstance(aa.index,pd.DatetimeIndex) else train_end
        nt=int((aa.index<=end).sum())
    if nt<max(60,3*(len(ca)+len(cb))): raise ValueError('Insufficient complete training rows for multivariate analysis')
    x,y=aa.to_numpy(float),bb.to_numpy(float)
    mx,my=x[:nt].mean(axis=0),y[:nt].mean(axis=0); sx,sy=x[:nt].std(axis=0,ddof=1),y[:nt].std(axis=0,ddof=1)
    if np.any(sx<=0) or np.any(sy<=0): raise ValueError('Constant training features: remove explicitly')
    x,y=(x-mx)/sx,(y-my)/sy
    xx=x[:nt].T@x[:nt]/(nt-1); yy=y[:nt].T@y[:nt]/(nt-1); xy=x[:nt].T@y[:nt]/(nt-1)
    def invsqrt(s):
        eig,vec=np.linalg.eigh(s+ridge*np.eye(len(s)))
        return (vec*(1/np.sqrt(eig)))@vec.T
    ix,iy=invsqrt(xx),invsqrt(yy); u,s,vt=np.linalg.svd(ix@xy@iy,full_matrices=False)
    wx,wy=ix@u[:,:n_components],iy@vt.T[:,:n_components]
    xs,ys=x@wx,y@wy
    labels=[f'CC{i+1}' for i in range(n_components)]
    def corr_set(u,v):
        return [_measure(u[:,i],v[:,i],'pearson') for i in range(n_components)] if len(u)>=3 else [np.nan]*n_components
    def rv(u,v):
        if len(u)<3:return np.nan
        u=u-u.mean(axis=0);v=v-v.mean(axis=0)
        den=np.linalg.norm(u.T@u,'fro')*np.linalg.norm(v.T@v,'fro')
        return float(np.clip(np.linalg.norm(u.T@v,'fro')**2/den,0,1)) if den>0 else np.nan
    return dict(canonical_corr=pd.DataFrame({'regularized_root':s[:n_components],
            'train_corr':corr_set(xs[:nt],ys[:nt]),'test_corr':corr_set(xs[nt:],ys[nt:])},index=labels),
        rv=pd.Series({'train':rv(x[:nt],y[:nt]),'test':rv(x[nt:],y[nt:])},name='RV_coefficient'),
        weights_a=pd.DataFrame(wx,index=ca,columns=labels),weights_b=pd.DataFrame(wy,index=cb,columns=labels),
        scores_a=pd.DataFrame(xs,index=aa.index,columns=labels),scores_b=pd.DataFrame(ys,index=bb.index,columns=labels),
        mean_a=pd.Series(mx,index=ca),mean_b=pd.Series(my,index=cb),scale_a=pd.Series(sx,index=ca),scale_b=pd.Series(sy,index=cb),
        train_end=aa.index[nt-1],n_train=nt,n_test=len(aa)-nt,ridge=ridge)
