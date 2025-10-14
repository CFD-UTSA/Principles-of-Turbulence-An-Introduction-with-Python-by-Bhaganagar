import numpy as np
import pandas as pd
from math import erf, sqrt, pi

def _Phi(x):
    # Standard normal CDF using error function (vectorized)
    v_erf = np.vectorize(erf)
    return 0.5*(1.0 + v_erf(x/np.sqrt(2.0)))

def skew_normal_pdf(x, mu=0.0, sigma=1.0, lam=0.0):
    """
    Azzalini skew-normal PDF:
      f(x) = 2 * phi(z) * Phi(lambda * z) / sigma,  z=(x-mu)/sigma
    where phi is N(0,1) PDF and Phi is N(0,1) CDF.
    """
    x = np.asarray(x, dtype=float)
    z = (x - mu)/np.maximum(sigma, 1e-12)
    phi = (1.0/np.sqrt(2.0*np.pi))*np.exp(-0.5*z*z)
    Phi = _Phi(lam * z)
    return 2.0*phi*Phi/np.maximum(sigma, 1e-12)

def moments_from_lambda(lam, sigma=1.0):
    """
    Analytic moments of the skew-normal distribution (location=0, scale=sigma, shape=lambda).
    Returns (mean, variance, skewness, excess_kurtosis).
    """
    d = lam/np.sqrt(1.0 + lam*lam)
    mean = sigma * d * np.sqrt(2.0/np.pi)
    var = sigma**2 * (1.0 - (2.0*d*d)/np.pi)
    # Skewness and excess kurtosis (Azzalini formulas)
    gamma1 = ((4.0 - np.pi)/2.0) * ((d*np.sqrt(2.0/np.pi))**3) / ((1.0 - 2.0*d*d/np.pi)**1.5)
    gamma2 = 2.0*(np.pi - 3.0) * ((d*np.sqrt(2.0/np.pi))**4) / ((1.0 - 2.0*d*d/np.pi)**2)
    return float(mean), float(var), float(gamma1), float(gamma2)

def sweep_lambdas(lams, sigma=1.0):
    rows = []
    for lam in lams:
        m, v, s, k = moments_from_lambda(lam, sigma=sigma)
        rows.append(dict(lambda_shape=float(lam), mean=m, variance=v, skewness=s, excess_kurtosis=k))
    return pd.DataFrame(rows)

def latex_table(df, cols=("lambda_shape","mean","variance","skewness","excess_kurtosis"),
                caption="Skew-normal moments vs shape", label="tab:skewmom"):
    sub = df.loc[:, cols]
    sub_fmt = sub.copy()
    for c in sub.columns:
        if c != "lambda_shape":
            sub_fmt[c] = sub[c].map(lambda x: f"{x:.4g}")
    header = " & ".join(sub_fmt.columns) + r" \\"
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\begin{tabular}{%s}" % ("l" + "r"*(len(sub_fmt.columns)-1)),
        r"\hline",
        header,
        r"\hline",
    ]
    for _, row in sub_fmt.iterrows():
        lines.append(" & ".join(str(v) for v in row.values) + r" \\")
    lines.extend([
        r"\hline",
        r"\end{tabular}",
        f"\caption{{{caption}}}",
        f"\label{{{label}}}",
        r"\end{table}",
    ])
    return "\n".join(lines)
