import numpy as np

def synth_1d(n=2**15, L=10.0, seed=1):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, L, n, endpoint=False)
    k = np.fft.rfftfreq(n, d=L/n)*2*np.pi
    amp = np.where(k==0, 0.0, k**(-5/6))  # amplitude ~ k^{-5/6} -> E ~ k^{-5/3}
    phase = np.exp(1j*rng.uniform(0,2*np.pi,len(amp)))
    Uhat = amp*phase
    u = np.fft.irfft(Uhat, n=n)
    u = u - np.mean(u)
    std = np.std(u)
    if std > 0: u = u/std
    return x, u

def taylor_from_gradients(x, u):
    dx = x[1]-x[0]
    du = np.gradient(u, dx)
    up2 = np.mean((u - np.mean(u))**2)
    dudx2 = np.mean(du*du)
    lam = np.sqrt(up2/np.maximum(dudx2, 1e-30))
    return lam

def taylor_from_curvature(r, R):
    m = min(12, len(r))
    rr = r[:m]; RR = R[:m]
    A = np.vstack([np.ones_like(rr), rr**2]).T
    a0, a2 = np.linalg.lstsq(A, RR, rcond=None)[0]
    if a2 >= 0: return np.inf
    lam = np.sqrt(-0.5/a2)
    return lam

def autocorr(u, maxlag=None):
    u = u - np.mean(u)
    n = len(u)
    if maxlag is None: maxlag = n//2
    R = np.correlate(u, u, mode='full')[n-1:n+maxlag]
    lags = np.arange(0, maxlag+1)
    R = R/(n - lags)
    R0 = R[0] if R[0]!=0 else 1.0
    return lags, R/R0
