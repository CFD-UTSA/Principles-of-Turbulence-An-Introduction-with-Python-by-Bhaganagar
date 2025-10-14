import numpy as np

def gen_2d_homogeneous(n=256, L=2*np.pi, slope=-5/3, kmin=2, kmax=64, seed=1):
    """
    Generate a 2D homogeneous Gaussian random field with target shell spectrum ~ k^{slope}
    between kmin and kmax.
    """
    rng = np.random.default_rng(seed)
    kx = np.fft.fftfreq(n, d=L/n)*2*np.pi
    ky = np.fft.fftfreq(n, d=L/n)*2*np.pi
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K = np.sqrt(KX**2 + KY**2)

    amp = np.zeros_like(K)
    band = (K>= (kmin*2*np.pi/L)) & (K<= (kmax*2*np.pi/L))
    Ksafe = np.where(K==0, 1e-12, K)
    amp[band] = (Ksafe[band]**(slope/2))  # amplitude^2 ~ E(k)

    phase = np.exp(1j*rng.uniform(0,2*np.pi, size=K.shape))
    Uhat = amp * phase
    # Hermitian symmetry for real field
    Uhat = (Uhat + np.conj(np.flip(np.flip(Uhat,0),1)))/2
    u = np.fft.ifft2(Uhat).real
    u = u - np.mean(u)
    std = np.std(u)
    if std > 0: u = u/std
    return u

def radial_autocorr(u):
    """
    Radially averaged autocorrelation of 2D field via FFT.
    """
    U = np.fft.fft2(u)
    S = np.abs(U)**2
    R = np.fft.ifft2(S).real
    R = np.fft.fftshift(R)
    R /= np.max(R)
    n = u.shape[0]
    y,x = np.indices((n,n))
    cx = cy = (n-1)/2
    r = np.sqrt((x-cx)**2 + (y-cy)**2)
    r_int = r.astype(int)
    num = np.bincount(r_int.ravel(), R.ravel())
    den = np.bincount(r_int.ravel())
    with np.errstate(invalid='ignore'):
        Rad = np.where(den>0, num/den, 0)
    return np.arange(len(Rad)), Rad
