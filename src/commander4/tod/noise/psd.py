"""Noise PSD models and the sampling of their parameters.

`NoisePSD` is the interface every model implements; `NoisePSDOof` is the 1/f model used in practice,
P(f) = sigma0^2 (1 + (f/fknee)^alpha). A model owns the PSD evaluation, the application of N^-1 to
a TOD, and the priors and grid sampling that draw its own parameters.
"""
import logging
import numpy as np
from pixell import utils
from pixell.bunch import Bunch
from scipy.fft import rfftfreq
from scipy.integrate import cumulative_trapezoid
from numpy.typing import ArrayLike, NDArray
from commander4.math_utils.fft import forward_rfft, forward_rfft_mirrored, backward_rfft_mirrored
from commander4.parameters.schema import resolve_param

logger = logging.getLogger(__name__)


def _oof_loglike_grid(frequency_factor: NDArray, grid_factor: NDArray,
                      power_scaled: NDArray, weight: NDArray,
                      *, exponentiate: bool = False, offset: NDArray | float = 1.0) -> NDArray:
    """Evaluate a 1/f likelihood grid in small NumPy batches.

    The correlated/white power ratio is the product of the input factors, or its exponential
    for the slope grid. Power is divided by sigma0**2. Parameter-independent terms are omitted.
    Batching retains NumPy's vectorized maths with about 1 MiB for the two temporary arrays
    (or one candidate at a time when its frequency vector alone exceeds that budget).

    Args:
        frequency_factor (np.ndarray): Per-frequency factor multiplied by each grid candidate
            (e.g. f**alpha for an fknee grid, or log(f/fknee) for an exponentiated alpha grid).
        grid_factor (np.ndarray): Per-candidate factor evaluated at each frequency (e.g.
            fknee**-alpha, or the alpha values themselves when exponentiate=True).
        power_scaled (np.ndarray): Periodogram power divided by sigma0**2.
        weight (np.ndarray): Per-frequency weight (mode count per bin, or all ones when unbinned).
        exponentiate (bool): If True, exponentiate the grid_factor * frequency_factor product
            before adding offset (the slope grids); if False, use the product directly (the
            fknee grids).
        offset (np.ndarray | float): Part of noise model held fixed during sampling.
            For oof offset=1 (default).
            For 2oof offset=1+(f/f_knee_i)**alpha_i where i is the component not being sampled.
    Returns:
        result (np.ndarray): Log-likelihood (up to an additive, parameter-independent constant)
            at each grid point.
    """
    result = np.empty(grid_factor.size, dtype=np.float64)
    batch_size = max(1, 65536 // max(frequency_factor.size, 1))
    for start in range(0, grid_factor.size, batch_size):
        stop = start + batch_size
        full_power = grid_factor[start:stop, None] * frequency_factor[None, :]
        if exponentiate:
            np.exp(full_power, out=full_power)
        full_power += offset
        quadratic = power_scaled / full_power
        np.log(full_power, out=full_power)
        full_power += quadratic
        full_power *= weight
        result[start:stop] = -np.sum(full_power, axis=1)
    return result


def _inversion_sampler_1d(lnL: NDArray, grid_points: NDArray, rng: np.random.Generator) -> float:
    """ Performs 1D inversion sampling on a grid. This involves calculating the cumulative
        distribution, normalizing this to be contained in [0,1], drawing a random number in [0,1],
        and matching that to a (interpolated) grid point.
    Args:
        lnL (np.ndarray): Log of the probability density in x at each grid point (unnormalized).
        grid_points (np.ndarray): The corresponding parameter values x, increasing, with any
            spacing.
        rng: Random generator for the uniform draw.
    Returns:
        sample (float): A single random sample drawn from the provided distribution.
    """
    lnL -= np.max(lnL)
    L = np.exp(lnL)  # Calculate the linear density.
    # Integrate the density over x, so that a point of a logarithmic grid, which stands for a
    # width proportional to x, gets its share. On an even grid this is the same as summing L to
    # the cell centres.
    cdf = cumulative_trapezoid(L, grid_points, initial=0.0)
    cdf /= cdf[-1]  # Constrain it to [0,1].
    u = rng.uniform(0, 1)
    sample = np.interp(u, cdf, grid_points)  # Find the x-value that matches the y-value we drew.
    return sample

class NoisePSD:
    """Base class for noise PSD models.

    Each subclass declares a ``param_names`` tuple listing parameter names in order (e.g.
    ``('sigma0', 'fknee', 'alpha')``). Values are stored in a ``params`` float64 array, accessed by
    index (e.g. ``params[0]`` for sigma0).

    Attributes:
        param_names: Ordered tuple of parameter names (for repr / config parsing).
        P_uni: Uniform (hard) prior bounds ``[lo, hi]`` per parameter, shape (npar, 2).
        P_active: Informative prior ``[mean, rms]`` per parameter, shape (npar, 2).
        P_lognorm: If True the informative prior is log-normal, else Gaussian, shape (npar,).
        nu_fit: Frequency range ``[f_min, f_max]`` (Hz) for fitting, shape (npar, 2).
        is_white: True for purely white models (enables an FFT-free fast path in ``apply_N_inv``).
    """

    param_names: tuple[str, ...] = ()
    is_white: bool = False  # Override to True in purely white-noise subclasses.

    def __init__(self,
                 P_active_mean: NDArray,
                 P_active_rms: NDArray,
                 P_uni: NDArray,
                 nu_fit: NDArray,
                 P_lognorm: NDArray[np.bool_]):
        n = len(P_active_mean)

        # Parameter values as a contiguous array
        self.params = np.array(P_active_mean[:n], dtype=np.float64)

        # Prior arrays (indexed in the same order as param_names / params)
        self.P_uni = np.array(P_uni, dtype=np.float32).reshape(n, 2).copy()
        self.P_active = np.empty((n, 2), dtype=np.float32)
        self.P_active[:, 0] = P_active_mean[:n]
        self.P_active[:, 1] = P_active_rms[:n]
        self.P_lognorm = np.array(P_lognorm, dtype=bool).copy()
        self.nu_fit = np.array(nu_fit, dtype=np.float64).reshape(n, 2).copy()

    @property
    def npar(self) -> int:
        """Number of free parameters."""
        return len(self.params)

    def apply_param_file(self, params: Bunch, expname: str, bandname: str) -> None:
        """Override the instrument defaults this model was built with by the parameter file.

        Two optional blocks of the band, each a mapping from noise-parameter name to its setting.
        Only the named parameters are changed::

            noise_prior_bounds:          # hard [lo, hi] limits (C3's p_uni)
              fknee: [0.01, 100.0]
              alpha: [-4.5, -0.5]
            noise_prior:                 # informative [mean, rms] (C3's p_active); optional
              fknee: [10.0, 0.5]         # rms in *decades* for log-normal parameters such as fknee
              alpha: [-2.7, 0.3]

        The bounds are the endpoints of the grid the PSD sampler draws on, so a true value outside
        them cannot be recovered: the sample pins against the nearest edge instead. The informative
        prior multiplies the likelihood along that grid (see `log_prior`); an rms of ``.inf`` leaves
        it uninformative, and an rms ``<= 0`` holds the parameter fixed at its current value.

        The band's ``tod_processing.corr_noise.psd_fit_nu_min`` and ``psd_fit_nu_max`` set the
        frequency range [Hz] every parameter except sigma0 is fitted over; an unset endpoint keeps
        its default.

        Args:
            params: The full parameter file.
            expname, bandname: Keys of this band's experiment and band blocks in `params`.
        """
        band_scope = f"experiments.{expname}.bands.{bandname}"
        # A parameter whose bounds or prior are not set (None) keeps the value of the reader.
        bounds = {name: value for name, value in resolve_param(
            params, "noise_prior_bounds", (band_scope,), default={}).items() if value is not None}
        prior = {name: value for name, value in resolve_param(
            params, "noise_prior", (band_scope,), default={}).items() if value is not None}
        # A misspelled name would otherwise leave its default silently in force, and a parameter
        # stuck at a wrong default looks exactly like a converged one in the chain.
        for name in [*bounds, *prior]:
            if name not in self.param_names:
                raise ValueError(f"Band {bandname}: the noise prior names {name!r}, which is not a "
                                 f"parameter of {type(self).__name__}: {list(self.param_names)}.")
        for name, limits in bounds.items():
            self.P_uni[self.param_names.index(name)] = limits
        for name, (mean, rms) in prior.items():
            self.P_active[self.param_names.index(name)] = (mean, rms)
        for column, key in enumerate(("psd_fit_nu_min", "psd_fit_nu_max")):
            value = resolve_param(params, key, (f"{band_scope}.tod_processing.corr_noise",),
                                  default=None, raise_on_missing_scope=False)
            if value is not None:
                self.nu_fit[1:, column] = value
        if len(bounds) > 0 or len(prior) > 0:
            # `sampled` is spelled out because an rms <= 0 switching a parameter off is easy to
            # miss in the [mean, rms] pairs, and an unsampled parameter looks like a converged one.
            sampled = [name for i, name in enumerate(self.param_names) if self.is_sampled(i)]
            logger.info(f"Band {bandname}: noise priors overridden from the parameter file. "
                        f"bounds={dict(zip(self.param_names, self.P_uni.tolist()))}, "
                        f"[mean, rms]={dict(zip(self.param_names, self.P_active.tolist()))}, "
                        f"sampled={sampled}.")

    # All models receive the noise parameters explicitly (rather than reading ``self.params``)
    # because the live per-scan/per-detector values are stored in ``Noise.noise_params``,
    # while a single shared model instance is attached to each ``DetectorGroupTOD``.
    def eval_full(self, freqs: NDArray, noise_params: NDArray) -> NDArray:
        """Evaluate the *full* PSD (white + correlated) at each frequency in *freqs* (Hz)."""
        raise NotImplementedError

    def eval_corr(self, freqs: NDArray, noise_params: NDArray) -> NDArray:
        """Evaluate the *correlated-only* PSD at each frequency in *freqs* (Hz)."""
        raise NotImplementedError

    def compute_inv_corr_spectrum(self, freqs: NDArray, noise_params: NDArray) -> NDArray:
        """Return the inverse correlated-noise power spectrum 1 / P_corr(f) for each frequency.

        This is the quantity added to the inverse white-noise level in the correlated-noise CG
        (see ``corr_noise_realization_with_gaps``), so it carries units of inverse variance.
        Frequencies where ``P_corr <= 0`` (e.g. the zero-frequency mode) get ``inv = 0``.
        """
        P_corr = self.eval_corr(freqs, noise_params)
        out = np.zeros_like(P_corr)
        good = P_corr > 0
        out[good] = 1.0 / P_corr[good]
        return out

    def apply_N_inv(self, tod: NDArray, noise_params: NDArray, fsamp: float,
                    downsample_factor: int = 1, power: float = 1.0,
                    white_only: bool = False) -> NDArray:
        """Return N^-power applied to one detector-scan's TOD, with the mean projected out.

        Args:
            tod: The TOD. With `downsample_factor` k, each sample is the average of k raw samples.
            noise_params: The detector-scan's noise parameters.
            fsamp: The raw sample rate in Hz, at which the noise parameters are defined.
            downsample_factor: The number of raw samples averaged into each sample of `tod`.
            power: 1 gives N^-1; 0.5 gives the whitening filter N^-1/2.
            white_only: Use the white-noise level sigma0 alone, ignoring the correlated noise.
        """
        # Averaging k raw samples divides the noise power at every frequency by k.
        # [C3: comm_tod_noise_mod.f90::multiply_inv_N]
        if self.is_white or white_only:
            # P(f) = sigma0^2 is flat, so N^-power is one number and no FFT is needed.
            tod_out = tod / (float(noise_params[0])**2/downsample_factor)**power
            return tod_out - np.mean(tod_out)
        # A mirrored FFT (length 2*ntod), so the filter does not wrap the scan's end onto its start.
        ntod = tod.shape[0]
        freqs = rfftfreq(2*ntod, d=downsample_factor/fsamp)
        tod_f = forward_rfft_mirrored(tod)
        tod_f /= (self.eval_full(freqs, noise_params)/downsample_factor)**power
        tod_f[0] = 0.0  # Projects out the mean.
        return backward_rfft_mirrored(tod_f, ntod)

    def sample_params(self, residual: NDArray, noise_params: NDArray, fsamp: float,
                      rng: np.random.Generator, *, bin_psd: bool = False) -> NDArray:
        """Draw a new sample of the model parameters (except ``sigma0`` at index 0).

        The fit is performed against the periodogram of the sky-subtracted *residual* TOD (with
        masked gaps inpainted by the caller using the correlated-noise realization plus white
        noise), fitting the *full* PSD model. This mirrors the Commander3 ``sample_noise_psd``
        routine and keeps the Markov-chain correlation length short relative to fitting the
        drawn ``n_corr`` realization directly. Each parameter uses its model-owned ``nu_fit``
        range in Hz, including both endpoints and excluding DC. The sigma0 range is unused.

        Args:
            residual: Sky-subtracted residual TOD (white + correlated noise), gaps inpainted.
            noise_params: Current parameter values; ``noise_params[0]`` (sigma0) is held fixed.
            fsamp: Sampling rate of *residual* (Hz).
            rng: Random generator for the parameter draws.
            bin_psd: If True, fit a log-binned periodogram (each bin Whittle-weighted by its mode
                count); if False, fit every Fourier mode in range (default).
        Returns:
            A new ``noise_params`` array with the updated parameter values.
        """
        raise NotImplementedError

    def is_sampled(self, param_idx: int) -> bool:
        """Whether parameter *param_idx* should be sampled at all.

        Mirrors C3's skip test (comm_tod_noise_mod.f90:771): a non-positive prior rms, or hard
        bounds with no room between them, means "hold this parameter fixed". An rms of ``inf`` is
        the flat-prior case and *is* sampled; only ``<= 0`` (or NaN, as sigma0 carries) switches
        sampling off.
        """
        lo, hi = float(self.P_uni[param_idx, 0]), float(self.P_uni[param_idx, 1])
        rms = float(self.P_active[param_idx, 1])
        return bool(rms > 0.0) and hi > lo

    def log_prior(self, param_idx: int, x: NDArray | float) -> NDArray | float:
        """Log-prior for parameter *param_idx*, evaluated elementwise over *x*.

        Ports C3's ``lnL_xi_n`` prior term (comm_tod_noise_mod.f90; active on ``master``, commented
        out on ``hfi``): a Gaussian in the parameter, or a log-normal when ``P_lognorm`` is set,
        whose rms is quoted in *decades* (hence the ``log(10)``), with the ``-log(x)`` Jacobian that makes it a
        density in x rather than in log(x). Values outside the hard bounds ``P_uni`` get ``-1e30``,
        so an inversion sampler drawing on a grid never lands there.

        An rms of ``inf`` leaves the Gaussian flat, but leaves the log-normal at ``-log(x)``: the
        scale-invariant Jeffreys prior, which is the right non-informative choice for a positive
        scale parameter such as fknee and is what C3's formula degenerates to.
        """
        lo, hi = self.P_uni[param_idx]
        mu = float(self.P_active[param_idx, 0])
        sigma = float(self.P_active[param_idx, 1])
        x = np.asarray(x, dtype=np.float64)
        if sigma <= 0 or not np.isfinite(mu):
            log_p = np.zeros_like(x)  # flat / non-informative
        elif self.P_lognorm[param_idx]:
            log_p = -0.5*(np.log(x) - np.log(mu))**2 / (sigma*np.log(10))**2 - np.log(x)
        else:
            log_p = -0.5*(x - mu)**2 / sigma**2
        log_p = np.where((x < lo) | (x > hi), -1e30, log_p)
        return log_p if log_p.ndim else float(log_p)

    def __repr__(self) -> str:
        cls = type(self).__name__
        pnames = type(self).param_names
        parts = []
        for j, val in enumerate(self.params):
            name = pnames[j] if j < len(pnames) else f"p{j}"
            parts.append(f"{name}={val:.4g}")
        return f"{cls}({', '.join(parts)})"


class NoisePSDOof(NoisePSD):
    """P(f) = sigma0^2 (1 + (f / f_knee)^alpha)."""

    param_names = ('sigma0', 'fknee', 'alpha')

    def __init__(self,
                 P_active_mean: ArrayLike = (np.nan, 10.0, -2.7),
                 P_active_rms: ArrayLike = (np.nan, np.inf, np.inf),
                 P_uni: ArrayLike = ((np.nan, np.nan), (0.01, 100.0), (-4.5, -0.5)),
                 nu_fit: ArrayLike = ((np.nan, np.nan), (0, 10.0), (0, 10.0)),
                 **kw):
        P_lognorm = np.array([False, True, False])  # sigma0, fknee, alpha
        super().__init__(P_active_mean=P_active_mean[:3], P_active_rms=P_active_rms[:3],
                         P_uni=P_uni[:3], nu_fit=nu_fit[:3], P_lognorm=P_lognorm, **kw)

    def eval_full(self, freqs: NDArray, noise_params: NDArray) -> NDArray:
        s0, fk, a = noise_params
        vals = np.full(len(freqs), s0 ** 2, dtype=np.float64)
        pos = freqs > 0
        vals[pos] = s0 ** 2 * (1.0 + (freqs[pos] / fk) ** a)
        return vals

    def eval_corr(self, freqs: NDArray, noise_params: NDArray) -> NDArray:
        s0, fk, a = noise_params
        vals = np.zeros(len(freqs), dtype=np.float64)
        pos = freqs > 0
        vals[pos] = s0 ** 2 * (freqs[pos] / fk) ** a
        return vals

    def sample_params(self, residual: NDArray, noise_params: NDArray, fsamp: float,
                      rng: np.random.Generator, *, bin_psd: bool = False,
                      n_grid: int = 150, n_burnin: int = 4) -> NDArray:
        """ Draw a sample of (fknee, alpha) for the 1/f model by fitting the *full* PSD
            P(f) = sigma0^2 (1 + (f/fknee)^alpha) to the periodogram of the sky-subtracted
            *residual* TOD, with sigma0 (= noise_params[0]) held fixed. Uses a short Gibbs loop
            that alternately inversion-samples fknee and alpha on grids spanning the model's hard
            bounds (``P_uni``), with each grid weighted by that parameter's ``log_prior`` (the
            informative prior from ``P_active``/``P_lognorm``). A parameter that ``is_sampled``
            rejects (non-positive prior rms, or bounds with no room) is held at its current value.
            See the base-class docstring for argument meaning.
        Returns:
            A new [sigma0, fknee, alpha] array with updated fknee and alpha.
        """
        sigma0_sq = float(noise_params[0])**2
        alpha_current = float(noise_params[2])
        fknee_current = float(noise_params[1])
        Ntod = len(residual)
        freqs = rfftfreq(Ntod, 1.0/fsamp)
        power = (1.0 / Ntod) * np.abs(forward_rfft(residual))**2

        # Select and bin each parameter's window before the Gibbs loop. In particular, bins must
        # not mix modes inside and outside that parameter's fit range.
        fit_data: dict[int, tuple[NDArray, NDArray, NDArray]] = {}
        for param_idx in (1, 2):
            if not self.is_sampled(param_idx):
                continue
            nu_min, nu_max = self.nu_fit[param_idx]
            name = self.param_names[param_idx]
            if not (np.isfinite(nu_min) and 0 <= nu_min < nu_max):
                raise ValueError(f"Invalid nu_fit range for {name}: {self.nu_fit[param_idx]}.")
            in_fit = (freqs > 0) & (freqs >= nu_min) & (freqs <= nu_max)
            f, p = freqs[in_fit], power[in_fit]
            if f.size == 0:
                raise ValueError(f"nu_fit for {name} contains no positive Fourier modes.")
            if bin_psd:
                bins = utils.expbin(f.size, nbin=100, nmin=1)
                weight = (bins[:, 1] - bins[:, 0]).astype(np.float64)
                f = utils.bin_data(bins, f)
                p = utils.bin_data(bins, p)
            else:
                weight = np.ones(f.size, dtype=np.float64)
            fit_data[param_idx] = (f, p.astype(np.float64, copy=False) / sigma0_sq, weight)

        # Grids span the uniform priors (single source of truth for the hard parameter bounds), and
        # each carries its parameter's log-prior, evaluated once because it does not depend on the
        # other parameter's current value.
        fk_lo, fk_hi = float(self.P_uni[1, 0]), float(self.P_uni[1, 1])
        al_lo, al_hi = float(self.P_uni[2, 0]), float(self.P_uni[2, 1])
        fknee_grid = np.logspace(np.log10(fk_lo), np.log10(fk_hi), n_grid)
        alpha_grid = np.linspace(al_lo, al_hi, n_grid)
        log_prior_fknee = self.log_prior(1, fknee_grid)
        log_prior_alpha = self.log_prior(2, alpha_grid)
        sample_fknee, sample_alpha = self.is_sampled(1), self.is_sampled(2)

        for _ in range(n_burnin + 1):
            # Drop sum(weight * log(power/sigma0**2)), which is constant across both grids.
            # The remaining likelihood is -sum(weight * (log(1+ratio) + power_scaled/(1+ratio))).
            if sample_fknee:
                f, power_scaled, weight = fit_data[1]
                log_L_fknee = _oof_loglike_grid(
                    f**alpha_current, fknee_grid**(-alpha_current), power_scaled, weight,
                ) + log_prior_fknee
                fknee_current = float(_inversion_sampler_1d(log_L_fknee, fknee_grid, rng))
            # 2. Sample alpha given the new fknee.
            if sample_alpha:
                f, power_scaled, weight = fit_data[2]
                log_L_alpha = _oof_loglike_grid(
                    np.log(f) - np.log(fknee_current), alpha_grid, power_scaled, weight,
                    exponentiate=True,
                ) + log_prior_alpha
                alpha_current = float(_inversion_sampler_1d(log_L_alpha, alpha_grid, rng))

        out = np.array(noise_params, dtype=np.float64, copy=True)
        out[1] = fknee_current
        out[2] = alpha_current
        return out


class NoisePSD2Oof(NoisePSD):
    """P(f) = sigma0^2 (1 + (f / f_knee)^alpha + (f / f_knee2)^alpha2)."""

    param_names = ('sigma0', 'fknee', 'alpha', 'fknee2', 'alpha2')

    def __init__(self,
                 P_active_mean: ArrayLike = (np.nan, 1.0, -2.7, 5.0, 1.0),
                 P_active_rms: ArrayLike = (np.nan, np.inf, np.inf, np.inf, np.inf),
                 P_uni: ArrayLike = ((np.nan, np.nan), (0.01, 100.0), (-4.5, -0.5), (0.01, 12.0),
                                     (1e-6, 5.0)),
                 nu_fit: ArrayLike = ((np.nan, np.nan), (0, 10.0), (0, 10.0), (0, 12.0),
                                      (0, 12.0)),
                 **kw):
        P_lognorm = np.array([False, True, False, True, False])  # sigma0, fknee, alpha, fknee2, alpha2
        super().__init__(P_active_mean=P_active_mean[:5], P_active_rms=P_active_rms[:5],
                         P_uni=P_uni[:5], nu_fit=nu_fit[:5], P_lognorm=P_lognorm, **kw)

    def eval_full(self, freqs: NDArray, noise_params: NDArray) -> NDArray:
        s0, fk, a, fk2, a2 = noise_params
        vals = np.full(len(freqs), s0 ** 2, dtype=np.float64)
        pos = freqs > 0
        vals[pos] = s0 ** 2 * (1.0 + (freqs[pos] / fk) ** a + (freqs[pos] / fk2) ** a2)
        return vals

    def eval_corr(self, freqs: NDArray, noise_params: NDArray) -> NDArray:
        s0, fk, a, fk2, a2 = noise_params
        vals = np.zeros(len(freqs), dtype=np.float64)
        pos = freqs > 0
        vals[pos] = s0 ** 2 * ((freqs[pos] / fk) ** a + (freqs[pos] / fk2) ** a2)
        return vals

    def sample_params(self, residual: NDArray, noise_params: NDArray, fsamp: float,
                      rng: np.random.Generator, *, bin_psd: bool = False,
                      n_grid: int = 150, n_burnin: int = 4) -> NDArray:
        """ Draw a sample of (fknee, alpha, fknee2, alpha2) for the double 1/f model.
            See the NoisePSDOof class docstring for full explanation.
        Returns:
            A new [sigma0, fknee, alpha, fknee2, alpha2] array with updated values.
        """
        sigma0_sq = float(noise_params[0])**2
        fknee_current = float(noise_params[1])
        alpha_current = float(noise_params[2])
        fknee2_current = float(noise_params[3])
        alpha2_current = float(noise_params[4])

        Ntod = len(residual)
        freqs = rfftfreq(Ntod, 1.0/fsamp)
        power = (1.0 / Ntod) * np.abs(forward_rfft(residual))**2

        # Select and bin each parameter's window before the Gibbs loop. In particular, bins must
        # not mix modes inside and outside that parameter's fit range.
        fit_data: dict[int, tuple[NDArray, NDArray, NDArray]] = {}
        for param_idx in (1, 2, 3, 4):
            if not self.is_sampled(param_idx):
                continue
            nu_min, nu_max = self.nu_fit[param_idx]
            name = self.param_names[param_idx]
            if not (np.isfinite(nu_min) and 0 <= nu_min < nu_max):
                raise ValueError(f"Invalid nu_fit range for {name}: {self.nu_fit[param_idx]}.")
            in_fit = (freqs > 0) & (freqs >= nu_min) & (freqs <= nu_max)
            f, p = freqs[in_fit], power[in_fit]
            if f.size == 0:
                raise ValueError(f"nu_fit for {name} contains no positive Fourier modes.")
            if bin_psd:
                bins = utils.expbin(f.size, nbin=100, nmin=1)
                weight = (bins[:, 1] - bins[:, 0]).astype(np.float64)
                f = utils.bin_data(bins, f)
                p = utils.bin_data(bins, p)
            else:
                weight = np.ones(f.size, dtype=np.float64)
            fit_data[param_idx] = (f, p.astype(np.float64, copy=False) / sigma0_sq, weight)

        # Grids span the uniform priors (single source of truth for the hard parameter bounds), and
        # each carries its parameter's log-prior, evaluated once because it does not depend on the
        # other parameter's current value.
        fk_lo, fk_hi   = float(self.P_uni[1, 0]), float(self.P_uni[1, 1])
        al_lo, al_hi   = float(self.P_uni[2, 0]), float(self.P_uni[2, 1])
        fk2_lo, fk2_hi = float(self.P_uni[3, 0]), float(self.P_uni[3, 1])
        al2_lo, al2_hi = float(self.P_uni[4, 0]), float(self.P_uni[4, 1])
        fknee_grid = np.geomspace(fk_lo, fk_hi, n_grid)
        alpha_grid = np.linspace(al_lo, al_hi, n_grid)
        fknee2_grid = np.geomspace(fk2_lo, fk2_hi, n_grid)
        alpha2_grid = np.linspace(al2_lo, al2_hi, n_grid)
        log_prior_fknee = self.log_prior(1, fknee_grid)
        log_prior_alpha = self.log_prior(2, alpha_grid)
        log_prior_fknee2 = self.log_prior(3, fknee2_grid)
        log_prior_alpha2 = self.log_prior(4, alpha2_grid)
        sample_fknee, sample_alpha = self.is_sampled(1), self.is_sampled(2)
        sample_fknee2, sample_alpha2 = self.is_sampled(3), self.is_sampled(4)

        for _ in range(n_burnin + 1):
            # Drop sum(weight * log(power/sigma0**2)), which is constant across both grids.
            # The remaining likelihood is -sum(weight * (log(1+ratio) + power_scaled/(1+ratio))).

            # 1. Sample fknee | alpha, fknee2, alpha2
            if sample_fknee:
                f, power_scaled, weight = fit_data[1]
                offset = 1.0 + (f / fknee2_current) ** alpha2_current # component 2 held fixed
                log_L_fknee = _oof_loglike_grid(
                    f**alpha_current, fknee_grid**(-alpha_current), power_scaled, weight,
                    offset=offset,
                ) + log_prior_fknee
                fknee_current = float(_inversion_sampler_1d(log_L_fknee, fknee_grid, rng))

            # 2. Sample alpha | fknee, fknee2, alpha2
            if sample_alpha:
                f, power_scaled, weight = fit_data[2]
                offset = 1.0 + (f / fknee2_current) ** alpha2_current # component 2 held fixed
                log_L_alpha = _oof_loglike_grid(
                    np.log(f) - np.log(fknee_current), alpha_grid, power_scaled, weight,
                    exponentiate=True, offset=offset,
                ) + log_prior_alpha
                alpha_current = float(_inversion_sampler_1d(log_L_alpha, alpha_grid, rng))

            # 3. Sample fknee2 | fknee, alpha, alpha2
            if sample_fknee2:
                f, power_scaled, weight = fit_data[3]
                offset = 1.0 + (f / fknee_current) ** alpha_current # component 1 held fixed
                log_L_fknee2 = _oof_loglike_grid(
                    f**alpha2_current, fknee2_grid**(-alpha2_current), power_scaled, weight,
                    offset=offset,
                ) + log_prior_fknee2
                fknee2_current = float(_inversion_sampler_1d(log_L_fknee2, fknee2_grid, rng))
                
            # 4. Sample alpha2 | fknee, alpha and fknee2
            if sample_alpha2:
                f, power_scaled, weight = fit_data[4]
                offset = 1.0 + (f / fknee_current) ** alpha_current # component 1 held fixed
                log_L_alpha2 = _oof_loglike_grid(
                    np.log(f) - np.log(fknee2_current), alpha2_grid, power_scaled, weight,
                    exponentiate=True, offset=offset,
                ) + log_prior_alpha2
                alpha2_current = float(_inversion_sampler_1d(log_L_alpha2, alpha2_grid, rng))
        out = np.array(noise_params, dtype=np.float64, copy=True)
        out[1] = fknee_current
        out[2] = alpha_current
        out[3] = fknee2_current
        out[4] = alpha2_current
        return out



class NoisePSDOofGauss(NoisePSD):
    # TODO: Implement.
    """P(f) = sigma0^2 (1 + (f / f_knee)^alpha
              + amp / f exp(-0.5 ((log10(f) - log10(loc)) / sigma)^2)).
    """

    param_names = ('sigma0', 'fknee', 'alpha', 'amp', 'loc', 'sigma')


class NoisePSDOofQuad(NoisePSD):
    # TODO: Implement.
    """P(f) = sigma0^2 (1 + (f / f_knee)^alpha) + slope f + quadratic f^2."""

    param_names = ('sigma0', 'fknee', 'alpha', 'slope', 'quadratic')


class NoisePSDSpline(NoisePSD):
    # TODO: Implement.
    """P(f) = spline(f; node_freqs, node_powers), with white floor sigma0^2."""

    param_names = ('sigma0', 'node_freqs', 'node_powers')


class NoisePSDWhite(NoisePSD):
    """P(f) = sigma0^2: white noise only, C3's ``white`` model.

    A reader selects it with ``noise_model=NoisePSDWhite()``. It has no correlated noise, so
    `Noise` refuses ``corr_noise.enabled: true`` with it, and sigma0 is its only parameter.
    """

    param_names = ('sigma0',)
    is_white = True

    def __init__(self):
        super().__init__(P_active_mean=[np.nan], P_active_rms=[np.nan], P_uni=[[np.nan, np.nan]],
                         nu_fit=[[np.nan, np.nan]], P_lognorm=[False])

    def eval_full(self, freqs: NDArray, noise_params: NDArray) -> NDArray:
        return np.full(len(freqs), float(noise_params[0])**2)

    def eval_corr(self, freqs: NDArray, noise_params: NDArray) -> NDArray:
        return np.zeros(len(freqs))
