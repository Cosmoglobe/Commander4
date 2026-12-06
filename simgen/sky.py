"""Sky components (swappable) and the per-band sky-model builder.

Each ``SkyComponent`` produces a beam-smoothed, band-resolution sky map (uK_RJ, the Stokes channels
of the band's polarization) for a given band:

    band_map(band) -> ndarray (npol, npix_eval)

Frequency scaling reuses Commander4's component SED classes
(``commander4.sky.component``), so the simulated sky's spectral behaviour is *by
construction* the model the main code assumes. Spatial templates come from PySM3 presets (or a FITS
map) for foregrounds and a CAMB realization for the CMB, the same pattern as
``commander4.simulations.inplace_litebird_sim``, generalized and de-hard-coded.

Add a new component by mapping its ``component_class`` to a ``SkyComponent`` subclass in
``_COMPONENT_BUILDERS``.
"""
import logging
import os
from abc import ABC, abstractmethod
import numpy as np
import healpy as hp
from numpy.typing import NDArray
from pixell.bunch import Bunch

import commander4.sky as c4comp
from commander4.parameters.bunch import as_bunch_recursive
from commander4.parameters.resolve import fill_defaults
from commander4.parameters.spec.components import COMPONENT_PARAMS
from simgen.config import bget

logger = logging.getLogger(__name__)

T_CMB = 2.72548          # [K_CMB]
C_LIGHT = 299792458.0    # [m/s]

# Default PySM3 preset per foreground class (matches inplace_litebird_sim).
_DEFAULT_PRESET = {"ThermalDust": "d0", "Synchrotron": "s5", "FreeFree": "f1", "SpinningDust": "a1"}

# Stokes-row selection for a band's polarization, from an always-IQU (3, npix) template/map.
_POL_ROWS = {"I": [0], "QU": [1, 2], "IQU": [0, 1, 2]}


def _scalar_nu_ref(comp_params: Bunch) -> float:
    """Single reference frequency (the I value if ``nu_ref`` is an ``[I, QU]`` pair)."""
    nu_ref = comp_params.nu_ref
    return float(nu_ref[0] if isinstance(nu_ref, (list, tuple)) else nu_ref)


def _build_c4_component(comp_cfg: Bunch, global_params: Bunch):
    """Instantiate the matching Commander4 component (used only for its ``get_sed``).

    The C4 component gets the settings of the sim's ``components`` block that C4's registry knows
    for its class, with the registry's defaults for the rest; the block also holds settings of the
    simulator itself, such as ``template``. The SED parameters (beta/T/nu_ref) must be supplied by
    the user. A missing ``polarization`` is IQU, and a missing ``lmax``, or ``lmax: "full"``, is
    2.5*nside.
    """
    spec = COMPONENT_PARAMS[comp_cfg.component_class]
    cp = {"polarization": "IQU", "lmax": "full"}
    cp.update({key: val for key, val in comp_cfg.items() if key in spec})
    if cp["lmax"] == "full":
        cp["lmax"] = (global_params.nside * 5) // 2
    path = ("components", comp_cfg._name)
    c4_params = as_bunch_recursive({
        "components": {comp_cfg._name: {"component_class": comp_cfg.component_class,
                                        **fill_defaults(cp, spec, path, {}, {})}},
        "compsep": {"double_precision": bget(global_params, "double_precision", False)}})
    return getattr(c4comp, comp_cfg.component_class)(c4_params, comp_cfg._name, "I")


def _select_pol(iqu_map: NDArray, polarization: str) -> NDArray:
    """Select the Stokes rows a band needs from an IQU (3, npix) map."""
    return np.ascontiguousarray(iqu_map[_POL_ROWS[polarization]])


class SkyComponent(ABC):
    """Base class for one simulated sky component: a spatial template plus a frequency scaling."""

    def __init__(self, comp_cfg: Bunch, global_params: Bunch):
        self.comp_cfg = comp_cfg
        self.global_params = global_params
        self.name = comp_cfg._name

    @abstractmethod
    def band_map(self, band) -> NDArray[np.floating]:
        """Beam-smoothed (npol, npix_eval) map for ``band``, in the band's unit (uK_RJ)."""

    def truth_map(self, nside: int) -> NDArray[np.floating]:
        """This component's input *amplitude*: the (3, npix) IQU sky at its own ``nu_ref``.

        Unsmoothed and in the run's sky unit, so that ``truth_map(nside) * get_sed(nu)``, smoothed
        by the band beam, reproduces ``band_map``. That is exactly the quantity a Commander4
        ``DiffuseComponent`` carries in its alms (see ``write_component_truth_maps``).
        """
        raise NotImplementedError(
            f"Sky component {type(self).__name__} does not define truth_map; either implement it "
            "or set simulation.write_component_truth_maps: false.")


def _synthesize(alms: NDArray, nside: int, fwhm_rad: float = 0.0) -> NDArray[np.float32]:
    """IQU map at `nside` from TEB `alms`, Gaussian-smoothed and cut at the band limit 3*nside-1.

    This is the B*Y*a model C4 fits: the same Gaussian window multiplies T, E and B, as in
    `DiffuseComponent.comp2band` (healpy's own `fwhm` smoothing gives E and B a slightly different
    spin-2 window), there is no pixel window, and nothing above the band limit is left to fold into
    it.
    Smoothing at a finer nside and averaging pixels down with `ud_grade` would break all three.
    """
    lmax_in = hp.Alm.getlmax(alms.shape[-1])
    lmax = min(lmax_in, 3*nside - 1)
    window = hp.gauss_beam(fwhm_rad, lmax=lmax)
    alms = [hp.almxfl(hp.resize_alm(alm, lmax_in, lmax_in, lmax, lmax), window) for alm in alms]
    return hp.alm2map(alms, nside, lmax=lmax, pixwin=False).astype(np.float32)


class DiffuseComponent(SkyComponent):
    """Foreground with a PySM3-preset (or FITS) spatial template scaled by a C4 SED.

    The IQU template is realized once at the component's reference frequency and turned into alms;
    for each band they are beam-smoothed, synthesized at the band nside (see `_synthesize`) and
    multiplied by the C4 ``get_sed(band.freq)``.
    """
    def __init__(self, comp_cfg: Bunch, global_params: Bunch):
        super().__init__(comp_cfg, global_params)
        self.c4 = _build_c4_component(comp_cfg, global_params)
        self.nu_ref = _scalar_nu_ref(comp_cfg)
        self.template_cfg = bget(comp_cfg, "template", Bunch())
        self.units = bget(global_params, "units", "uK_RJ")
        self._template_iqu: NDArray | None = None   # (3, npix_base), uK_RJ, unsmoothed
        self._alms: NDArray | None = None           # (3, nalm), TEB alms of the template

    def _template(self) -> NDArray:
        if self._template_iqu is not None:
            return self._template_iqu
        import pysm3
        import pysm3.units as u
        source = bget(self.template_cfg, "source", "pysm3")
        base_nside = min(1024, self.global_params.nside)
        if source == "pysm3":
            preset = bget(self.template_cfg, "preset", _DEFAULT_PRESET[self.comp_cfg.component_class])
            sky = pysm3.Sky(nside=base_nside, preset_strings=[preset], output_unit=u.Unit(self.units))
            iqu = np.asarray(sky.get_emission(self.nu_ref * u.GHz).value, dtype=np.float32)
        elif source == "fits":
            m = np.atleast_2d(hp.read_map(self.template_cfg.path, field=None)).astype(np.float32)
            iqu = np.zeros((3, m.shape[-1]), dtype=np.float32)
            iqu[:m.shape[0]] = m   # pad I-only templates with zero Q/U
        else:
            raise ValueError(f"Unknown template source {source!r} for component {self.name!r}.")
        self._template_iqu = iqu
        return iqu

    def _template_alms(self) -> NDArray:
        """The template's TEB alms, up to the band limit of the template's nside (the transform
        `hp.smoothing` would make, done once for all bands)."""
        if self._alms is None:
            self._alms = hp.map2alm(self._template().astype(np.float64))
        return self._alms

    def band_map(self, band) -> NDArray[np.floating]:
        m = _synthesize(self._template_alms(), band.eval_nside, band.fwhm_rad)
        return _select_pol(m * self.c4.get_sed(band.freq), band.polarization)

    def truth_map(self, nside: int) -> NDArray[np.floating]:
        # The template is already realized at nu_ref in the run's unit, so it *is* the amplitude.
        # Kept in pixel space: a round trip through alms up to 3*nside-1 is only good to ~1 %.
        return hp.ud_grade(self._template(), nside).astype(np.float32)


class CMBComponent(SkyComponent):
    """CMB realization from CAMB (optionally plus the solar dipole), scaled to each band.

    The realization is drawn once in uK_CMB at the configured ``seed``; per band it is beam-smoothed
    and converted from uK_CMB to the band unit at the band frequency (the CMB SED).
    """
    _DEFAULT_COSMO = dict(H0=67.5, ombh2=0.022, omch2=0.122, mnu=0.06, omk=0.0,
                          tau=0.06, As=2.0e-9, ns=0.965)

    def __init__(self, comp_cfg: Bunch, global_params: Bunch):
        super().__init__(comp_cfg, global_params)
        self.lmax = bget(comp_cfg, "lmax", 3 * global_params.nside - 1)
        if self.lmax == "full":
            self.lmax = (global_params.nside * 5) // 2
        # Commander4's CMB stores its amplitude in uK_RJ referenced to `nu_ref` (default 1 GHz,
        # where uK_RJ ~= uK_CMB), and its SED is the thermodynamic-to-RJ ratio relative to it.
        self.nu_ref = float(bget(comp_cfg, "nu_ref", 1.0))
        self.units = bget(global_params, "units", "uK_RJ")
        self.seed = int(bget(global_params, "seed", 0))
        self.solar_dipole = bool(bget(comp_cfg, "solar_dipole", False))
        self.cosmo = {**self._DEFAULT_COSMO, **bget(comp_cfg, "cosmology", {})}
        self._alms: NDArray | None = None   # (3, nalm), uK_CMB

    def _build_alms(self) -> NDArray:
        if self._alms is not None:
            return self._alms
        import camb
        pars = camb.set_params(halofit_version='mead', lmax=self.lmax, **self.cosmo)
        powers = camb.get_results(pars).get_cmb_power_spectra(pars, CMB_unit='muK', raw_cl=True)
        totCL = powers['total']
        ell = np.arange(self.lmax + 1)
        Cls = np.array([totCL[ell, 0], totCL[ell, 1], totCL[ell, 2], totCL[ell, 3]])
        np.random.seed(self.seed)
        alms = hp.synalm(Cls, lmax=self.lmax, new=True)
        if self.solar_dipole:
            alms[0] += self._solar_dipole_alm()
        self._alms = alms
        return alms

    def _solar_dipole_alm(self) -> NDArray:
        """l=1 alms for the BEYONDPLANCK solar dipole (intensity only)."""
        amp_uK, glon, glat = 3362.7, 264.11, 48.279
        theta, phi = np.deg2rad(90.0 - glat), np.deg2rad(glon)
        norm = amp_uK * np.sqrt(4 * np.pi / 3)
        dip = np.zeros(hp.Alm.getsize(self.lmax), dtype=np.complex128)
        dip[hp.Alm.getidx(self.lmax, 1, 0)] = norm * np.cos(theta)
        dip[hp.Alm.getidx(self.lmax, 1, 1)] = -norm * np.sin(theta) * np.exp(-1j * phi) / np.sqrt(2)
        return dip

    def band_map(self, band) -> NDArray[np.floating]:
        import pysm3.units as u
        cmb = _synthesize(self._build_alms(), band.eval_nside, band.fwhm_rad)  # uK_CMB
        cmb = (cmb * u.uK_CMB).to(u.Unit(band.units),
                                  equivalencies=u.cmb_equivalencies(band.freq * u.GHz)).value
        return _select_pol(np.asarray(cmb, dtype=np.float32), band.polarization)

    def truth_map(self, nside: int) -> NDArray[np.floating]:
        # Same realization as band_map, but converted at nu_ref rather than the band frequency and
        # left unsmoothed, so multiplying by the C4 CMB SED (the ratio of the two conversions)
        # and smoothing reproduces band_map exactly.
        import pysm3.units as u
        cmb = hp.alm2map(self._build_alms(), nside, pixwin=False)   # uK_CMB
        cmb = (cmb * u.uK_CMB).to(u.Unit(self.units),
                                  equivalencies=u.cmb_equivalencies(self.nu_ref * u.GHz)).value
        return np.asarray(cmb, dtype=np.float32)


class GriddedPointSources(SkyComponent):
    """Synthetic sky: equal-amplitude point sources on a regular (lon, lat) grid.

    Sources are placed at the nodes of a regular grid (``nlon`` x ``nlat``) spanning ``lon_range_deg``
    x ``lat_range_deg`` (Galactic), each with the same intensity ``amplitude`` (in the band unit,
    before beam smoothing). The map is intensity-only (Q/U stay zero). By default the amplitude is
    frequency-independent ("same amplitude" in every band); a power-law SED ``(nu/nu_ref)^beta`` can
    be enabled with a non-zero ``beta``.

    Params:
        amplitude: per-source intensity in the band unit (pre-smoothing pixel value).
        nlon, nlat: number of sources along longitude / latitude.
        lon_range_deg, lat_range_deg: grid extent (defaults: full longitude, [-80, 80] lat).
        beta, nu_ref: optional SED power-law (default beta=0 -> flat).
    """
    def __init__(self, comp_cfg: Bunch, global_params: Bunch):
        super().__init__(comp_cfg, global_params)
        self.amplitude = float(bget(comp_cfg, "amplitude", 1.0e3))
        self.nlon = int(bget(comp_cfg, "nlon", 12))
        self.nlat = int(bget(comp_cfg, "nlat", 6))
        self.lon_range = bget(comp_cfg, "lon_range_deg", [0.0, 360.0])
        self.lat_range = bget(comp_cfg, "lat_range_deg", [-80.0, 80.0])
        self.beta = float(bget(comp_cfg, "beta", 0.0))
        self.nu_ref = float(bget(comp_cfg, "nu_ref", 100.0))
        self.polarization = bget(comp_cfg, "polarization", "I")

    def _source_pixels(self, nside: int) -> NDArray[np.integer]:
        # Avoid placing a duplicate source at both 0 and 360 deg when the grid spans the full circle.
        full_circle = abs((self.lon_range[1] - self.lon_range[0]) - 360.0) < 1e-9
        lons = np.linspace(self.lon_range[0], self.lon_range[1], self.nlon, endpoint=not full_circle)
        lats = np.linspace(self.lat_range[0], self.lat_range[1], self.nlat)
        lon_grid, lat_grid = np.meshgrid(lons, lats)
        theta = np.deg2rad(90.0 - lat_grid.ravel())
        phi = np.deg2rad(lon_grid.ravel() % 360.0)
        return np.unique(hp.ang2pix(nside, theta, phi))

    def band_map(self, band) -> NDArray[np.floating]:
        sed = (band.freq / self.nu_ref) ** self.beta if self.beta != 0.0 else 1.0
        m = np.zeros((3, 12 * band.eval_nside**2), dtype=np.float32)
        m[0, self._source_pixels(band.eval_nside)] = self.amplitude * sed
        if band.fwhm_rad > 0:
            m[0] = np.asarray(hp.smoothing(m[0], fwhm=band.fwhm_rad), dtype=np.float32)
        return _select_pol(m, band.polarization)

    def truth_map(self, nside: int) -> NDArray[np.floating]:
        # At nu_ref the SED is unity, so the amplitude is just the bare (unsmoothed) source grid.
        m = np.zeros((3, 12 * nside**2), dtype=np.float32)
        m[0, self._source_pixels(nside)] = self.amplitude
        return m

    def catalogue_table(self, nside: int) -> tuple[list[str], NDArray[np.floating]]:
        """The source list as a Commander4 `RadioSources` catalogue: column names and their values.

        `RadioSources` describes a source by a flux density in mJy, while this component paints a
        pixel value in uK_RJ, so the two differ by the pixel solid angle and the flux-to-brightness
        conversion at `nu_ref`. Both descriptions integrate to the same total brightness:

            I[mJy] * (mJy/sr -> uK_RJ) = amplitude[uK_RJ] * pixel_area[sr]

        The pixel area is that of `nside`, since a source here *is* one pixel of the simulation
        grid; a catalogue written for one nside therefore does not describe the same sky at
        another. Spectral indices follow `RadioSources.get_sed`, which uses `alpha - 2` to go from
        a flux-density index to brightness temperature, so `alpha = beta + 2`.

        Args:
            nside: The simulation grid the sources were painted on.

        Returns:
            `(column_names, table)`, `table` having one row per source.
        """
        import pysm3.units as pysm3u

        mjysr_to_ukrj = (pysm3u.mJy / pysm3u.steradian).to(
            pysm3u.uK_RJ, equivalencies=pysm3u.cmb_equivalencies(self.nu_ref * pysm3u.GHz))
        pix = self._source_pixels(nside)
        lon, lat = hp.pix2ang(nside, pix, lonlat=True)
        flux_mjy = self.amplitude * hp.nside2pixarea(nside) / float(mjysr_to_ukrj)
        table = np.zeros((pix.size, 4))
        table[:, 0] = lon
        table[:, 1] = lat
        table[:, 2] = flux_mjy
        table[:, 3] = self.beta + 2.0
        return ["Glon(deg)", "Glat(deg)", "I(mJy)", "alpha_I"], table


_COMPONENT_BUILDERS: dict[str, type[SkyComponent]] = {
    "CMB": CMBComponent,
    "ThermalDust": DiffuseComponent,
    "Synchrotron": DiffuseComponent,
    "FreeFree": DiffuseComponent,
    "SpinningDust": DiffuseComponent,
    "GriddedPointSources": GriddedPointSources,
}


def build_components(params: Bunch) -> list[SkyComponent]:
    """Instantiate enabled sky components from the (C4-style) top-level ``components`` block."""
    components = []
    for _, comp_cfg in params.components.items():
        if not bget(comp_cfg, "enabled", False):
            continue
        cls = _COMPONENT_BUILDERS.get(comp_cfg.component_class)
        if cls is None:
            raise NotImplementedError(
                f"simgen has no sky model for component_class {comp_cfg.component_class!r} "
                f"(supported: {sorted(_COMPONENT_BUILDERS)}).")
        components.append(cls(comp_cfg, params.general))
    return components


def write_component_truth_maps(output_dir: str, components: list[SkyComponent],
                               nside: int, units: str) -> None:
    """Write each component's input amplitude map to ``<output_dir>/truth_<name>.fits``.

    The map is the component's *amplitude*, not its contribution to any band: the unsmoothed IQU
    sky at the component's own reference frequency, in the run's sky unit. That is exactly what a
    Commander4 ``DiffuseComponent`` holds in its alms, so the file can be handed straight back to
    the matching component as ``init_from`` (start the chain at the truth) or as
    ``amp_prior_mean_map`` (the mean mu of the Gaussian amplitude prior). It is also what a
    recovered component map has to be compared against. Beams and the per-band SED scaling are
    applied by Commander4's mixing operator, so neither is baked in here.

    Commander4 infers a map's polarization content from its shape, not its column names, so all
    three Stokes rows are always written; a component with no polarized emission simply gets zeros.
    """
    for comp in components:
        path = os.path.join(output_dir, f"truth_{comp.name}.fits")
        hp.write_map(path, comp.truth_map(nside), overwrite=True, dtype=np.float32,
                     extra_header=[("NU_REF", comp.nu_ref, "Reference frequency [GHz]"),
                                   ("BUNIT", units, "Amplitude unit"),
                                   ("COMPCLS", comp.comp_cfg.component_class, "Component class")])
        logger.info("Wrote input amplitude map for component %s (nu_ref = %g GHz, %s) to %s.",
                    comp.name, comp.nu_ref, units, path)
        # Point-source components additionally get a catalogue, which is what Commander4's
        # `RadioSources` reads: a truth *map* cannot be handed to it, because it models sources as
        # a source list painted through the band beam rather than as pixels.
        if hasattr(comp, "catalogue_table"):
            write_source_catalogue(output_dir, comp, nside)


def write_source_catalogue(output_dir: str, comp: SkyComponent, nside: int) -> None:
    """Write a point-source component's source list to ``<output_dir>/catalogue_<name>.dat``.

    The format is the whitespace-separated table Commander4's `RadioSources.read_dat_to_bunch`
    expects: comment lines, of which the last one before the data names the columns. Point it at
    with `template_path` and set the component's `nu_ref` to the one recorded in the header.
    """
    columns, table = comp.catalogue_table(nside)
    path = os.path.join(output_dir, f"catalogue_{comp.name}.dat")
    with open(path, "w") as f:
        f.write(f"# Point-source catalogue written by simgen for component {comp.name}.\n")
        f.write("# SED model type      = radio\n")
        f.write(f"# Reference frequency = {comp.nu_ref:10.2f} GHz\n")
        f.write(f"# Painted on an nside = {nside} grid; fluxes assume that pixel area.\n")
        f.write("# " + " ".join(f"{name:>14s}" for name in columns) + "\n")
        for row in table:
            f.write("  " + " ".join(f"{value:14.6f}" for value in row) + "\n")
    logger.info("Wrote %d-source catalogue for component %s (nu_ref = %g GHz) to %s.",
                table.shape[0], comp.name, comp.nu_ref, path)


def build_band_sky_maps(params: Bunch, bands: list,
                        truth_map_dir: str | None = None) -> dict[str, NDArray[np.floating]]:
    """Build the summed (npol, npix_eval) sky map for every band. Call on one rank, then broadcast.

    When ``truth_map_dir`` is given, each component's input amplitude map is also written there
    (see ``write_component_truth_maps``); this happens here because it is where the constructed
    components live, and rebuilding them would mean re-running PySM3/CAMB.
    """
    components = build_components(params)
    if truth_map_dir is not None:
        write_component_truth_maps(truth_map_dir, components, params.general.nside,
                                   bget(params.general, "units", "uK_RJ"))
    band_maps: dict[str, NDArray] = {}
    for band in bands:
        acc = np.zeros((band.npol, 12 * band.eval_nside**2), dtype=np.float32)
        for comp in components:
            acc += comp.band_map(band)
        band_maps[band.name] = acc
        logger.info("Built sky map for band %s (%d components, nside %d).",
                    band.name, len(components), band.eval_nside)
    return band_maps


def compute_orbital_dipole(vsun: NDArray, pix: NDArray, nside: int, freq: float,
                           units: str) -> NDArray[np.floating]:
    """Relativistic orbital dipole along ``pix`` for velocity ``vsun`` (m/s, Galactic), in ``units``.

    Ported from ``inplace_litebird_sim.get_orbital_dipole``: amplitude is computed in K_CMB then
    converted to the band unit at the band frequency.
    """
    import ducc0
    import pysm3.units as u
    pointing_vec = ducc0.healpix.Healpix_Base(nside, "RING").pix2vec(pix)
    beta_vec = vsun / C_LIGHT
    gamma = 1.0 / np.sqrt(1.0 - np.dot(vsun, vsun) / C_LIGHT**2)
    dot = pointing_vec @ beta_vec
    amp_KCMB = T_CMB * (1.0 / (gamma * (1.0 - dot)) - 1.0)
    KCMB_to_units = (1.0 * u.K_CMB).to(u.Unit(units),
                                       equivalencies=u.cmb_equivalencies(freq * u.GHz)).value
    return (amp_KCMB * KCMB_to_units).astype(np.float32)
