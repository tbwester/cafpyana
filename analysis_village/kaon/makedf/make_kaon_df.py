import functools
import hashlib
import os

import makedf.getsyst as getsyst
import makedf.util as util
import pyanalib.pandas_helpers as ph
import numpy as np
import pandas as pd
from makedf import chi2pid
from makedf.makedf import make_mchdrdf, make_potdf_bnb, make_trkhitdf

from . import beam_fom, range_momentum
from .provenance import UNKNOWN_FILE_KEY, file_key
from .stamp import stamp_columns

KPDG = {'kplus': 321, 'kzero': 311}
KMASS = {'kplus': 0.493677, 'kzero': 0.497611}
TRUE_KE_CUT = 0.

# Final-state species counted per true interaction: (pdg, mass GeV, KE cut GeV).
# The counts are needed for studies that select on matched final states, e.g.
# comparing the systematic budget for 1-pion against 1-kaon topologies.
#
# Thresholds approximate SBND reconstruction thresholds; they are deliberately
# fixed rather than tuned. A cut of 0. means "count all":
#   pi0         decays immediately, the daughters carry the real threshold
#   kaons       true kaon KE is stored separately (true_E_kaon/true_P_kaon), so
#               the kaon threshold is applied downstream, on the fly
PRIM_SPECIES = {
    "n_piplus":  (  211, 0.139570, 0.025),
    "n_piminus": ( -211, 0.139570, 0.025),
    "n_pi0":     (  111, 0.134977, 0.0),
    "n_kplus":   (  321, 0.493677, 0.0),
    "n_kminus":  ( -321, 0.493677, 0.0),
    "n_k0":      (  311, 0.497611, 0.0),
    "n_klong":   (  130, 0.497611, 0.0),
    "n_kshort":  (  310, 0.497611, 0.0),
    "n_proton":  ( 2212, 0.938272, 0.050),
    "n_mu":      (   13, 0.105658, 0.025),
    "n_mubar":   (  -13, 0.105658, 0.025),
    "n_e":       (   11, 0.000511, 0.010),
    "n_ebar":    (  -11, 0.000511, 0.010),
    "n_gamma":   (   22, 0.0,      0.010),
}

# --- true available energy ----------------------------------------------------
# E_avail of an interaction: the visible energy of its primaries (after FSI) without the
# leading K+ and the primary charged lepton. Invisible: neutrinos, neutrons, K_L. Total energy:
# pi0, photons, electrons. Kinetic energy: every other hadron. Weakly decaying strange hadrons
# are decayed in flight (two-body, isotropic in the rest frame) and their daughters counted by
# the same rules, since what the detector sees of a Lambda -> n pi0 is the pi0. Split into
# proton-like (baryons, kaons), charged-pion and electromagnetic parts. The decay channel and
# angle come from a hash of each primary's genE and position in the record, so a respin
# reproduces the column. kaonana studies/obsvars/eavail.py is the reference implementation.
_EAV_M = {"p": 0.938272, "n": 0.939565, "pic": 0.139570, "pi0": 0.134977,
          "lambda": 1.115683, "sigmap": 1.18937, "sigmam": 1.197449, "sigma0": 1.192642}
_EAV_INVISIBLE = (12, -12, 14, -14, 16, -16, 2112, -2112, 130)
_EAV_EM = (111, 22, 11, -11)


def _eav_uniforms(keys: np.ndarray, n: int) -> np.ndarray:
    """*n* uniforms in [0, 1) per uint64 key (splitmix64)."""
    out = np.empty((len(keys), n))
    with np.errstate(over="ignore"):
        for i in range(n):
            z = keys + np.uint64(0x9E3779B97F4A7C15) * np.uint64(i + 1)
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            z = z ^ (z >> np.uint64(31))
            out[:, i] = (z >> np.uint64(11)).astype(np.float64) / float(1 << 53)
    return out


def _eav_daughter_energy(e, p, m_parent, m1, m2, cos):
    e_star = (m_parent**2 + m1**2 - m2**2) / (2 * m_parent)
    p_star = np.sqrt(np.maximum(e_star**2 - m1**2, 0.0))
    return (e * e_star + p * p_star * cos) / m_parent


def _eav_lambda(e, p, u_channel, u_cos):
    m = _EAV_M
    to_p = u_channel < 0.639
    cos = 2 * u_cos - 1
    e_pim = _eav_daughter_energy(e, p, m["lambda"], m["pic"], m["p"], cos)
    e_pi0 = _eav_daughter_energy(e, p, m["lambda"], m["pi0"], m["n"], cos)
    return (np.where(to_p, e - e_pim - m["p"], 0.0), np.where(to_p, e_pim - m["pic"], 0.0),
            np.where(to_p, 0.0, e_pi0))


def eavail_components(pdg, e, p, u):
    """Per primary (proton-like KE, charged-pion KE, EM energy) in GeV; *u* is (n, 4) uniforms."""
    m = _EAV_M
    pdg = np.asarray(pdg)
    a = np.abs(pdg)
    mass = np.sqrt(np.maximum(e**2 - p**2, 0.0))
    vp = np.where(~np.isin(a, (211, 11, 22, 111)) & ~np.isin(pdg, _EAV_INVISIBLE), e - mass, 0.0)
    vpi = np.where(a == 211, e - mass, 0.0)
    vem = np.where(np.isin(pdg, _EAV_EM), e, 0.0)
    s = a == 3122
    vp[s], vpi[s], vem[s] = _eav_lambda(e[s], p[s], u[s, 0], u[s, 1])
    s = a == 3222
    to_p = u[s, 0] < 0.516
    cos = 2 * u[s, 1] - 1
    e_pi0 = _eav_daughter_energy(e[s], p[s], m["sigmap"], m["pi0"], m["p"], cos)
    e_pip = _eav_daughter_energy(e[s], p[s], m["sigmap"], m["pic"], m["n"], cos)
    vp[s] = np.where(to_p, e[s] - e_pi0 - m["p"], 0.0)
    vem[s] = np.where(to_p, e_pi0, 0.0)
    vpi[s] = np.where(to_p, 0.0, e_pip - m["pic"])
    s = a == 3112
    vp[s], vem[s] = 0.0, 0.0
    vpi[s] = _eav_daughter_energy(e[s], p[s], m["sigmam"], m["pic"], m["n"], 2 * u[s, 1] - 1) - m["pic"]
    s = a == 3212
    e_g = _eav_daughter_energy(e[s], p[s], m["sigma0"], 0.0, m["lambda"], 2 * u[s, 1] - 1)
    e_l = e[s] - e_g
    p_l = np.sqrt(np.maximum(e_l**2 - m["lambda"]**2, 0.0))
    lp, lpi, lem = _eav_lambda(e_l, p_l, u[s, 2], u[s, 3])
    vp[s], vpi[s], vem[s] = lp, lpi, lem + e_g
    k_s = (a == 310) | ((a == 311) & (u[:, 2] < 0.5))
    vp[(a == 311) & ~k_s] = 0.0
    to_charged = u[k_s, 0] < 0.692
    vp[k_s] = 0.0
    vpi[k_s] = np.where(to_charged, e[k_s] - 2 * m["pic"], 0.0)
    vem[k_s] = np.where(to_charged, 0.0, e[k_s])
    return vp, vpi, vem


def true_eavail(prim: pd.DataFrame) -> pd.DataFrame:
    """``true_e_avail`` and its parts per interaction, from primaries with pdg, genE, genp."""
    levels = list(range(prim.index.nlevels - 1))
    pdg = prim["pdg"].to_numpy().astype(int)
    e = prim["genE"].to_numpy(float)
    genp = prim["genp"]
    p = np.sqrt(genp["x"].to_numpy(float) ** 2 + genp["y"].to_numpy(float) ** 2
                + genp["z"].to_numpy(float) ** 2)
    pos = prim.groupby(level=levels).cumcount().to_numpy().astype(np.uint64)
    keys = np.round(np.nan_to_num(e) * 1e7).astype(np.int64).astype(np.uint64) * np.uint64(1000003) + pos
    vp, vpi, vem = eavail_components(pdg, np.nan_to_num(e), np.nan_to_num(p), _eav_uniforms(keys, 4))
    parts = pd.DataFrame({"true_e_avail_p": vp, "true_e_avail_pi": vpi, "true_e_avail_em": vem},
                         index=prim.index)
    # Not counted: the leading K+ (the measured kaon) and the charged lepton of a CC interaction.
    ranked = prim.assign(_e=np.nan_to_num(e))
    for code in ((321,), (11, -11, 13, -13, 15, -15)):
        cand = ranked[ranked["pdg"].isin(code)]
        if len(cand):
            drop = cand["_e"].groupby(level=levels).idxmax().to_numpy()
            parts.loc[list(drop)] = 0.0
    out = parts.groupby(level=levels).sum()
    out["true_e_avail"] = out.sum(axis=1)
    return out.astype("float32")


#: true_type's available-energy columns, from :func:`true_eavail`.
EAVAIL_COLS = ("true_e_avail", "true_e_avail_p", "true_e_avail_pi", "true_e_avail_em")


InFV_SBND = functools.partial(util.InFV, inzback=np.nan, det='SBND')


# --- row preselection (kaon_format 5) -----------------------------------------
# Per-pfp tables keep the non-clear-cosmic slices with a reco vertex in `util.InAV`; syst keeps
# the neutrinos such a slice matches, the true-FV ones, and any with a true K+ (kaonana v5 D1).
# This couples syst to reco: a reco respin that moves slice vertices needs a syst respin.

#: The two slice levels of a single-file frame, as `loadbranches` names them.
SLICE_LEVELS = ("entry", "rec.slc..index")

#: One file's preselected slices, cached on the recTree as `_HIT_CACHE` is.
_SLICE_CACHE = {"recTree": None, "slices": None}


def kept_slices(f) -> pd.DataFrame:
    """This file's preselected slices, indexed by `SLICE_LEVELS`, with their `tmatch_idx`."""
    tree = f["recTree"]
    if _SLICE_CACHE["recTree"] is not tree:
        slc = ph.loadbranches(tree, [
            "rec.slc.is_clear_cosmic", "rec.slc.tmatch.index",
            "rec.slc.vertex.x", "rec.slc.vertex.y", "rec.slc.vertex.z"]).rec.slc
        slc.columns = ["_".join(str(c) for c in col if c) for col in slc.columns]
        vertex = slc[["vertex_x", "vertex_y", "vertex_z"]].set_axis(["x", "y", "z"], axis=1)
        keep = (slc["is_clear_cosmic"] == 0) & util.InAV(vertex).fillna(False)
        kept = pd.DataFrame({"tmatch_idx": slc["tmatch_idx"][keep]})
        kept.index = kept.index.set_names(list(SLICE_LEVELS))
        _SLICE_CACHE["recTree"], _SLICE_CACHE["slices"] = tree, kept
    return _SLICE_CACHE["slices"]


def in_kept_slices(f, frame: pd.DataFrame) -> pd.DataFrame:
    """The rows of *frame* (indexed on a slice and below) whose slice `kept_slices` keeps."""
    keys = pd.MultiIndex.from_arrays([frame.index.get_level_values(n) for n in SLICE_LEVELS])
    return frame[keys.isin(kept_slices(f).index)]

# Decay modes, keyed by the sorted multiset of the PDGs of the kaon's decay
# products. Recorded because true_type cannot express it: a three-body decay
# belongs in type 3, while a two-body decay whose MIP left the FV is acceptance
# loss, and today both land there with nothing to tell them apart.
DECAY_MODE_UNKNOWN = 0
DECAY_MODES = {
    (-13, 14): 1,          # Kmu2   K+ -> mu+ nu
    (-13, 14, 111): 2,     # Kmu3   K+ -> pi0 mu+ nu
    (111, 211): 3,         # K2pi   K+ -> pi+ pi0
    (-211, 211, 211): 4,   # K3pi   K+ -> pi+ pi+ pi-
    (-11, 12, 111): 5,     # Ke3    K+ -> pi0 e+ nu
    (111, 111, 211): 6,    # K3pi0  K+ -> pi+ pi0 pi0
}

# ``rec.true_particles.start_process`` for G4's Decay process. Which daughters
# belong to the decay is read off this rather than guessed from their PDGs: a
# delta ray is eIoni (14), an inelastic product is 13 and a recoiling nucleus is
# 31 or 44, so one comparison separates all three from the decay products. A PDG
# rule cannot -- the Ke3 positron and a delta ray are both an e+.
G4_PROCESS_DECAY = 3


def k_has_daughter(tpartdf: pd.DataFrame, ktype: str, require_contained: bool=True,
                   primary_kaons=None) -> pd.DataFrame:
    """
    Signal identification using backward hierarchy traversal.

    Returns a DataFrame indexed by (entry, interaction_id) with columns:
        daughter_pdg      the MIP type the kaon decayed to (-13 or 211)
        n_k_interactions  how many hadronic interactions the kaon underwent
                          before producing that MIP

    Handles arbitrary scattering depths and preserves the MIP type.

    n_k_interactions counts kaon->kaon steps in the chain, so 0 means the
    primary kaon decayed straight to the MIP, 1 means it re-interacted once and
    the resulting kaon segment decayed, and so on. Each iteration of the
    traversal below walks back exactly one generation, and every row in
    `active` sits at the same depth by construction, so a scalar counter is
    sufficient.

    Both the MIP and the `ndaughters_p <= 2` two-body guard are restricted to
    G4 *decay* products. Counting every daughter instead counts whatever else
    G4 recorded off the same track, and the recoiling argon nucleus of a decay
    at rest is enough to push a clean Kmu2 to three daughters and refuse it --
    4.5% of contained two-body decays over the 194 reference flatcafs, all of
    which then land in true_type 3.

    *primary_kaons*, (entry, G4ID) pairs, restricts the chains to those vertex kaons
    (true_type passes leading_primary_kaon); None accepts any.
    """
    nullcols = ['daughter_pdg', 'n_k_interactions']
    nulldf = pd.DataFrame(columns=nullcols, dtype=float)
    if tpartdf.empty:
        return nulldf

    df = tpartdf.copy()
    df.columns = ['.'.join(n for n in c if n != '') for c in df.columns]
    df = df.reset_index()

    decay_products = df[df.start_process == G4_PROCESS_DECAY]
    dtr_counts = decay_products.groupby(['entry', 'parent']).size().rename('ndaughters')
    df = df.merge(dtr_counts, left_on=['entry', 'G4ID'], right_index=True, how='left')
    df['ndaughters'] = df['ndaughters'].fillna(0)

    target_pdgs = [-13, 211] if ktype == 'kplus' else []
    # The MIP must itself be a decay product. Without this the guard above would
    # admit a pion knocked out of an inelastic interaction: such a kaon has no
    # decay daughters at all, so its ndaughters is 0 and `<= 2` passes vacuously.
    active = df[df.pdg.isin(target_pdgs)
                & (df.start_process == G4_PROCESS_DECAY)].copy()
    active['daughter_pdg'] = active['pdg']

    if active.empty:
        return nulldf

    if require_contained:
        dtr_start = active[['start.x', 'start.y', 'start.z']].rename(columns=lambda x: x.split('.')[-1])
        dtr_end = active[['end.x', 'end.y', 'end.z']].rename(columns=lambda x: x.split('.')[-1])
        active = active[InFV_SBND(dtr_start) & InFV_SBND(dtr_end)]

    if active.empty:
        return nulldf

    signal_results = []
    k_pdg = KPDG[ktype]
    is_first_step = True
    n_k_interactions = 0

    while not active.empty:
        parents = active.merge(
            df[['entry', 'G4ID', 'pdg', 'parent', 'ndaughters',
                'start.x', 'start.y', 'start.z', 'end.x', 'end.y', 'end.z']].rename(columns={
                'G4ID': 'G4ID_p',
                'pdg': 'pdg_p',
                'parent': 'parent_p',
                'ndaughters': 'ndaughters_p',
                'start.x': 'start.x_p', 'start.y': 'start.y_p', 'start.z': 'start.z_p',
                'end.x': 'end.x_p', 'end.y': 'end.y_p', 'end.z': 'end.z_p'
            }),
            left_on=['entry', 'parent'],
            right_on=['entry', 'G4ID_p']
        )

        if parents.empty:
            break

        is_k_parent = (parents.pdg_p == k_pdg)

        if is_first_step:
            is_k_parent &= (parents.ndaughters_p <= 2)
            is_first_step = False

        is_primary_k = is_k_parent & (parents.parent_p == 10000000)
        if primary_kaons is not None:
            is_primary_k &= pd.MultiIndex.from_arrays(
                [parents['entry'], parents['G4ID_p']]).isin(primary_kaons)

        if require_contained:
            p_start = parents[['start.x_p', 'start.y_p', 'start.z_p']].rename(columns=lambda x: x.split('_')[0].split('.')[-1])
            p_end = parents[['end.x_p', 'end.y_p', 'end.z_p']].rename(columns=lambda x: x.split('_')[0].split('.')[-1])
            is_primary_k &= (InFV_SBND(p_start) & InFV_SBND(p_end))

        successes = parents[is_primary_k]
        if not successes.empty:
            found = successes[['entry', 'interaction_id', 'daughter_pdg']].copy()
            found['n_k_interactions'] = n_k_interactions
            signal_results.append(found)

        active = parents[is_k_parent & ~is_primary_k].copy()
        if not active.empty:
            if require_contained:
                p_start = active[['start.x_p', 'start.y_p', 'start.z_p']].rename(columns=lambda x: x.split('_')[0].split('.')[-1])
                p_end = active[['end.x_p', 'end.y_p', 'end.z_p']].rename(columns=lambda x: x.split('_')[0].split('.')[-1])
                active = active[InFV_SBND(p_start) & InFV_SBND(p_end)]

            active['G4ID'] = active['G4ID_p']
            active['parent'] = active['parent_p']
            active = active[['entry', 'G4ID', 'parent', 'interaction_id', 'daughter_pdg']]

        # every surviving row has stepped back one more kaon generation
        n_k_interactions += 1

    if not signal_results:
        return nulldf

    res_df = pd.concat(signal_results).drop_duplicates()

    counts = res_df.groupby(['entry', 'interaction_id']).daughter_pdg.nunique()
    unambiguous = counts[counts == 1].index

    final_pdgs = res_df.set_index(['entry', 'interaction_id']).loc[unambiguous]
    # daughter_pdg is unique within each group by the `unambiguous` filter, so
    # 'first' is well defined. n_k_interactions is NOT: an interaction can hold
    # several MIPs of the same type from different kaons, each with its own
    # chain length. Take the shortest -- the least-reinteracted association.
    return final_pdgs.groupby(level=[0, 1]).agg(
        daughter_pdg=('daughter_pdg', 'first'),
        n_k_interactions=('n_k_interactions', 'min'),
    )

# ---------------------------------------------------------------------------
# True kaon bookkeeping
# ---------------------------------------------------------------------------
# Charged kaons only: neutral kaons leave no track, and a K0 appears here as a
# *producer* (charge exchange) rather than as a row of its own.
K_PDGS_TRACKED = (321, -321)

G4_PRIMARY_PARENT = 10000000

# How a kaon came to exist. Drives true_type 5-8.
KORIGIN_UNKNOWN = -1  # parent record missing from the particle list
KORIGIN_PRIMARY = 0   # produced at the neutrino vertex
KORIGIN_PI = 1        # pi+/- -> K
KORIGIN_K0 = 2        # K0 / K0L / K0S from the vertex -> K, i.e. charge exchange
KORIGIN_P = 3         # proton -> K
KORIGIN_OTHER = 4     # anything else: neutron, muon, hyperons, ...

_K0_PDGS = (311, -311, 130, 310)
# Kaons an origin is walked back through: a charged kaon that reinteracts and a
# neutral one that charge-exchanges into it. A pi -> K0 -> K+ chain is therefore
# KORIGIN_PI: the generator-level kaon filter keeps vertex kaons only, and
# true_type 6 is pooled with the filtered sample on that premise.
_K_PDGS_WALKED = K_PDGS_TRACKED + _K0_PDGS
KORIGIN_COUNT_COLS = {
    KORIGIN_PRIMARY: "n_k_primary",
    KORIGIN_PI: "n_k_from_pi",
    KORIGIN_K0: "n_k_from_k0",
    KORIGIN_P: "n_k_from_p",
    KORIGIN_OTHER: "n_k_from_other",
}

TPART_BRANCHES = [
    'rec.true_particles.pdg',
    'rec.true_particles.parent',
    'rec.true_particles.interaction_id',
    'rec.true_particles.G4ID',
    'rec.true_particles.start.x',
    'rec.true_particles.start.y',
    'rec.true_particles.start.z',
    'rec.true_particles.end.x',
    'rec.true_particles.end.y',
    'rec.true_particles.end.z',
    'rec.true_particles.genE',
    'rec.true_particles.endE',
    'rec.true_particles.genp.x',
    'rec.true_particles.genp.y',
    'rec.true_particles.genp.z',
    'rec.true_particles.length',
    'rec.true_particles.contained',
    'rec.true_particles.start_process',
    'rec.true_particles.end_process',
]

# make_true_type_df and make_true_kaon_df both need the true-particle table and
# kaon_config lists both, so it is memoised on the file object exactly as the
# base track frame is. See the note on _base_track_df for why the key is the
# file object rather than id().
_TPART_CACHE = None  # (file_object, tpartdf)


def _true_particles(f):
    """rec.true_particles indexed by (entry, G4ID), memoised on the file."""
    global _TPART_CACHE
    if _TPART_CACHE is not None and _TPART_CACHE[0] is f:
        return _TPART_CACHE[1]
    tpartdf = ph.loadbranches(f["recTree"], TPART_BRANCHES).rec.true_particles
    tpartdf = tpartdf.reset_index().set_index(['entry', 'G4ID'])
    _TPART_CACHE = (f, tpartdf)
    return tpartdf


def clear_true_particles_cache():
    """Drop the cached true-particle table."""
    global _TPART_CACHE
    _TPART_CACHE = None


def _flat_true_particles(tpartdf):
    """Flatten the loadbranches column tuples and lift the index into columns."""
    df = tpartdf.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ['.'.join(n for n in c if n != '') for c in df.columns]
    return df.reset_index()


def _classify_producer(pdg):
    pdg = np.asarray(pdg)
    out = np.full(pdg.shape, KORIGIN_OTHER, dtype=np.int64)
    out[np.abs(pdg) == 211] = KORIGIN_PI
    out[np.isin(pdg, _K0_PDGS)] = KORIGIN_K0
    out[pdg == 2212] = KORIGIN_P
    return out


def _empty_origins():
    return pd.DataFrame(
        {"origin": [], "origin_pdg": [], "n_reinteractions": [], "root_G4ID": []},
        index=pd.MultiIndex.from_arrays([[], []], names=["entry", "G4ID"]),
    ).astype(int)


def resolve_k_origins(tpartdf, max_depth=32):
    """Classify every charged kaon in the event by what ultimately produced it.

    Walks back through K -> K reinteraction chains, so a primary kaon that
    scatters is still classed as primary rather than as "produced by a kaon",
    and through neutral kaons, so KORIGIN_K0 means a K0 from the vertex. A K0
    whose own parent is missing from the particle list keeps KORIGIN_K0: only
    a non-kaon producer found on the walk reclassifies it.

    Returns one row per kaon, keyed by (entry, G4ID):
        origin            KORIGIN_* class
        origin_pdg        pdg of the ultimate non-kaon ancestor, 0 if primary;
                          for KORIGIN_K0, the earliest kaon on the walk
        n_reinteractions  charged-kaon -> kaon steps before the first neutral
                          kaon; 0 marks a production (charge exchange included)
        root_G4ID         G4ID of the chain's first kaon segment (for a primary
                          kaon, the track the generator produced)

    Named n_reinteractions, not n_k_interactions, so that a per-kaon row can be
    joined against true_type_df without a column collision -- true_type_df
    already carries an n_k_interactions for its matched signal chain.

    Unlike k_has_daughter this does NOT require the kaon to decay to anything:
    that function starts from MIP candidates and so can only ever see kaons
    that produced one.
    """
    df = _flat_true_particles(tpartdf)
    kaons = df[df.pdg.isin(K_PDGS_TRACKED)]
    if kaons.empty:
        return _empty_origins()

    lookup = df[['entry', 'G4ID', 'pdg', 'parent']].rename(
        columns={'G4ID': 'pG4', 'pdg': 'ppdg', 'parent': 'pparent'})

    cur = kaons[['entry', 'G4ID', 'parent', 'pdg']].copy()
    cur['k_G4ID'] = cur['G4ID']  # the kaon this row is resolving, fixed as we walk
    cur['via_k0'] = False        # a neutral kaon has been crossed
    cur['nre'] = 0
    found, depth = [], 0

    def _record(rows, origin, origin_pdg):
        r = rows[['entry', 'k_G4ID', 'nre']].rename(
            columns={'nre': 'n_reinteractions'})
        r['origin'] = origin
        r['origin_pdg'] = origin_pdg
        r['root_G4ID'] = rows['G4ID'].to_numpy()
        found.append(r)

    def _record_split(rows, origin):
        """*origin* for rows still on charged kaons, KORIGIN_K0 past a K0."""
        k0 = rows.via_k0.to_numpy(dtype=bool)
        if (~k0).any():
            _record(rows[~k0], origin, 0)
        if k0.any():
            _record(rows[k0], KORIGIN_K0,
                    rows.pdg.to_numpy()[k0].astype(np.int64))

    while not cur.empty and depth < max_depth:
        at_vertex = cur.parent == G4_PRIMARY_PARENT
        if at_vertex.any():
            _record_split(cur[at_vertex], KORIGIN_PRIMARY)
        cur = cur[~at_vertex]
        if cur.empty:
            break

        m = cur.merge(lookup, left_on=['entry', 'parent'],
                      right_on=['entry', 'pG4'], how='left')
        lost = m.ppdg.isna()
        if lost.any():
            _record_split(m[lost], KORIGIN_UNKNOWN)
        m = m[~lost]

        walk = m.ppdg.isin(_K_PDGS_WALKED)
        stop = m[~walk]
        if not stop.empty:
            _record(stop, _classify_producer(stop.ppdg.to_numpy()),
                    stop.ppdg.to_numpy().astype(np.int64))

        m = m[walk]
        charged = m.ppdg.isin(K_PDGS_TRACKED).to_numpy()
        via_k0 = m.via_k0.to_numpy(dtype=bool)
        cur = pd.DataFrame({
            'entry': m.entry.to_numpy(),
            'G4ID': m.pG4.to_numpy(),
            'parent': m.pparent.to_numpy(),
            'pdg': m.ppdg.to_numpy().astype(np.int64),
            'k_G4ID': m.k_G4ID.to_numpy(),
            'via_k0': via_k0 | ~charged,
            'nre': m.nre.to_numpy() + (charged & ~via_k0),
        })
        depth += 1

    if not found:
        return _empty_origins()
    res = pd.concat(found).rename(columns={'k_G4ID': 'G4ID'})
    return res.set_index(['entry', 'G4ID'])[
        ['origin', 'origin_pdg', 'n_reinteractions', 'root_G4ID']].astype(int)


def leading_primary_kaon(tpartdf, ktype: str = 'kplus') -> pd.MultiIndex:
    """(entry, G4ID) of each interaction's leading primary kaon: highest genE at the vertex.

    true_type describes this one kaon -- its momentum, decay and containment -- so an
    interaction with two vertex K+ is labelled by the leading one, and a correctly
    reconstructed decay of the other is not signal. Leading rather than record order,
    because a generator-level calculation can reproduce it.
    """
    df = _flat_true_particles(tpartdf)
    k = df[(df.pdg == KPDG[ktype]) & (df.parent == G4_PRIMARY_PARENT)]
    if k.empty:
        return pd.MultiIndex.from_arrays([[], []], names=['entry', 'G4ID'])
    lead = k.loc[k.groupby(['entry', 'interaction_id'])['genE'].idxmax()]
    return pd.MultiIndex.from_arrays([lead['entry'].to_numpy(), lead['G4ID'].to_numpy()],
                                     names=['entry', 'G4ID'])


def k_origin_counts(tpartdf):
    """Per-interaction counts of kaon PRODUCTIONS by origin class, for true_type 5-8.

    Reinteraction segments are not counted again -- see the filter below.
    """
    cols = list(KORIGIN_COUNT_COLS.values())
    empty = pd.DataFrame(
        {c: [] for c in cols},
        index=pd.MultiIndex.from_arrays([[], []], names=["entry", "interaction_id"]),
    ).astype(int)

    df = _flat_true_particles(tpartdf)
    kaons = df[df.pdg.isin(K_PDGS_TRACKED)][['entry', 'G4ID', 'interaction_id']]
    origins = resolve_k_origins(tpartdf)
    if kaons.empty or origins.empty:
        return empty

    j = kaons.join(origins, on=['entry', 'G4ID'])
    j = j[j.origin.notna()].copy()
    # Count PRODUCTIONS, not track segments. A kaon that reinteracts leaves a
    # second G4 track that is also a kaon; n_reinteractions == 0 marks the first
    # segment after a production point, so filtering on it counts each kaon once
    # however many times it scattered. The per-segment rows are all kept in
    # make_true_kaon_df, which is about tracks rather than productions.
    j = j[j.n_reinteractions == 0]
    if j.empty:
        return empty
    # an unresolvable parent is counted with "other" rather than dropped
    j['origin'] = j['origin'].astype(int).replace(KORIGIN_UNKNOWN, KORIGIN_OTHER)

    counts = j.pivot_table(index=['entry', 'interaction_id'], columns='origin',
                           values='G4ID', aggfunc='count', fill_value=0)
    counts = counts.rename(columns=KORIGIN_COUNT_COLS)
    for c in cols:
        if c not in counts.columns:
            counts[c] = 0
    return counts[cols].astype(int)


def k_decay_mode(df: pd.DataFrame, kaons: pd.DataFrame) -> np.ndarray:
    """DECAY_MODES code per kaon, from the PDGs of its Geant4 decay products.

    The daughters are taken from the *parent links* already in `df` -- the rows
    whose `parent` is this kaon's `G4ID` -- and not from
    `rec.true_particles.daughters`. The explicit list would be the more direct
    source and cannot be used: `loadbranches` refuses it alongside `pdg`
    ("different vector structures in the CAF"), because it is jagged per particle
    where every other branch here is one value per particle. The two agree --
    checked on 113 primary kaons over 60 flatcafs, identical daughter multisets
    in every case -- so nothing is lost but the directness.

    A daughter counts iff `start_process` is Decay. Selecting on PDG instead
    cannot express Ke3: dropping e+ as a delta ray drops the positron that
    identifies the mode, leaving (12, 111) and no entry to match, so mode 5 is
    unreachable and its ~5% of decays fall into DECAY_MODE_UNKNOWN alongside the
    absorptions.
    """
    by_parent = {}
    for e, p, g, start in zip(df['entry'], df['parent'], df['pdg'],
                              df['start_process']):
        if start == G4_PROCESS_DECAY:
            by_parent.setdefault((e, p), []).append(g)

    out = []
    for e, g4 in zip(kaons['entry'], kaons['G4ID']):
        products = sorted(by_parent.get((e, g4), ()))
        out.append(DECAY_MODES.get(tuple(products), DECAY_MODE_UNKNOWN))
    return np.asarray(out, dtype=np.int64)


#: What the CAF writes into a true particle's trajectory when it stored none: the
#: whole record at once -- ``endE``, ``start.*``, ``end.*`` -- and ``length`` 0. It
#: is the only negative value any of those take, so a sign test identifies it
#: exactly; a real kaon's ``endE`` starts at its mass and nothing lands between.
CAF_NO_TRAJECTORY = -9999.

#: Columns that carry it, and therefore must not be arithmetic.
TRAJECTORY_COLUMNS = ('endE', 'start.x', 'start.y', 'start.z',
                      'end.x', 'end.y', 'end.z', 'length')


def _mask_missing_trajectory(kaons: pd.DataFrame) -> pd.DataFrame:
    """NaN the trajectory of a kaon the CAF stored none for.

    11% of kaons over the reference flatcafs, all with the CAF's own
    ``contained == 0``. Left raw, the sentinel becomes a *number* in every derived
    column: ``ke_end`` reads -9999.49 GeV, and since that column exists to say
    whether the kaon stopped, a ``ke_end < 0.05`` cut then admits every one of them
    as stopped -- backwards, and silent. ``length`` reads 0 for a kaon of several
    GeV.

    Containment is unchanged by design rather than by luck: ``InFV`` is False on
    -9999 and on NaN alike, and ``is_fv_contained`` fills NaN to False, so these
    kaons stay uncontained -- now for the right reason. ``genE`` comes from the
    generator and is untouched, so ``E``, ``KE`` and ``P`` remain valid.
    """
    kaons = kaons.copy()
    missing = kaons['endE'] < 0
    if not missing.any():
        return kaons
    for column in TRAJECTORY_COLUMNS:
        if column in kaons.columns:
            kaons.loc[missing, column] = np.nan
    return kaons


def make_true_kaon_df(f: dict) -> pd.DataFrame:
    """One row per true charged kaon, with its provenance and kinematics.

    Indexed (entry, rec.mc.nu..index, ikaon) -- the same leading levels as
    true_type_df plus a per-interaction counter -- so the two join directly:

        kdf.join(ttdf)                       # interaction info onto each kaon
        ttdf.join(kdf.groupby(level=[0,1,2]).size().rename("n_k"))

    Most interactions have no kaon at all, so this table is tiny; keeping it
    separate is what lets an interaction carry several kaons without squeezing
    them into one row of true_type_df.

    Kaons not associated with a neutrino interaction (cosmic-induced) carry
    interaction_id == -1 and are RETAINED here -- they simply never align with
    a true_type_df row, which is the correct behaviour.

    start_process / end_process are raw caf enum codes (see sbnanaobj
    SREnums.h); end_process distinguishes a decay from an inelastic absorption.

    daughter_contained is the FV containment of the MIP named by daughter_pdg,
    which is the acceptance cut true_type folds in silently. To recover the
    per-interaction view:

        ttdf.join(kdf.groupby(level=[0, 1, 2]).daughter_contained.any()
                     .rename("has_contained_mip"))
    """
    tpartdf = _true_particles(f)
    df = _flat_true_particles(tpartdf)
    kaons = df[df.pdg.isin(K_PDGS_TRACKED)].copy()
    if kaons.empty:
        return pd.DataFrame()

    kaons = _mask_missing_trajectory(kaons)
    kaons = kaons.join(resolve_k_origins(tpartdf), on=['entry', 'G4ID'])

    # immediate parent, which may itself be a kaon if this segment came from a
    # reinteraction -- origin_pdg is the ultimate non-kaon ancestor instead
    par = df[['entry', 'G4ID', 'pdg']].rename(
        columns={'G4ID': 'pG4', 'pdg': 'parent_pdg'})
    kaons = kaons.merge(par, left_on=['entry', 'parent'],
                        right_on=['entry', 'pG4'], how='left').drop(columns='pG4')
    kaons['parent_pdg'] = kaons['parent_pdg'].fillna(0).astype(int)

    # charged-MIP daughter, if any. No containment requirement is imposed on
    # which kaons are kept -- the kdf is raw truth and the analysis applies its
    # own cuts -- but the daughter's containment is RECORDED, because that is
    # the cut k_has_daughter applies (require_contained) before it will call a
    # chain signal. Without it, "the kaon never decayed to a MIP" and "it did,
    # but the MIP left the FV" both collapse into true_type 3 and cannot be
    # told apart downstream. On the exclusive-kaon sample the second case is
    # about two thirds of that category, so the distinction is not marginal:
    # it separates a real background from a pure acceptance loss.
    mip_cols = ['entry', 'parent', 'pdg',
                'start.x', 'start.y', 'start.z', 'end.x', 'end.y', 'end.z']
    mips = df[df.pdg.abs().isin((13, 211))][mip_cols].copy()
    mips = mips.rename(columns={'pdg': 'daughter_pdg'})
    mip_start = mips[['start.x', 'start.y', 'start.z']].rename(
        columns=lambda c: c.split('.')[-1])
    mip_end = mips[['end.x', 'end.y', 'end.z']].rename(
        columns=lambda c: c.split('.')[-1])
    mips['daughter_contained'] = (
        InFV_SBND(mip_start) & InFV_SBND(mip_end)).fillna(False)

    # Both aggregations are 'first' over the same groupby, so daughter_contained
    # describes the same MIP that daughter_pdg names, not some other daughter.
    # n_mip_daughters says when that choice was not unique.
    grouped = mips.groupby(['entry', 'parent'])
    first_mip = grouped[['daughter_pdg', 'daughter_contained']].first()
    n_mip = grouped.size().rename('n_mip_daughters')
    kaons = kaons.join(first_mip, on=['entry', 'G4ID']).join(n_mip, on=['entry', 'G4ID'])
    kaons['daughter_pdg'] = kaons['daughter_pdg'].fillna(0).astype(int)
    kaons['daughter_contained'] = kaons['daughter_contained'].fillna(False).astype(bool)
    kaons['n_mip_daughters'] = kaons['n_mip_daughters'].fillna(0).astype(int)

    kaons['decay_mode'] = k_decay_mode(df, kaons)

    # Kinetic energy at the END of the track. E/KE below are from genE, the
    # energy at *production*, which does not say whether the kaon stopped -- and
    # stopping is what makes a Kmu2 muon monochromatic at 258.15 MeV, the
    # sharpest truth handle in the sample. NaN where the CAF stored no
    # trajectory, which _mask_missing_trajectory has already marked: "no end
    # recorded" and "ended at rest" must not be the same value in the one column
    # asked to tell them apart.
    kaons['ke_end'] = kaons['endE'] - KMASS['kplus']

    p = np.sqrt(kaons['genp.x']**2 + kaons['genp.y']**2 + kaons['genp.z']**2)
    kaons['P'] = p
    kaons['KE'] = kaons['genE'] - KMASS['kplus']

    start = kaons[['start.x', 'start.y', 'start.z']].rename(
        columns=lambda c: c.split('.')[-1])
    end = kaons[['end.x', 'end.y', 'end.z']].rename(columns=lambda c: c.split('.')[-1])
    kaons['is_fv_contained'] = (InFV_SBND(start) & InFV_SBND(end)).fillna(False)

    kaons = kaons.rename(columns={
        'start.x': 'start_x', 'start.y': 'start_y', 'start.z': 'start_z',
        'end.x': 'end_x', 'end.y': 'end_y', 'end.z': 'end_z',
        'genp.x': 'px', 'genp.y': 'py', 'genp.z': 'pz',
        'genE': 'E', 'interaction_id': 'rec.mc.nu..index',
    })

    keep = ['pdg', 'G4ID', 'parent', 'parent_pdg', 'origin', 'origin_pdg',
            'n_reinteractions', 'daughter_pdg', 'daughter_contained',
            'n_mip_daughters', 'decay_mode', 'ke_end',
            'E', 'KE', 'P', 'px', 'py', 'pz', 'length',
            'start_x', 'start_y', 'start_z', 'end_x', 'end_y', 'end_z',
            'contained', 'is_fv_contained', 'start_process', 'end_process']
    keep = [c for c in keep if c in kaons.columns]

    kaons = kaons.sort_values(['entry', 'rec.mc.nu..index', 'G4ID'])
    kaons['ikaon'] = kaons.groupby(['entry', 'rec.mc.nu..index']).cumcount()
    out = kaons.set_index(['entry', 'rec.mc.nu..index', 'ikaon'])[keep].sort_index()
    return out


def k_chain_contained(tpartdf, ktype: str = 'kplus',
                      primary_kaons=None) -> pd.Series:
    """Is every segment of the interaction's kaon FV-contained, start and end?

    This is the containment ``k_has_daughter`` actually requires. That function
    walks back along the kaon chain and applies ``InFV_SBND(start) & InFV_SBND(end)``
    to the MIP (line 93), to the primary kaon when it reaches one (line 132), and
    to **every intermediate segment on the way** (lines 140-145). A kaon that
    re-interacts is several G4 tracks, and all of them have to be inside.

    ``make_true_type_df`` used to test something different and looser: the *end
    point only*, of the first primary kaon, off ``rec.mc.nu.prim``. Two
    containment definitions for one object, twenty lines apart, neither
    mentioning the other -- and the looser one decides type 3 against type 4
    while the stricter one decides type 1 against type 3. An interaction could
    therefore be "contained" for the 3/4 split and "not contained" for the 1/3
    one, which is not a distinction anybody intended.

    Segments are grouped by ``resolve_k_origins``' ``KORIGIN_PRIMARY`` class, so
    a kaon produced later in a shower does not drag the flag down. An interaction
    holding two vertex kaons ANDs both, unless *primary_kaons* ((entry, G4ID) of
    vertex kaons, as from leading_primary_kaon) names the one to test.

    Returns a bool Series indexed by (entry, interaction_id). Interactions with
    no charged kaon are absent, and the caller reindexes to False.
    """
    df = _flat_true_particles(tpartdf)
    # This kaon's own charge, not K_PDGS_TRACKED. is_k_contained describes the
    # K+ of the interaction, and an uncontained K- alongside it must not drag the
    # flag down -- that produced exactly one true_type 1 interaction flagged
    # "kaon not contained" in an early version, which is the invariant this
    # function exists to protect.
    kaons = df[df.pdg == KPDG[ktype]]
    if kaons.empty:
        return pd.Series(dtype=bool)

    origins = resolve_k_origins(tpartdf)
    kaons = kaons.join(origins[['origin', 'root_G4ID']], on=['entry', 'G4ID'])
    kaons = kaons[kaons['origin'] == KORIGIN_PRIMARY]
    if primary_kaons is not None:
        kaons = kaons[pd.MultiIndex.from_arrays(
            [kaons['entry'], kaons['root_G4ID']]).isin(primary_kaons)]
    if kaons.empty:
        return pd.Series(dtype=bool)

    start = kaons[['start.x', 'start.y', 'start.z']].rename(
        columns=lambda c: c.split('.')[-1])
    end = kaons[['end.x', 'end.y', 'end.z']].rename(
        columns=lambda c: c.split('.')[-1])
    contained = (InFV_SBND(start) & InFV_SBND(end)).fillna(False)
    return contained.groupby(
        [kaons['entry'], kaons['interaction_id']]).all()


def make_true_type_df(f) -> pd.DataFrame:
    """
    Creates a minimal dataframe with exactly 1 row per true neutrino interaction.
    """
    # 1. Load basic neutrino info
    #
    # NOTE the invariant mass branch is `w`, LOWERCASE, unlike every other
    # kinematic on this object -- there is no `rec.mc.nu.W`, and a grep for the
    # obvious spelling concludes the quantity is absent when it is not.
    nu_branches = ['rec.mc.nu.E', 'rec.mc.nu.iscc', 'rec.mc.nu.genie_mode',
                   'rec.mc.nu.position.x', 'rec.mc.nu.position.y', 'rec.mc.nu.position.z',
                   'rec.mc.nu.w', 'rec.mc.nu.Q2', 'rec.mc.nu.genie_inttype',
                   'rec.mc.nu.targetPDG']
    mcdf = ph.loadbranches(f["recTree"], nu_branches).rec.mc.nu

    is_cc = mcdf['iscc'] == 1
    true_E_nu = mcdf['E']
    is_true_fv = InFV_SBND(mcdf['position'])

    # 2. Load primary info (specifically for K+)
    prim_branches = [
        'rec.mc.nu.prim.pdg', 'rec.mc.nu.prim.genE',
        'rec.mc.nu.prim.end.x', 'rec.mc.nu.prim.end.y', 'rec.mc.nu.prim.end.z',
        'rec.mc.nu.prim.genp.x', 'rec.mc.nu.prim.genp.y', 'rec.mc.nu.prim.genp.z',
    ]
    mcprimdf = ph.loadbranches(f["recTree"], prim_branches).rec.mc.nu.prim

    kplus_mask = (mcprimdf.pdg == KPDG['kplus'])
    kplus_df = mcprimdf[kplus_mask].copy()

    # The leading K+ (highest energy), the kaon k_has_daughter and k_chain_contained
    # are restricted to below via leading_primary_kaon.
    true_E_kaon = kplus_df.groupby(level=[0, 1])['genE'].max()
    true_P_kaon = np.sqrt(np.maximum(0, true_E_kaon**2 - KMASS['kplus']**2)).fillna(0)

    # The containment k_has_daughter requires -- every segment of the kaon,
    # start and end -- rather than the end point of the first one. See
    # k_chain_contained for why the two used to differ and what that cost.
    lead_k = leading_primary_kaon(_true_particles(f), 'kplus')
    is_k_contained = k_chain_contained(_true_particles(f), primary_kaons=lead_k)
    is_k_contained = is_k_contained.reindex(mcdf.index).fillna(False).astype(bool)

    # 3. Daughter association (hierarchy traversal)
    tpartdf = _true_particles(f)

    k_info = k_has_daughter(tpartdf, 'kplus', require_contained=True, primary_kaons=lead_k)
    k_counts = k_origin_counts(tpartdf)

    # 4. Consolidate into our minimal dataframe
    res = pd.DataFrame(index=mcdf.index)
    res['is_cc'] = is_cc.fillna(False).astype(bool)
    res['is_true_fv'] = is_true_fv.fillna(False).astype(bool)
    res['true_E_nu'] = true_E_nu

    # The true vertex itself, not only the FV decision made from it: a secondary
    # kaon's displacement from the interaction, and how far outside the FV a
    # true_type 99 vertex sat, both need the position. float32 is the CAF's own
    # storage class.
    for _c in 'xyz':
        res[f'true_vtx_{_c}'] = mcdf['position'][_c].astype('float32')

    # GENIE interaction mode, as the raw genie::EScatteringType integer
    # (0 QE, 1 RES, 2 DIS, 3 COH, 10 MEC, ...). Deliberately not mapped to
    # labels here: the mapping is a presentation choice, and a value this
    # code does not recognise has to stay visible rather than fall into an
    # "other" bucket. -1 means the interaction carries no mode at all, which
    # is not the same as mode 0.
    res['genie_mode'] = mcdf['genie_mode'].fillna(-1).astype(int)

    # Interaction kinematics, as GENIE recorded them. float32 because that is
    # the CAF's own storage class and nothing here needs more.
    # Left UNFILLED, like true_E_nu above: an interaction with no GENIE record
    # has no W, and NaN says so where a sentinel would have to be excluded by
    # hand at every use.
    res['true_W'] = mcdf['w'].astype('float32')
    res['true_Q2'] = mcdf['Q2'].astype('float32')

    # The two integer kinematics, filled like genie_mode because an integer
    # column cannot hold NaN.
    #
    # target_pdg is int32 and MUST BE: a PDG nuclear code runs to ~1e9
    # (1000180400 is argon-40), so int16 overflows silently and the column
    # comes back as plausible small numbers. The CAF stores it as >i4.
    res['genie_inttype'] = mcdf['genie_inttype'].fillna(-1).astype('int32')
    res['target_pdg'] = mcdf['targetPDG'].fillna(-1).astype('int32')

    # Final-state multiplicities above threshold, one column per species.
    # n_kplus supersedes the old standalone 'nkplus'.
    for _name, (_pdg, _mass, _ke_cut) in PRIM_SPECIES.items():
        _sel = (mcprimdf.pdg == _pdg) & ((mcprimdf.genE - _mass) > _ke_cut)
        res[_name] = _sel.groupby(level=[0, 1]).sum().fillna(0).astype(int)

    res['true_E_kaon'] = true_E_kaon
    res['true_E_kaon'] = res['true_E_kaon'].fillna(0)

    res['true_P_kaon'] = true_P_kaon
    res['true_P_kaon'] = res['true_P_kaon'].fillna(0)

    res['is_k_contained'] = is_k_contained
    res['is_k_contained'] = res['is_k_contained'].fillna(False).astype(bool)

    res['k_daughter_pdg'] = k_info['daughter_pdg']

    # Number of hadronic interactions the matched kaon underwent. -1 means no
    # kaon -> MIP chain was matched at all, which is not the same as 0.
    res['n_k_interactions'] = k_info['n_k_interactions']
    res['n_k_interactions'] = res['n_k_interactions'].fillna(-1).astype(int)

    # How many kaons this interaction has, split by what produced them. Counted
    # over every kaon in the event, whether or not it decayed -- see
    # resolve_k_origins. Full per-kaon detail lives in make_true_kaon_df.
    for _col in KORIGIN_COUNT_COLS.values():
        res[_col] = k_counts[_col] if _col in k_counts.columns else 0
        res[_col] = res[_col].fillna(0).astype(int)

    # Available energy without the kaon (true_eavail). An interaction with no primaries has 0.
    _eav = true_eavail(mcprimdf).reindex(res.index).fillna(0.0)
    for _col in EAVAIL_COLS:
        res[_col] = _eav[_col]

    # 5. Compute 'true_type'
    #     1  K+ -> mu+          (signal)
    #     2  K+ -> pi+          (signal)
    #     3  other contained K+
    #     4  uncontained K+
    #     5  secondary K from a pion       )
    #     6  secondary K from a vertex K0  )  no K+ at the vertex, but one was
    #     7  secondary K from a proton     )  produced later in the shower
    #     8  secondary K from anything else)
    #    98  no K+ in FV
    #    99  neutrino vertex out of FV
    true_type = pd.Series(np.nan, index=res.index)

    true_type[~res['is_true_fv']] = 99
    true_type[res['is_true_fv'] & (res['n_kplus'] < 1)] = 98

    # Secondary kaons carve out of 98: no primary K+ at the vertex, but a kaon
    # was produced later in a hadronic interaction. Such a kaon decaying to a
    # MIP reconstructs like signal, so it is a background whose rate carries the
    # pi -> K (and p -> K) production uncertainty.
    #
    # Assigned in reverse precedence so pi wins over K0 over p over other when
    # an interaction holds several; the n_k_from_* counts are kept as columns so
    # an analysis can be finer than this single label.
    no_prim_k = res['is_true_fv'] & (res['n_kplus'] < 1)
    true_type[no_prim_k & (res['n_k_from_other'] > 0)] = 8
    true_type[no_prim_k & (res['n_k_from_p'] > 0)] = 7
    true_type[no_prim_k & (res['n_k_from_k0'] > 0)] = 6
    true_type[no_prim_k & (res['n_k_from_pi'] > 0)] = 5

    is_k_fv = res['is_true_fv'] & (res['n_kplus'] > 0)
    true_type[is_k_fv & (res['k_daughter_pdg'] == -13)] = 1
    true_type[is_k_fv & (res['k_daughter_pdg'] == 211)] = 2
    true_type[is_k_fv & res['is_k_contained'] & true_type.isna()] = 3
    true_type[is_k_fv & ~res['is_k_contained'] & true_type.isna()] = 4

    res['true_type'] = true_type.astype(int)

    # is_true_fv was previously computed and then dropped; it is needed to
    # reconstruct the true_type decision downstream.
    keep_cols = (['true_type', 'is_cc', 'genie_mode', 'is_true_fv', 'is_k_contained',
                  'true_E_nu', 'true_E_kaon', 'true_P_kaon', 'n_k_interactions',
                  'true_W', 'true_Q2', 'genie_inttype', 'target_pdg',
                  'true_vtx_x', 'true_vtx_y', 'true_vtx_z']
                 + list(KORIGIN_COUNT_COLS.values())
                 + list(PRIM_SPECIES)
                 + list(EAVAIL_COLS))
    # Small enumerations and counters: true_type is 1-99, the rest are far below 32767.
    narrow = {'true_type': 'int8', 'genie_mode': 'int16', 'n_k_interactions': 'int16',
              **{c: 'int16' for c in [*KORIGIN_COUNT_COLS.values(), *PRIM_SPECIES]},
              **{c: 'float32' for c in EAVAIL_COLS}}
    return res[keep_cols].astype(narrow)




# --- file provenance --------------------------------------------------------
# Which flatcaf a selected slice came from, so an event can be traced back to
# its input and its hits re-read for a dE/dx profile.
#
# The join key already exists. pyanalib.ntuple_glob tags every df it builds with
# __ntuple, the position of the file in that job's input list, and that level is
# on every row of every table. What has never existed is the right-hand side of
# the join: nothing in a product records which file a given __ntuple was. It
# cannot be reconstructed either -- run_df_maker.run_grid deals the input list
# round-robin across jobs (flistForEachJob[i_line % ngrid]) and each job
# renumbers from zero, so recovering it needs ngrid, the list, and which files
# failed, none of which the product carries.
#
# Almost a maker rather than a loader change: _execute_load hands each entry in a
# config's DFS the open uproot file, and uproot's ReadOnlyDirectory carries
# file_path, so the file's own name is reachable from in here.
#
# One loader line is needed, though, and the first version of this patch was wrong
# to claim otherwise. _execute_load does not call every maker on every file: one
# with no recTree, or TotalEvents == 0, skips the whole DFS list, so make_file_df
# never ran on it and the label it consumed got no row -- 621 of 14,821 flatcafs
# (4.2%) on the first patched production. See loader_all_files.patch.

#: ``n_entry`` when the count could not be read.  Not 0, which is a legitimate
#: answer for a file holding no events.
UNKNOWN_N_ENTRY = -1


def make_file_df(f) -> pd.DataFrame:
    """One row identifying the flatcaf this ntuple was built from.

    Indexed on ``entry`` like ``make_histpotdf``, the other per-file table, so
    the loader's ``__ntuple`` tagging leaves it with the ``(__ntuple, entry)``
    index every other single-valued table has.

    The name itself is deliberately NOT a column.  PyTables cannot map a Python
    object column, or a numpy bytes column, to a C type in ``format="fixed"``,
    which is what ``run_df_maker.run_pool`` writes with -- so it pickles the
    block, and the pickled node costs ~1.09 MB however few rows it holds.
    Measured against a 1.055 MB ``dfs/kex`` product: +23 kB for the key alone,
    +30 kB with ``n_entry``, +1089 kB with the name, i.e. the name would roughly
    double the product.  ``file_key`` is a pure function of the basename, so the
    names come back by hashing the input list, which is version-controlled in
    ``lists/``.  If a name ever fails to resolve, the key simply misses, which is
    visible rather than wrong.

    ``n_entry`` is the one fact here that becomes unrecoverable once a flatcaf is
    deleted from dCache, and it is what makes a partial read detectable; it costs
    ~7 kB per product.  Drop it if that is not worth it.

    Runs on every input file, including one with no recTree or no events, via the
    ``runs_without_rectree`` flag set below.  ``n_entry`` then separates the cases:
    ``-1`` no recTree, ``0`` a recTree holding nothing, ``N`` a normal file -- so an
    absence from the export means "the loader never got this file" rather than
    pooling that with "the file was empty".

    Never returns None: ``run_pool`` zips ``NAMES`` against the maker results in
    reverse, and a None return is dropped from that list rather than held as a
    gap, which would silently shift every table's name.

    Every row also carries the product stamp -- ``kaon_format``, ``producer_commit``,
    ``producer_dirty`` -- recording what processed each input file.  Provenance only;
    see ``stamp``.

    Must stay LAST in the config's DFS.  The reverse zip means the makers that run
    without a recTree have to be a suffix of DFS for the names to line up;
    _file_level_dfs raises if they are not.
    """
    name = ""
    path = getattr(f, "file_path", None)
    if path:
        # Verbatim, not normalised. In grid mode -- how the production runs --
        # run_grid xrdcp's each file into the job's cwd and passes bare
        # basenames, so file_path IS the basename; in pool mode it is an xroot
        # URL or a /pnfs path, and basename handles both. Two loader paths do
        # rename the file first (the streaming-timeout failover to
        # {uuid4()}_{basename}, and PREPROCESS to temp{i}_{uuid4()}...), but
        # failover needs a network read, which grid mode does not do, and no
        # kaon config sets PREPROCESS.
        name = os.path.basename(str(path))

    n_entry = UNKNOWN_N_ENTRY
    try:
        if f is not None and "recTree" in f:
            n_entry = int(f["recTree"].num_entries)
    except Exception:
        pass

    df = pd.DataFrame(
        {
            "file_key": pd.Series([file_key(name)], dtype="uint64"),
            "n_entry": pd.Series([n_entry], dtype="int64"),
            **{k: pd.Series([v]) for k, v in stamp_columns().items()},
        }
    )
    df.index.name = "entry"
    return df


#: Run this maker even when the file has no usable recTree -- see _file_level_dfs
#: in pyanalib/ntuple_glob.py.  It is the only maker here that does not read
#: recTree, and the only one whose value is in existing for files that hold nothing.
make_file_df.runs_without_rectree = True


def make_slice_df(f: dict) -> pd.DataFrame:
    """
    Extracts a lightweight dataframe containing exactly 1 row per slice.
    Used downstream to keep track of the 100% pre-cut denominator for efficiency
    and applying basic slice-level pre-cuts. Systematic weights are merged in.
    """
    branches_to_load = [
        'rec.slc.nu_score',
        'rec.slc.is_clear_cosmic',
        'rec.slc.barycenterFM.score',
        # The matched flash's total PE and time, and the slice's total charge: what a light
        # cut (e.g. PE > 1500) and in-time cosmic studies read. -9999 without a match, as
        # the score is. Exported rather than applied: 3 floats on the smallest table.
        'rec.slc.barycenterFM.flashPEs',
        'rec.slc.barycenterFM.flashTime',
        'rec.slc.barycenterFM.chargeTotal',
        'rec.slc.tmatch.index',
        # The reconstructed slice vertex. The v2 writer applied
        # InFV_SBND(slc.vertex) as a production pre-cut, so kaonana's
        # cutflow inherited it and the pair BDT was trained downstream of it --
        # but it is in no cut sequence and in none of the new products, so the
        # port has been running without it. Exported rather than applied, per
        # the analysis-time-filtering policy: 3 floats on the smallest table.
        'rec.slc.vertex.x',
        'rec.slc.vertex.y',
        'rec.slc.vertex.z',
    ]

    # Load slice branches
    slc_df = ph.loadbranches(f["recTree"], branches_to_load).rec.slc

    # Simplify the column names from the deeply nested cafpyana tuples
    if isinstance(slc_df.columns, pd.MultiIndex):
        slc_df.columns = ["_".join([str(c) for c in col if c]).strip() for col in slc_df.columns.values]

    # PRE-CUT: Only keep slices that are not clear cosmics
    slc_df = slc_df[slc_df.is_clear_cosmic == 0]

    return slc_df

#: Multisim universes kept per knob.  Already low -- 49 multisim knobs at 100
#: universes are 4,900 of the table's 5,465 columns, and a multisim covariance
#: converges as 1/sqrt(N), so going below this trades a real input for bytes.
MULTISIM_NUNIV = 100


#: The knob bases format 5 keeps, per table: what kaonana's definitions read, plus the excluded
#: knobs and the multisigma duplicates a definition may switch to (kaonana
#: ``scripts/production/syst_keep_list.py``, 4,261 of 5,465 columns). A column is kept when it
#: starts with ``<base>_``. A knob outside these is not written, so a definition that adds one
#: needs a syst respin.
SYST_GROUPS = {'syst_genie': ('GENIEReWeight_SBN_v1_multisigma_AhtBY',
                'GENIEReWeight_SBN_v1_multisigma_BhtBY',
                'GENIEReWeight_SBN_v1_multisigma_CV1uBY',
                'GENIEReWeight_SBN_v1_multisigma_CV2uBY',
                'GENIEReWeight_SBN_v1_multisigma_CoulombCCQE',
                'GENIEReWeight_SBN_v1_multisigma_EtaNCEL',
                'GENIEReWeight_SBN_v1_multisigma_FrAbs_N',
                'GENIEReWeight_SBN_v1_multisigma_FrAbs_pi',
                'GENIEReWeight_SBN_v1_multisigma_FrCEx_N',
                'GENIEReWeight_SBN_v1_multisigma_FrCEx_pi',
                'GENIEReWeight_SBN_v1_multisigma_FrInel_N',
                'GENIEReWeight_SBN_v1_multisigma_FrInel_pi',
                'GENIEReWeight_SBN_v1_multisigma_FrPiProd_N',
                'GENIEReWeight_SBN_v1_multisigma_FrPiProd_pi',
                'GENIEReWeight_SBN_v1_multisigma_MFP_N',
                'GENIEReWeight_SBN_v1_multisigma_MFP_pi',
                'GENIEReWeight_SBN_v1_multisigma_MaCCRES',
                'GENIEReWeight_SBN_v1_multisigma_MaNCEL',
                'GENIEReWeight_SBN_v1_multisigma_MaNCRES',
                'GENIEReWeight_SBN_v1_multisigma_MvCCRES',
                'GENIEReWeight_SBN_v1_multisigma_MvNCRES',
                'GENIEReWeight_SBN_v1_multisigma_NonRESBGvbarnCC1pi',
                'GENIEReWeight_SBN_v1_multisigma_NonRESBGvbarnCC2pi',
                'GENIEReWeight_SBN_v1_multisigma_NonRESBGvbarnNC1pi',
                'GENIEReWeight_SBN_v1_multisigma_NonRESBGvbarnNC2pi',
                'GENIEReWeight_SBN_v1_multisigma_NonRESBGvbarpCC1pi',
                'GENIEReWeight_SBN_v1_multisigma_NonRESBGvbarpCC2pi',
                'GENIEReWeight_SBN_v1_multisigma_NonRESBGvbarpNC1pi',
                'GENIEReWeight_SBN_v1_multisigma_NonRESBGvbarpNC2pi',
                'GENIEReWeight_SBN_v1_multisigma_NonRESBGvnCC1pi',
                'GENIEReWeight_SBN_v1_multisigma_NonRESBGvnCC2pi',
                'GENIEReWeight_SBN_v1_multisigma_NonRESBGvnNC1pi',
                'GENIEReWeight_SBN_v1_multisigma_NonRESBGvnNC2pi',
                'GENIEReWeight_SBN_v1_multisigma_NonRESBGvpCC1pi',
                'GENIEReWeight_SBN_v1_multisigma_NonRESBGvpCC2pi',
                'GENIEReWeight_SBN_v1_multisigma_NonRESBGvpNC1pi',
                'GENIEReWeight_SBN_v1_multisigma_NonRESBGvpNC2pi',
                'GENIEReWeight_SBN_v1_multisigma_NormCCCOH',
                'GENIEReWeight_SBN_v1_multisigma_NormCCMEC',
                'GENIEReWeight_SBN_v1_multisigma_NormNCCOH',
                'GENIEReWeight_SBN_v1_multisigma_NormNCMEC',
                'GENIEReWeight_SBN_v1_multisigma_RDecBR1eta',
                'GENIEReWeight_SBN_v1_multisigma_RDecBR1gamma',
                'GENIEReWeight_SBN_v1_multisigma_RPA_CCQE',
                'GENIEReWeight_SBN_v1_multisigma_ZExpA1CCQE',
                'GENIEReWeight_SBN_v1_multisigma_ZExpA2CCQE',
                'GENIEReWeight_SBN_v1_multisigma_ZExpA3CCQE',
                'GENIEReWeight_SBN_v1_multisigma_ZExpA4CCQE',
                'GENIEReWeight_SBN_v1_multisim_NonRESBGvbarnCC1pi',
                'GENIEReWeight_SBN_v1_multisim_NonRESBGvbarnCC2pi',
                'GENIEReWeight_SBN_v1_multisim_NonRESBGvbarnNC1pi',
                'GENIEReWeight_SBN_v1_multisim_NonRESBGvbarnNC2pi',
                'GENIEReWeight_SBN_v1_multisim_NonRESBGvbarpCC1pi',
                'GENIEReWeight_SBN_v1_multisim_NonRESBGvbarpCC2pi',
                'GENIEReWeight_SBN_v1_multisim_NonRESBGvbarpNC1pi',
                'GENIEReWeight_SBN_v1_multisim_NonRESBGvbarpNC2pi',
                'GENIEReWeight_SBN_v1_multisim_NonRESBGvnCC1pi',
                'GENIEReWeight_SBN_v1_multisim_NonRESBGvnCC2pi',
                'GENIEReWeight_SBN_v1_multisim_NonRESBGvnNC1pi',
                'GENIEReWeight_SBN_v1_multisim_NonRESBGvnNC2pi',
                'GENIEReWeight_SBN_v1_multisim_NonRESBGvpCC1pi',
                'GENIEReWeight_SBN_v1_multisim_NonRESBGvpCC2pi',
                'GENIEReWeight_SBN_v1_multisim_NonRESBGvpNC1pi',
                'GENIEReWeight_SBN_v1_multisim_NonRESBGvpNC2pi',
                'GENIEReWeight_SBN_v1_multisim_RDecBR1eta',
                'GENIEReWeight_SBN_v1_multisim_RDecBR1gamma'),
 'syst_flux': ('expskin_Flux',
               'horncurrent_Flux',
               'kminus_Flux',
               'kplus_Flux',
               'kzero_Flux',
               'nucleoninexsec_Flux',
               'nucleonqexsec_Flux',
               'nucleontotxsec_Flux',
               'piminus_Flux',
               'pioninexsec_Flux',
               'pionqexsec_Flux',
               'piontotxsec_Flux',
               'piplus_Flux'),
 'syst_g4': ('reinteractions_kminus_Geant4',
             'reinteractions_kplus_Geant4',
             'reinteractions_neutron_Geant4',
             'reinteractions_piminus_Geant4',
             'reinteractions_piplus_Geant4',
             'reinteractions_proton_Geant4'),
 'syst_misc': ('MINERvAE2p2h_SBN_v1_E2p2h_A_nu',
               'MINERvAE2p2h_SBN_v1_E2p2h_A_nubar',
               'MINERvAE2p2h_SBN_v1_E2p2h_B_nu',
               'MINERvAE2p2h_SBN_v1_E2p2h_B_nubar',
               'MINERvAq0q3Weighting_SBN_v1_Mnv2p2hGaussEnhancement',
               'MiscInteractionSysts_SBN_v1_C12ToAr40_2p2hScaling_nu',
               'MiscInteractionSysts_SBN_v1_C12ToAr40_2p2hScaling_nubar',
               'MiscInteractionSysts_SBN_v1_SPPLowQ2Suppression',
               'MiscInteractionSysts_SBN_v1_nuenuebar_xsec_ratio',
               'MiscInteractionSysts_SBN_v1_nuenumu_xsec_ratio',
               'NOvAStyleNonResPionNorm_SBN_v1_NR_nu_n_CC_2Pi',
               'NOvAStyleNonResPionNorm_SBN_v1_NR_nu_n_CC_3Pi',
               'NOvAStyleNonResPionNorm_SBN_v1_NR_nu_n_NC_1Pi',
               'NOvAStyleNonResPionNorm_SBN_v1_NR_nu_n_NC_2Pi',
               'NOvAStyleNonResPionNorm_SBN_v1_NR_nu_n_NC_3Pi',
               'NOvAStyleNonResPionNorm_SBN_v1_NR_nu_np_CC_1Pi',
               'NOvAStyleNonResPionNorm_SBN_v1_NR_nu_p_CC_2Pi',
               'NOvAStyleNonResPionNorm_SBN_v1_NR_nu_p_CC_3Pi',
               'NOvAStyleNonResPionNorm_SBN_v1_NR_nu_p_NC_1Pi',
               'NOvAStyleNonResPionNorm_SBN_v1_NR_nu_p_NC_2Pi',
               'NOvAStyleNonResPionNorm_SBN_v1_NR_nu_p_NC_3Pi',
               'NOvAStyleNonResPionNorm_SBN_v1_NR_nubar_n_CC_1Pi',
               'NOvAStyleNonResPionNorm_SBN_v1_NR_nubar_n_CC_2Pi',
               'NOvAStyleNonResPionNorm_SBN_v1_NR_nubar_n_CC_3Pi',
               'NOvAStyleNonResPionNorm_SBN_v1_NR_nubar_n_NC_1Pi',
               'NOvAStyleNonResPionNorm_SBN_v1_NR_nubar_n_NC_2Pi',
               'NOvAStyleNonResPionNorm_SBN_v1_NR_nubar_n_NC_3Pi',
               'NOvAStyleNonResPionNorm_SBN_v1_NR_nubar_p_CC_1Pi',
               'NOvAStyleNonResPionNorm_SBN_v1_NR_nubar_p_CC_2Pi',
               'NOvAStyleNonResPionNorm_SBN_v1_NR_nubar_p_CC_3Pi',
               'NOvAStyleNonResPionNorm_SBN_v1_NR_nubar_p_NC_1Pi',
               'NOvAStyleNonResPionNorm_SBN_v1_NR_nubar_p_NC_2Pi',
               'NOvAStyleNonResPionNorm_SBN_v1_NR_nubar_p_NC_3Pi')}

#: One file's preselected, flattened syst table, cached on the recTree as `_HIT_CACHE` is, so the
#: four group makers below decode the weights once.
_SYST_CACHE = {"recTree": None, "systs": None}


def _syst_rows(f) -> pd.DataFrame:
    """Every kept knob column, on the neutrinos the preselection keeps (see `kept_slices`).

    Indexed ``(entry, rec.mc.nu..index)`` -- the same leading levels as
    ``make_true_type_df`` -- so it joins to truth directly and needs nothing from
    reconstruction.

    Why per interaction, and not per slice
    --------------------------------------
    A reweight is a property of the interaction: GENIE and flux weights are
    functions of the true final state and the parent hadron, and no part of
    reconstruction enters them.  The previous version mapped them onto slices
    through ``rec.slc.tmatch.index``, which had three costs:

    * **Duplication.**  Two slices matching one interaction stored two identical
      copies of 5,465 floats, and the count scales with the slice gate rather
      than with the physics.
    * **Coupling.**  The table could not be produced without the reco matching,
      so it had to be rebuilt whenever reconstruction changed even though not one
      weight moved.  Kept separate, it is written once and reused across every
      reprocessing.
    * **A decision taken silently.**  Unmatched slices were reindexed to weight
      **1.0**, which asserts "nominal" for an object that has no interaction
      behind it at all.  With low matching efficiency that is a physics choice
      buried in a df maker.  Per interaction there is nothing to assert: a slice
      that matched nothing simply has no partner, and how to treat it belongs to
      the analysis, where it can be counted.

    Consumers join on the interaction, which is what
    ``kaonana.analysis.selection.attach_true_type`` already does for
    ``true_type``.
    """
    tree = f["recTree"]
    if _SYST_CACHE["recTree"] is tree:
        return _SYST_CACHE["systs"]
    systs = getsyst.get_all_syst_df(f, multisim_nuniv=MULTISIM_NUNIV)
    if systs is None or systs.empty:
        systs = pd.DataFrame(index=_empty_index("entry", "rec.mc.nu..index"))
    else:
        if isinstance(systs.columns, pd.MultiIndex):
            systs.columns = ["_".join([str(c) for c in col if c]).strip()
                             for col in systs.columns.values]
        # get_all_syst_df indexes (entry, inu); rename to the products' MC convention
        # so the table lines up with true_type and true_kaon without a translation.
        systs.index.names = ["entry", "rec.mc.nu..index"]
        bases = tuple(f"{b}_" for group in SYST_GROUPS.values() for b in group)
        systs = systs[[c for c in systs.columns if c.startswith(bases)]]

        position = ph.loadbranches(tree, [f"rec.mc.nu.position.{c}" for c in "xyz"]).rec.mc.nu
        true_fv = InFV_SBND(position["position"]).fillna(False)
        true_fv = true_fv.reindex(systs.index, fill_value=False).to_numpy()
        kept = kept_slices(f)
        matched = kept[kept["tmatch_idx"] >= 0]
        matched = pd.MultiIndex.from_arrays(
            [matched.index.get_level_values("entry"), matched["tmatch_idx"].astype(int)])
        tp = _flat_true_particles(_true_particles(f))
        tp = tp[(tp["pdg"] == KPDG["kplus"]) & (tp["interaction_id"] >= 0)]
        kaon = pd.MultiIndex.from_arrays([tp["entry"], tp["interaction_id"].astype(int)])
        systs = systs[true_fv | systs.index.isin(matched) | systs.index.isin(kaon)].sort_index()
    _SYST_CACHE["recTree"], _SYST_CACHE["systs"] = tree, systs
    return systs


def _syst_group_df(f, table: str) -> pd.DataFrame:
    systs = _syst_rows(f)
    bases = tuple(f"{b}_" for b in SYST_GROUPS[table])
    return systs[[c for c in systs.columns if c.startswith(bases)]]


def make_syst_genie_df(f):
    """The GENIE knobs of `SYST_GROUPS`. For a config's ``DFS``."""
    return _syst_group_df(f, "syst_genie")


def make_syst_flux_df(f):
    """The flux knobs of `SYST_GROUPS`. For a config's ``DFS``."""
    return _syst_group_df(f, "syst_flux")


def make_syst_g4_df(f):
    """The Geant4 reinteraction knobs of `SYST_GROUPS`. For a config's ``DFS``."""
    return _syst_group_df(f, "syst_g4")


def make_syst_misc_df(f):
    """The misc SBN interaction knobs of `SYST_GROUPS`. For a config's ``DFS``."""
    return _syst_group_df(f, "syst_misc")


def _empty_index(*names) -> pd.MultiIndex:
    """A zero-row integer MultiIndex. Built from empty lists, the levels are object dtype, which
    format="fixed" pickles at ~1 MB a block."""
    return pd.MultiIndex.from_arrays([np.array([], dtype=np.int64)] * len(names), names=names)


#: Per-spill beam-quality fields kept beside the toroids in ``beam``: enough to apply a spill
#: quality cut to the POT and to tie each spill to the event it was recorded with.
BEAM_QUALITY = {"event": np.uint32, "spill_time_sec": np.uint32, "spill_time_nsec": np.uint32,
                "THCURR": np.float32, "FOM": np.float32}

#: ``rec.hdr.spillbnbinfo.event`` of a record with no triggering BNB spill (MC, EXT).
NO_SPILL = np.uint32(4294967295)

#: The triggering spill's record (``rec.hdr.spillbnbinfo``), one per data event. The device
#: offsets are constants and the multiwire profiles are arrays, so neither is kept.
TRIGGER_SPILL = {
    "event": np.uint32, "spill_time_sec": np.uint32, "spill_time_nsec": np.uint32,
    "TOR860": np.float32, "TOR875": np.float32, "THCURR": np.float32, "FOM": np.float32,
    "BTJT2": np.float32, "LM875A": np.float32, "LM875B": np.float32, "LM875C": np.float32,
    "HP873": np.float32, "VP873": np.float32, "HP875": np.float32, "VP875": np.float32,
    "HPTG1": np.float32, "VPTG1": np.float32, "HPTG2": np.float32, "VPTG2": np.float32,
}


def _flat_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame.columns = [c if isinstance(c, str) else next(n for n in c if n) for c in frame.columns]
    return frame


def _empty_frame(dtypes: dict, *levels) -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series(dtype=dt) for name, dt in dtypes.items()},
                        index=_empty_index(*levels))


def make_beam_df(f) -> pd.DataFrame:
    """One row per BNB spill: the toroid POT, TOR860 and TOR875, from ``make_potdf_bnb``, and the
    spill's quality fields (`BEAM_QUALITY`): the event it was recorded with (``event``, equal to
    that event's ``hdr.evt``), its time, the horn current and the beam figure of merit. Also the
    SBN-doc-49735 beam-quality result (`beam_fom.FIELDS`): ``FOM_best`` (NaN without a FOM; cut
    0.98 < FOM_best <= 1), ``fom_source``, ``fom_status`` and ``tor_used`` (sum it for POT).

    Data only; MC and EXT carry no spills and give an empty table. Indexed ``(entry, spill)``.
    The CAF puts a subrun's spills on its first event, so ``entry`` is that event and ``event``
    is the trigger each spill belongs to. ``hdr.pot`` is the subrun's TOR875 sum and
    ``hdr.nbnbinfo`` / ``hdr.noffbeambnb`` are the spill counts (kaonana unblinding B4).
    """
    beam = make_potdf_bnb(f)
    if beam.empty:
        return _empty_frame({"TOR860": "float64", "TOR875": "float64", **BEAM_QUALITY,
                             **beam_fom.FIELDS}, "entry", "spill")
    beam = _flat_columns(beam).rename_axis(["entry", "spill"])
    quality = _flat_columns(ph.loadbranches(
        f["recTree"], [f"rec.hdr.bnbinfo.{name}" for name in BEAM_QUALITY]).rec.hdr.bnbinfo)
    quality = quality.rename_axis(["entry", "spill"]).astype(BEAM_QUALITY)
    return beam_fom.attach(beam.join(quality), beam_fom.spill_quality(f)[0])


def make_trigger_spill_df(f) -> pd.DataFrame:
    """The triggering BNB spill of each data event (`TRIGGER_SPILL`), indexed ``entry`` like
    ``hdr``: its toroids, horn current, figure of merit, beam positions, loss monitors and time,
    and the same spill's beam-quality result in ``beam`` (`beam_fom.FIELDS`).

    Beam-on data only: simulation and EXT fill ``rec.hdr.spillbnbinfo`` with NaN and max-int
    sentinels, so both give an empty table. EXT is told apart by no record of the file having a
    triggering spill: beam-on files lack one for a few events (36 of 89,946 on kdev) but never for
    all. A table of sentinel rows would read as spills failing the beam cut downstream, so it is
    not written. This is what an event-level beam-quality cut reads; ``beam`` carries the POT side.
    """
    tree = f["recTree"]
    ismc = tree["rec.hdr.ismc"].array(library="np")
    empty = _empty_frame({**TRIGGER_SPILL, **beam_fom.FIELDS}, "entry")
    if len(ismc) == 0 or ismc.any():
        return empty
    if (tree["rec.hdr.spillbnbinfo.event"].array(library="np") == NO_SPILL).all():
        return empty
    spill = _flat_columns(ph.loadbranches(
        tree, [f"rec.hdr.spillbnbinfo.{name}" for name in TRIGGER_SPILL]).rec.hdr.spillbnbinfo)
    spill = spill.rename_axis("entry").astype(TRIGGER_SPILL)
    return beam_fom.attach(spill, beam_fom.spill_quality(f)[1])

def _extract_base_track_df(f: dict):
    """
    Helper function that extracts single-track features and computes
    all systematic calorimetry variations.
    """
    branches_to_load = [
        'rec.slc.reco.pfp.trackScore',
        'rec.slc.reco.pfp.trk.len',
        'rec.slc.reco.pfp.trk.start.x',
        'rec.slc.reco.pfp.trk.start.y',
        'rec.slc.reco.pfp.trk.start.z',
        'rec.slc.reco.pfp.trk.end.x',
        'rec.slc.reco.pfp.trk.end.y',
        'rec.slc.reco.pfp.trk.end.z',
        # Range-momentum under the pion hypothesis. Not used by any selection --
        # it is the closure reference for trk_rangeP_kaon, which we compute
        # ourselves because caf::SRTrkRange has no kaon slot. sbncode builds
        # p_pion by mass-scaling the muon CSDA table (RangePAllPID_module.cc:
        # 89-95), which is exactly the transformation range_momentum.p_kaon
        # applies with m_K, so reproducing this column from trk_len is what
        # demonstrates the kaon column is what a patched sbncode would write.
        # Drop this line and the col_map entry if the extra float is not wanted;
        # nothing downstream reads it.
        'rec.slc.reco.pfp.trk.rangeP.p_pion',
        # Backtracked truth of the track's best-matched true particle. Needed
        # to say what a selected pair actually was -- chi2 PID answers what it
        # looks like, which is a different question and the only one the
        # products could answer before this.
        'rec.slc.reco.pfp.trk.truth.p.pdg',
        'rec.slc.reco.pfp.trk.truth.p.G4ID',
        'rec.slc.reco.pfp.trk.truth.p.interaction_id',
        'rec.slc.reco.pfp.trk.truth.p.genE',
        # parent and the true trajectory end points are what a *pair* label
        # needs, as opposed to a single track's identity:
        #   parent      daughter.truth_parent == parent.truth_G4ID is the test
        #               that this daughter really is that parent's decay
        #               product, rather than a coincidental muon in the slice.
        #   start/end   the true containment of both legs.
        # Together with pdg these are the four terms in
        # pair_bdt/scripts/extract_nu_pairs.py's signal definition; without
        # them a retrain cannot label its own training set.
        'rec.slc.reco.pfp.trk.truth.p.parent',
        'rec.slc.reco.pfp.trk.truth.p.start.x',
        'rec.slc.reco.pfp.trk.truth.p.start.y',
        'rec.slc.reco.pfp.trk.truth.p.start.z',
        'rec.slc.reco.pfp.trk.truth.p.end.x',
        'rec.slc.reco.pfp.trk.truth.p.end.y',
        'rec.slc.reco.pfp.trk.truth.p.end.z',
    ]

    pandora_df = ph.loadbranches(f["recTree"], branches_to_load).rec.slc.reco
    slice_idx_names = list(pandora_df.index.names)[:-1]
    pfp_idx_col = pandora_df.index.names[-1]

    pandora_df = in_kept_slices(f, pandora_df)

    # loadbranches sets the column arity from the DEEPEST branch requested and
    # pads everything shallower with trailing "". So adding a branch one level
    # deeper than the previous deepest renumbers *every* key below.
    # truth.p.start.x is exactly that case: 6 levels against chi2pid's 5.
    #
    # This does fail rather than pass quietly, but it fails unrecognisably --
    # the hardcoded 5-tuples still test True against a 6-level MultiIndex
    # (pandas reads a short tuple as a partial key), so cols_to_keep looks
    # right and the frame selection below then raises a bare
    #   AssertionError: Length of new_levels (6) must be <= self.nlevels (5)
    # from inside pandas, which says nothing about branch depth. Keys are
    # therefore given at their natural depth and padded to the frame's arity
    # here, so adding a deeper branch needs no edits below and a key that is
    # genuinely too deep raises with its own name in the message.
    _depth = pandora_df.columns.nlevels

    def _key(*parts):
        if len(parts) > _depth:
            raise ValueError(f"column key {parts} is deeper than the frame ({_depth} levels)")
        return tuple(parts) + ("",) * (_depth - len(parts))

    # No chi2 here: the calorimetry chi2 is the calo tier's (`make_calo_df`, kaonana CALO.199),
    # and the CAF's own bare `chi2_{par}_I{plane}` columns had no reader (kaon_format 5).

    flat_df = pandora_df.loc[:, ~pandora_df.columns.duplicated()].reset_index(level=pfp_idx_col)

    # Rename complex awkward tuples to flat sensible names
    pfp_col_key = _key(pfp_idx_col)
    col_map = {
        _key("pfp", "trk", "start", "x"): "start_x",
        _key("pfp", "trk", "start", "y"): "start_y",
        _key("pfp", "trk", "start", "z"): "start_z",
        _key("pfp", "trk", "end", "x"): "end_x",
        _key("pfp", "trk", "end", "y"): "end_y",
        _key("pfp", "trk", "end", "z"): "end_z",
        _key("pfp", "trackScore"): "trackScore",
        _key("pfp", "trk", "len"): "trk_len",
        _key("pfp", "trk", "rangeP", "p_pion"): "trk_rangeP_pion",
        _key("pfp", "trk", "truth", "p", "pdg"): "truth_pdg",
        _key("pfp", "trk", "truth", "p", "G4ID"): "truth_G4ID",
        _key("pfp", "trk", "truth", "p", "parent"): "truth_parent",
        _key("pfp", "trk", "truth", "p", "interaction_id"): "truth_interaction_id",
        _key("pfp", "trk", "truth", "p", "genE"): "truth_genE",
        _key("pfp", "trk", "truth", "p", "start", "x"): "truth_start_x",
        _key("pfp", "trk", "truth", "p", "start", "y"): "truth_start_y",
        _key("pfp", "trk", "truth", "p", "start", "z"): "truth_start_z",
        _key("pfp", "trk", "truth", "p", "end", "x"): "truth_end_x",
        _key("pfp", "trk", "truth", "p", "end", "y"): "truth_end_y",
        _key("pfp", "trk", "truth", "p", "end", "z"): "truth_end_z",
        pfp_col_key: "pfp_index",
    }

    cols_to_keep = {k: v for k, v in col_map.items() if k in flat_df.columns}
    clean_df = flat_df[list(cols_to_keep.keys())].copy()
    clean_df.columns = list(cols_to_keep.values())

    # A track with no backtracked particle carries INT_MIN in every truth
    # column, which is a number a histogram or a mean will happily consume.
    # Map it onto sentinels that cannot be mistaken for data:
    #   truth_pdg  0   no particle has pdg 0, so this is THE unmatched test
    #   truth_G4ID 0   G4 numbers particles from 1
    #   truth_interaction_id -1  the CAF already uses -1 for a cosmic-origin
    #                            particle, and "not from a neutrino
    #                            interaction" is the only distinction that
    #                            matters downstream; truth_pdg == 0 still
    #                            separates unmatched from genuinely cosmic
    #   truth_parent     the CAF's uint32, unmatched 4294967295, stored as is.
    #                    A primary's parent is its G4 block base (1e7), not 0.
    #   truth_genE NaN  already NaN out of the CAF, left alone
    #   truth_start_*, truth_end_*  float, and left alone for the same reason
    #                    as genE. If a build ever does put INT_MIN in them the
    #                    failure mode is safe: util.InFV(-2.1e9) is False, so
    #                    an unmatched track reads as uncontained and cannot be
    #                    labelled signal.
    _unmatched = np.iinfo(np.int32).min
    for _col, _fill in (("truth_pdg", 0), ("truth_G4ID", 0), ("truth_interaction_id", -1)):
        if _col in clean_df.columns:
            clean_df[_col] = clean_df[_col].replace(_unmatched, _fill).astype("int32")
    # The CAF's truth.p.parent is uint32, unmatched 4294967295, so INT_MIN never occurs in it.
    if "truth_parent" in clean_df.columns:
        clean_df["truth_parent"] = clean_df["truth_parent"].astype("uint32")

    # Range-momentum under the KAON hypothesis, which the CAF does not carry:
    # caf::SRTrkRange has p_muon/p_pion/p_proton and no kaon slot, and adding one
    # upstream would mean a coordinated sbnobj/sbnanaobj schema change plus a
    # full reco reprocessing. It is unnecessary -- sbncode's own producer takes
    # exactly one track-dependent input, recob::Track::Length(), which is trk_len
    # here. See makedf/range_momentum.py for the derivation and the fidelity
    # notes; NaN below ~3.29 cm, where the muon CSDA spline would be
    # extrapolated off the bottom of its table.
    if "trk_len" in clean_df.columns:
        clean_df["trk_rangeP_kaon"] = range_momentum.p_kaon(clean_df["trk_len"].to_numpy(float))

    # Restore index: entry and slice index are already in the index, so just append pfp_index
    clean_df = clean_df.set_index("pfp_index", append=True).sort_index()

    return clean_df, slice_idx_names


# --- shared base-track extraction -------------------------------------------
# make_track_df and make_pair_df both need the base track frame, and
# analysis_village/kaon/configs/kaon_config.py lists BOTH in DFS. Without a
# cache the whole extraction -- the hit load, 24 dedx computations and 96 chi2
# refits -- runs twice per file. Measured on 4 flatcafs: 8.47 s for both stages
# against 5.03 s sharing one extraction, i.e. ~41% of the track stages and ~31%
# of total df-making runtime.
#
# A single entry is enough: pyanalib.ntuple_glob._loaddf gives each worker
# process one file at a time and applies DFS in order, so make_track_df fills
# the cache and make_pair_df hits it. Module state is per-process under
# multiprocessing, so workers cannot collide.
#
# The cache holds a strong reference to the file object as its key. Keying on
# id() instead would risk a stale hit if the file were freed and a later object
# reused the address. Memory is bounded to one file's frame; call
# clear_track_cache() to release it early.
#
# NOTE: make_track_df returns the cached frame itself, not a copy, so callers
# must not mutate it in place -- make_pair_df would then see the mutation. It
# selects columns by name and copies, so merely *adding* columns is harmless.
_TRACK_CACHE = None  # (file_object, (track_df, slice_idx_names))


def _base_track_df(f):
    """_extract_base_track_df, memoised on the file object."""
    global _TRACK_CACHE
    if _TRACK_CACHE is not None and _TRACK_CACHE[0] is f:
        return _TRACK_CACHE[1]
    result = _extract_base_track_df(f)
    _TRACK_CACHE = (f, result)
    return result


def clear_track_cache():
    """Drop the cached base track frame, releasing it and the file reference."""
    global _TRACK_CACHE
    _TRACK_CACHE = None


def make_track_df(f: dict) -> pd.DataFrame:
    """
    Extracts Single-Track features for the Track BDT evaluation.
    Contains 1 row per PFP track, preserving all calorimetry systematic variations.

    Shares its extraction with make_pair_df; see _base_track_df. The returned
    frame is the cached object -- do not modify it in place.
    """
    track_df, _ = _base_track_df(f)
    return track_df


def make_pair_df(f: dict, proximity_cm: float = 5.0) -> pd.DataFrame:
    """
    Extracts PFP pair features from a flatcaf file for Pair BDT training and evaluation.

    proximity_cm is the widest separation the products will ever hold, not the
    analysis cut. Kept loose deliberately: dist_to_parent_end is exported per
    pair, so a downstream selection can tighten it, but it can never recover
    pairs the products never built. The pair BDT selection cuts at 2.0 cm.
    """
    track_df, slice_idx_names = _base_track_df(f)
    if track_df.empty:
        return pd.DataFrame()

    # 1. Format Parent DF
    p_rename = {
        "end_x": "end_x",
        "end_y": "end_y",
        "end_z": "end_z",
        "trk_len": "parent_len",
    }
    p_df = track_df[list(p_rename.keys())].copy()
    p_df.columns = list(p_rename.values())
    p_df.index.names = [*slice_idx_names, "parent_pfp_index"]

    # 2. Format Daughter DF
    d_rename = {
        "start_x": "start_x",
        "start_y": "start_y",
        "start_z": "start_z",
        "trk_len": "daughter_len",
    }
    d_df = track_df[list(d_rename.keys())].copy()
    d_df.columns = list(d_rename.values())
    d_df.index.names = [*slice_idx_names, "daughter_pfp_index"]

    # 3. Cartesian Join
    p_flat = p_df.reset_index(level="parent_pfp_index")
    d_flat = d_df.reset_index(level="daughter_pfp_index")
    pairs = p_flat.join(d_flat, how="inner")

    pairs = pairs[pairs["parent_pfp_index"] != pairs["daughter_pfp_index"]]
    if pairs.empty:
        return pd.DataFrame()

    # 4. Proximity Cut
    dx = pairs["end_x"] - pairs["start_x"]
    dy = pairs["end_y"] - pairs["start_y"]
    dz = pairs["end_z"] - pairs["start_z"]
    dist = np.sqrt(dx**2 + dy**2 + dz**2)
    pairs["dist_to_parent_end"] = dist

    close_pairs = pairs[dist < proximity_cm]
    if close_pairs.empty:
        return pd.DataFrame()

    # 5. Finalize. Each leg's truth is track's, joined on its pfp index (kaon_format 5).
    pair_df = close_pairs.set_index(["parent_pfp_index", "daughter_pfp_index"], append=True)
    pair_df = pair_df.sort_index()

    return pair_df


# --- per-pfp direction and hierarchy ----------------------------------------
# The nine per-pfp branches the track table does not carry, for studies that need an
# angle or Pandora's parentage. Written as its own table and its own pass because it
# reads no hits and recomputes no chi2: the whole thing is a branch read, so it costs a
# small fraction of a reco production and does not have to wait for one.
#
# Motivating case is a proton control sample -- a nu_mu CC 1mu1p topology, the long track
# tagging the event and the short contained one at the same vertex being a proton, used to
# measure the chi2 response of a *known* particle without using chi2 to find it. Everything
# else that needs is already exported: `track` has the lengths, both end points,
# trackScore, all nine calorimetry universes and the backtracked truth, and `slice` has the
# reconstructed vertex. Measured on kcv, that reaches 84% proton purity on the short leg
# and 94% once a transverse-imbalance cut is added -- and the imbalance is what wants
# directions, because the chord between the two end points sits over 10 degrees off
# `trk.dir` for 13% of 20-50 cm tracks and 21% of tracks past a metre.
#
# `rangeP.p_muon` and `rangeP.p_proton` are deliberately NOT here: range_momentum.p_muon
# and p_proton reproduce the CAF's own columns from trk_len to 7e-08 in ratio, so storing
# them would store a function of a column already exported.
#
# No cut is applied beyond the slice preselection `track` also takes. A gated
# variant was tried and measured first -- gating on the 1mu1p topology keeps 17-27% of
# track rows, because two or three primary tracks with a 30 cm tag is a common topology
# rather than a rare one -- so it would have bounded every later study of its own gate to
# save less than a factor of four. Nine narrow columns need no such bargain.

#: ``loadbranches`` output column -> exported name.  Keyed by the dotted name rather than
#: by a tuple: ``loadbranches`` sets column arity from the deepest branch requested and
#: pads the rest, so adding a branch one level deeper renumbers every tuple key. Joining
#: the non-empty parts of each tuple is arity-independent and needs no maintenance.
PFP_GEOM_COLUMNS = {
    "pfp.trk.dir.x": "dir_x",
    "pfp.trk.dir.y": "dir_y",
    "pfp.trk.dir.z": "dir_z",
    "pfp.trk.dir_end.x": "dir_end_x",
    "pfp.trk.dir_end.y": "dir_end_y",
    "pfp.trk.dir_end.z": "dir_end_z",
    "pfp.id": "pfp_id",
    "pfp.parent": "pfp_parent",
    "pfp.parent_is_primary": "parent_is_primary",
}

#: Stored narrow. The CAF holds the directions as float32 and the hierarchy as int32, so
#: float64 would double the product to store nothing -- and this table's whole argument
#: for being unfiltered is that it is cheap.
PFP_GEOM_DTYPES = {
    "dir_x": "float32", "dir_y": "float32", "dir_z": "float32",
    "dir_end_x": "float32", "dir_end_y": "float32", "dir_end_z": "float32",
    "pfp_id": "int32", "pfp_parent": "int32", "parent_is_primary": "int8",
}

#: No parent recorded. -1 rather than 0, which Pandora uses for a real id -- the same trap
#: ``truth_parent`` documents in ``_extract_base_track_df``.
PFP_NO_PARENT = -1


#: One file's three hit tables, so that N treatment builders in a config's ``DFS`` read them once.
#: Reading hits is the expensive part of a calo pass, and `run_df_maker` calls each builder in
#: `DFS` separately, so without this a second treatment would pay for the hits twice.
#:
#: SAFE BECAUSE OF HOW `run_df_maker` ITERATES: `ntuples.dataframes(fs=DFS)` yields one tuple of
#: frames per file, so every builder runs on a given file before the next is opened.  One entry is
#: therefore enough, and it is never stale.
#:
#: IT HOLDS THE OBJECT, NOT ITS `id()`, AND THAT IS THE WHOLE POINT.  An `id()` key is a live
#: correctness bug here: CPython reuses an address as soon as the previous object is freed --
#: measured, **183 collisions in 200** short-lived same-type objects -- so the moment file B's
#: `recTree` lands where file A's just was, an `id()` lookup hits and hands B **file A's hits**.
#: Every universe of every treatment for B would then be computed from A's charge, and because the
#: driver assigns `__ntuple` itself the product would look entirely plausible.  A single-file
#: smoke test cannot see this, which is what makes it worth spelling out.  Holding the reference
#: keeps the address alive, so it cannot be recycled and `is` is exact.
_HIT_CACHE = {"recTree": None, "hits": None}


def _hits_for(f):
    """This file's hit tables, read once however many treatments ask for them."""
    tree = f["recTree"]
    if _HIT_CACHE["recTree"] is not tree:
        _HIT_CACHE["recTree"] = tree
        _HIT_CACHE["hits"] = {plane: make_trkhitdf(f, plane) for plane in (0, 1, 2)}
    return _HIT_CACHE["hits"]


def _calo_seed(hits) -> int:
    """The seed for one (file, plane): a hash of the hit table's own track index.

    NEVER FROM A COUNTER.  The smear is the one stochastic rung, and a running seed would make the
    product depend on the order its inputs were read -- two passes over the same flatcafs in a
    different order would disagree, silently.  Deriving it from the content instead is also what
    lets this tier be a SEPARATE PASS from reco and still reproduce the draw.

    It does NOT survive a different pandas major version (`hash_pandas_object` is not stable
    across them), so a universe produced in one environment must not be differenced against a
    central value produced in another -- kaonana CALO.198.
    """
    return int(pd.util.hash_pandas_object(
        hits.index.droplevel(-1).to_frame(index=False), index=False).sum() % (2 ** 31))


def make_calo_df(f: dict, treatment: str = "joint") -> pd.DataFrame:
    """One calorimetry TREATMENT's chi2 columns: ``chi2_{hyp}_I{plane}_{universe}``.

    Split out of `_base_track_df` at kaonana CALO.199.  A treatment is a central value plus the
    universes that are deltas about it, so holding two chains side by side -- which is what
    comparing calorimetry treatments needs -- means one frame per treatment rather than one `cv`
    per product.  `chi2pid.SBND_CALO_TREATMENTS` is the registry.

    KEYED LIKE `track`, AND THAT IS A TRAP THE PRODUCT LAYER HAS TO HANDLE.  `__ntuple` is
    assigned by the driver from the order it read its inputs, so this pass and a reco pass number
    the same flatcafs differently and an index join across the two is wrong while looking right.
    A `*_calo` product therefore carries `file` and `hdr` as well, giving `(file_key, entry)`;
    `kaonana.schema.CALO_TABLES` declares it and `kaonana.data.samples.event_key_frame` builds it.
    """
    spec = chi2pid.SBND_CALO_TREATMENTS[treatment]
    hdrdf = make_mchdrdf(f)
    if hdrdf.empty:
        return pd.DataFrame()
    ismc = hdrdf.ismc.iloc[0]
    det = ph.loadbranches(f["recTree"], ["rec.hdr.det"]).rec.hdr.det
    det = "SBND" if (1 == det.unique()) else "ICARUS"

    # Data has no MC rung, so every universe collapses onto `cv` and writing the rest would be
    # 192 columns of identical zeros.  `variations_for(is_mc=False)` already returns only `cv` at
    # read time; this is the write-time half of the same rule.
    universes = spec["universes"] if ismc else {"cv": spec["universes"]["cv"]}

    hits_by_plane = _hits_for(f)
    columns = {}
    for plane in (0, 1, 2):
        trkhitdf = hits_by_plane[plane]
        if trkhitdf.empty:
            continue
        seed = _calo_seed(trkhitdf)
        for name, (calo_params, turnon, noise) in universes.items():
            dedx_redo = chi2pid.dedx(
                trkhitdf, gain=det, calibrate=det, plane=plane, isMC=ismc,
                new_calo_params=calo_params, charge="dqdx",
                calo_chain=spec["calo_chain"], calo_seed=seed,
                calo_turnon=turnon if turnon is not None else spec["turnon"],
                calo_noise=noise if noise is not None else spec["noise"],
            )
            scored = trkhitdf.assign(dedx_redo=dedx_redo)
            for par in ("muon", "proton", "kaon", "pion"):
                this_chi2, this_ndof = chi2pid.chi2par(scored, dedxname="dedx_redo", par=par)
                columns[f"chi2_{par}_I{plane}_{name}"] = this_chi2.fillna(0.)
                # The hit count the chi2 was actually averaged over.  `chi2pid.chi2` returns
                # sum/size, so the exported chi2 is already chi2/ndof and this is what says how
                # PRECISE that number is: the fractional error goes as sqrt(2/ndof), which is 16%
                # at ndof 78 and 58% at ndof 6 -- the two legs of one kdev candidate, kaonana
                # V3.152.  It is NOT recomputable downstream; see that entry.
                #
                # ONE COLUMN PER PLANE, NOT PER UNIVERSE.  `chi2par`'s mask is
                # `(rr < 26) & ~firsthit & ~lasthit & (dedx < 1000)` and only the last term sees
                # the varied dE/dx, so ndof is universe-independent except where a universe pushes
                # a hit across the saturation guard.  Measured over the joint treatment's 17
                # universes: 0 of 13,472 track-universe comparisons differ on kcv and 2 of 19,264
                # (0.01%) on kdev.  Carrying it per universe would be 51 columns to express one.
                # It is taken from `cv`, which every treatment defines and data carries alone.
                #
                # Not filled or cast here.  The four chi2 columns of this (plane, universe) share
                # this index exactly -- they come from the same groupby -- but a track with hits
                # on one plane and not another is absent from the other plane's index, and
                # `pd.DataFrame` fills that with NaN.  The cast to a nullable integer therefore
                # happens after the frame is built, where the union index is known.
                if name == "cv" and par == "kaon":
                    columns[f"ndof_I{plane}"] = this_ndof

    if not columns:
        return pd.DataFrame()
    frame = in_kept_slices(f, pd.DataFrame(columns))
    # A track with no hit in this plane's chi2 window has no ndof, which is 0 hits and not
    # "unknown" -- so it is filled rather than left NaN.  int16 against a bound of ~100 hits in
    # 26 cm (the observed maximum on kdev is 108): three orders of margin, and unlike a PDG
    # nuclear code there is no way for this quantity to reach 32767.
    for iplane in (0, 1, 2):
        ndof_col = f"ndof_I{iplane}"
        if ndof_col in frame.columns:
            frame[ndof_col] = frame[ndof_col].fillna(0).astype("int16")
    # float32 for the chi2 columns, which are nearly all of the tier: it halves the product
    # (kaonana V4.13, 32.3 -> 16.4 MB on kcv_calo_0). The BDTs score float32 inputs anyway, and a
    # chi2 near 1-100 keeps ~7 significant digits against a calibration good to percents; no
    # score or selection moved on the product measured.
    chi2_columns = [c for c in frame.columns if c.startswith("chi2_")]
    frame[chi2_columns] = frame[chi2_columns].astype("float32")
    # Canonical level names.  The hit table keys the pfp level `rec.slc.reco.pfp..index` and the
    # schema declares `pfp_index`; skipping this rename is the "right columns, wrong levels, joins
    # to nothing silently" failure `kaonana.schema` exists to catch.
    return frame.rename_axis(
        [CALO_LEVEL_ALIASES.get(n, n) for n in frame.index.names])


#: cafpyana's raw index level name -> the name kaonana's schema declares.  Declared rather than
#: inferred: the slice and true-neutrino levels KEEP their raw dotted names while the pfp level is
#: renamed, so no rule generates the set and one would be wrong on half of it.
CALO_LEVEL_ALIASES = {"rec.slc.reco.pfp..index": "pfp_index"}


def make_calo_default_df(f: dict) -> pd.DataFrame:
    """The `default` treatment: no chain, nine universes. For a config's ``DFS``."""
    return make_calo_df(f, "default")


def make_calo_joint_df(f: dict) -> pd.DataFrame:
    """The `joint` treatment: the shipped chain, seventeen universes. For a config's ``DFS``."""
    return make_calo_df(f, "joint")


def make_calo_stochastic_df(f: dict) -> pd.DataFrame:
    """The `stochastic` treatment: geomcalo CALO.204's candidate kernel, nine universes.

    Needs `cafpyana_sbnd_calo_stochastic.patch`, which defines the treatment; written beside
    `joint` in one pass so E4 compares the two on byte-identical inputs.
    """
    return make_calo_df(f, "stochastic")


# --- control-sample hit tier --------------------------------------------------
# The calorimetry Noise Model is fitted to hits, and `make_calo_df` collapses each track to twelve
# numbers. This tier keeps every hit of the control-sample tracks: geomcalo's `2trk` and `3trk`
# topologies (`geomcalo.control.ControlCuts` through `make_hit_frames.topology_cuts`), on all three
# planes, as `make_trkhitdf` returns them. Nothing is calibrated, so a gain or Noise Model change
# never needs a respin. Data is written unblinded: kaonana's signal box needs the BDT, so the box
# is applied where the tier is read, not here.

#: The control selection, held here because the grid pass cannot import geomcalo. Must match
#: `geomcalo.control.ControlCuts` at the 140 cm muon cut; `nu_score` is geomcalo's `NU_SCORE`,
#: `bcfm_score` and `track_score` kaonana's `cuts.bcfm_score` and `cuts.parent_track_score`.
CONTROL_CUTS = {
    "nu_score": 0.5,
    "bcfm_score": 0.02,
    "track_score": 0.5,
    "vertex_cm": 5.0,
    "muon_min_len_cm": 140.0,
    "proton_len_cm": (10.0, 50.0),
}

#: Primaries per slice -> primaries allowed to pass neither leg cut (`2trk`, `3trk`).
CONTROL_TOPOLOGIES = {2: 0, 3: 1}

#: `control_track.leg` codes, geomcalo's leg names in order.
CONTROL_LEGS = ("mu", "p", "x")

#: The hit columns written, as `make_trkhitdf` names them and in its dtypes. Its `dedx` (the
#: CAF's, superseded by any chain), `cryo` and `run` (in `hdr`) are left out. `rho` is cafpyana's
#: float64 density constant, kept float64 so a dE/dx recomputed from these hits is bit-identical.
CONTROL_HIT_COLUMNS = {
    "dqdx": "float32", "integral": "float32", "sumadc": "float32", "width": "float32",
    "mult": "int16", "rr": "float32", "pitch": "float32", "phi": "float32",
    "efield": "float32", "rho": "float64", "x": "float32", "y": "float32", "z": "float32",
    "t": "float32", "wire": "int16", "tpc": "int16", "plane": "int8",
    "firsthit": "bool", "lasthit": "bool",
}

CONTROL_TRACK_COLUMNS = {
    "leg": "int8", "rank": "int8", "n_primary": "int8", "is_contained": "bool",
    "trk_len": "float32",
}

CONTROL_TRACK_LEVELS = ("entry", "rec.slc..index", "pfp_index")
CONTROL_HIT_LEVELS = (*CONTROL_TRACK_LEVELS, "hit")

_CONTROL_CACHE = {"recTree": None, "tracks": None}


def select_control_tracks(slices: pd.DataFrame, tracks: pd.DataFrame,
                          cuts: dict = CONTROL_CUTS) -> pd.DataFrame:
    """The control tracks of one file's `slices` and (preselected) `tracks` frames.

    One row per track of a passing slice, all its vertex primaries included, with
    `CONTROL_TRACK_COLUMNS`. A port of `geomcalo.control.select_legs`, row for row.
    """
    levels = list(SLICE_LEVELS)
    passing = slices.index[((slices["nu_score"] > cuts["nu_score"])
                            & (slices["barycenterFM_score"] > cuts["bcfm_score"])).fillna(False)]
    subset = tracks[tracks.index.droplevel(-1).isin(passing)]
    subset = subset[(subset["trackScore"] > cuts["track_score"]).fillna(False)]
    vertex = slices[["vertex_x", "vertex_y", "vertex_z"]].reindex(subset.index.droplevel(-1))
    vertex.index = subset.index
    dist = np.sqrt(sum((subset[f"start_{a}"] - vertex[f"vertex_{a}"]) ** 2 for a in "xyz"))
    subset = subset[dist < cuts["vertex_cm"]]

    n_primary = subset.groupby(level=levels)["trk_len"].transform("size")
    subset = subset[n_primary.isin(list(CONTROL_TOPOLOGIES))]
    if subset.empty:
        return _empty_frame(CONTROL_TRACK_COLUMNS, *CONTROL_TRACK_LEVELS)
    n_primary = n_primary[subset.index]

    def ends(end):
        return subset[[f"{end}_x", f"{end}_y", f"{end}_z"]].set_axis(["x", "y", "z"], axis=1)

    contained = (InFV_SBND(ends("start")) & InFV_SBND(ends("end"))).fillna(False).to_numpy()
    rank = subset.groupby(level=levels)["trk_len"].rank(method="first", ascending=False)
    longest = rank.to_numpy() == 1.0
    low, high = cuts["proton_len_cm"]
    short = ~longest & contained & subset["trk_len"].between(low, high).to_numpy()
    leg = np.select([longest, short], [0, 1], 2)

    muon = longest & (subset["trk_len"] > cuts["muon_min_len_cm"]).to_numpy()
    per_slice = pd.DataFrame({"muon": muon, "proton": short, "extra": leg == 2},
                             index=subset.index).groupby(level=levels).sum()
    allowed = pd.Series(CONTROL_TOPOLOGIES).reindex(
        n_primary.groupby(level=levels).first().reindex(per_slice.index)).to_numpy()
    ok = per_slice.index[(per_slice["muon"] == 1) & (per_slice["proton"] >= 1)
                         & (per_slice["extra"] <= allowed)]
    out = pd.DataFrame({"leg": leg, "rank": rank.to_numpy(), "n_primary": n_primary.to_numpy(),
                        "is_contained": contained, "trk_len": subset["trk_len"].to_numpy()},
                       index=subset.index)
    out = out[out.index.droplevel(-1).isin(ok)].astype(CONTROL_TRACK_COLUMNS)
    return out.rename_axis(list(CONTROL_TRACK_LEVELS))


def _control_tracks(f) -> pd.DataFrame:
    """`select_control_tracks` on this file, cached on the recTree as `_HIT_CACHE` is."""
    tree = f["recTree"]
    if _CONTROL_CACHE["recTree"] is not tree:
        tracks, _ = _base_track_df(f)
        _CONTROL_CACHE["recTree"] = tree
        _CONTROL_CACHE["tracks"] = select_control_tracks(make_slice_df(f), tracks)
    return _CONTROL_CACHE["tracks"]


def make_control_track_df(f: dict) -> pd.DataFrame:
    """The control-sample tracks, one row each: `leg` (`CONTROL_LEGS`), `rank` by length,
    `n_primary` (2 or 3), `is_contained` and `trk_len`. Indexed `CONTROL_TRACK_LEVELS`."""
    return _control_tracks(f)


def make_control_hit_df(f: dict) -> pd.DataFrame:
    """Every hit of every control-sample track, planes 0-2, `CONTROL_HIT_COLUMNS`, raw.

    Indexed `CONTROL_HIT_LEVELS`; `hit` restarts per plane, so a hit is keyed with `plane`.
    """
    tracks = _control_tracks(f)
    frames = []
    if len(tracks):
        for plane, hits in _hits_for(f).items():
            if hits.empty:
                continue
            cell = hits[hits.index.droplevel(-1).isin(tracks.index)]
            if cell.empty:
                continue
            cell = _flat_columns(cell.copy())
            cell["plane"] = plane
            frames.append(cell[list(CONTROL_HIT_COLUMNS)].astype(CONTROL_HIT_COLUMNS))
    if not frames:
        return _empty_frame(CONTROL_HIT_COLUMNS, *CONTROL_HIT_LEVELS)
    return pd.concat(frames).rename_axis(list(CONTROL_HIT_LEVELS))


def make_control_seed_df(f: dict) -> pd.DataFrame:
    """`_calo_seed` per plane, indexed `plane`: the seed `make_calo_df` smears with.

    It hashes the whole plane's hit table, which the tier does not hold, so a treatment applied
    to the tier's hits reads its seed from here to reproduce the production draw.
    """
    hits = _hits_for(f)
    seeds = [_calo_seed(hits[p]) for p in (0, 1, 2) if not hits[p].empty]
    planes = [p for p in (0, 1, 2) if not hits[p].empty]
    return pd.DataFrame({"calo_seed": np.array(seeds, dtype="int64")},
                        index=pd.Index(np.array(planes, dtype="int64"), name="plane"))


def make_pfp_geom_df(f: dict) -> pd.DataFrame:
    """One row per pfp: the track direction at both ends, and its place in the hierarchy.

    Keyed as ``make_track_df`` is -- ``(entry, rec.slc..index, pfp_index)``, with the loader
    adding ``__ntuple`` -- so within one processing ``track.join(geom)`` is the whole join.
    **Across** processings it is not: ``__ntuple`` is assigned from the order a job read its
    inputs, so a geom pass and a reco pass number the same file differently. That is why
    ``hdr`` and ``file`` ship alongside, exactly as they do for ``kaon_syst_config``: the key
    that survives is ``(file_key, entry)``.

    The slice preselection (`kept_slices`) applies, matching ``make_track_df`` -- a row
    ``track`` does not have would join to nothing anyway. A shower-like pfp
    is **kept**, with NaN directions, because what else Pandora put in the slice is part of
    how a topology cut gets checked.
    """
    branches = [f"rec.slc.reco.{name}" for name in PFP_GEOM_COLUMNS]
    frame = ph.loadbranches(f["recTree"], branches).rec.slc.reco
    if frame.empty:
        return pd.DataFrame()

    frame.columns = ['.'.join(n for n in c if n != '') for c in frame.columns]
    frame = frame[list(PFP_GEOM_COLUMNS)].rename(columns=PFP_GEOM_COLUMNS)

    frame = in_kept_slices(f, frame)
    if frame.empty:
        return pd.DataFrame()

    # INT_MIN in an int column is a number a histogram or a mean would consume.
    unmatched = np.iinfo(np.int32).min
    for col, fill in (("pfp_id", PFP_NO_PARENT), ("pfp_parent", PFP_NO_PARENT),
                      ("parent_is_primary", 0)):
        frame[col] = frame[col].replace(unmatched, fill).fillna(fill)

    frame = frame.astype(PFP_GEOM_DTYPES)
    frame.index = frame.index.set_names([*frame.index.names[:-1], "pfp_index"])
    return frame.sort_index()


# --- showers ------------------------------------------------------------------
# Two tiers for a pi0 side band (kaonana docs/notes/pi0_sideband_promotion.md, V4.56):
# ``make_shower_df`` is the CAF's shower reconstruction per pfp, with its backtracked truth;
# ``make_shower_calo_df`` is the shower dE/dx and energy in every calorimetry universe. Both are
# keyed like ``make_track_df``. The Pandora hierarchy is not repeated here: ``make_pfp_geom_df``
# already carries pfp_id, pfp_parent and parent_is_primary on the same key.

#: CAF branch (under rec.slc.reco.) -> column.
SHOWER_COLUMNS = {
    "pfp.trackScore": "trackScore",
    "pfp.shw.conversion_gap": "conversion_gap",
    "pfp.shw.bestplane_dEdx": "bestplane_dEdx",
    "pfp.shw.bestplane_energy": "bestplane_energy",
    "pfp.shw.bestplane_for_dedx": "bestplane_for_dedx",
    "pfp.shw.bestplane_for_energy": "bestplane_for_energy",
    "pfp.shw.len": "len",
    "pfp.shw.open_angle": "open_angle",
    "pfp.shw.density": "density",
    **{f"pfp.shw.{v}.{c}": f"{v}_{c}" for v in ("start", "dir") for c in "xyz"},
    **{f"pfp.shw.plane.{p}.{q}": f"{q}_I{p}" for p in range(3) for q in ("dEdx", "energy", "nHits")},
    "pfp.shw.truth.p.pdg": "truth_pdg",
    "pfp.shw.truth.p.G4ID": "truth_G4ID",
    "pfp.shw.truth.p.parent": "truth_parent",
    "pfp.shw.truth.p.interaction_id": "truth_interaction_id",
    "pfp.shw.truth.p.genE": "truth_genE",
    "pfp.shw.truth.bestmatch.energy_purity": "truth_energy_purity",
    "pfp.shw.truth.bestmatch.energy_completeness": "truth_energy_completeness",
}

#: Quantities that cannot be negative. The CAF writes -5 for "not computed" and the dE/dx tool
#: -999 for a plane it failed on; both become NaN, so no cut or mean can read them as values.
SHOWER_NONNEGATIVE = (
    "conversion_gap", "bestplane_dEdx", "bestplane_energy", "len", "open_angle", "density",
    *[f"{q}_I{p}" for p in range(3) for q in ("dEdx", "energy")],
)

#: G4 track IDs come in blocks of 1e7, one per simulation stage (10000001.., 20000001..). A
#: primary's parent is its block base, 10000000, NOT 0 -- so ``parent > 0`` does not mean "has
#: a parent". (entry, G4ID) is unique in rec.true_particles.
G4_ID_BLOCK = 10_000_000

#: Steps the EM origin walk may climb. The CAF stores no shower e+-, so a photon's parent is
#: its pi0 and the walk climbs at most one step on these productions; the limit is a guard.
SHOWER_ORIGIN_MAX_DEPTH = 8

#: ``origin_status``: how the walk ended.
ORIGIN_SELF = 0          # best match is not a photon or electron: it is its own origin
ORIGIN_ANCESTOR = 1      # climbed to the first non-EM ancestor
ORIGIN_PRIMARY_EM = 2    # an EM particle with no parent (a primary photon or electron)
ORIGIN_MISSING = 3       # the parent is not in rec.true_particles
ORIGIN_DEPTH_LIMIT = 4
ORIGIN_UNMATCHED = 5     # the pfp has no backtracked particle

_EM_PDGS = (11, -11, 22)


def _has_g4_parent(parent):
    parent = np.asarray(parent, dtype=np.int64)
    return (parent > 0) & (parent < 2**31) & (parent % G4_ID_BLOCK != 0)


def _shower_origin(truth: pd.DataFrame, tpartdf: pd.DataFrame) -> pd.DataFrame:
    """Walk each best match up through photons and electrons to its first non-EM ancestor.

    Returns the ancestor's pdg and G4ID, and that ancestor's own parent's pdg and G4ID, so a
    photon from a K+ -> pi+ pi0 is a join on the kaon's G4ID. A best match that is not EM is
    its own origin. Unknown values are 0, as for ``truth_pdg`` and ``truth_G4ID``.
    """
    tp = _flat_true_particles(tpartdf)[["entry", "G4ID", "pdg", "parent"]]
    tp = tp.astype({"G4ID": np.int64, "pdg": np.int64, "parent": np.int64})
    pdg_of = dict(zip(zip(tp.entry, tp.G4ID), tp.pdg))
    parent_of = dict(zip(zip(tp.entry, tp.G4ID), tp.parent))

    entry = truth.index.get_level_values("entry").to_numpy()
    pdg = truth["truth_pdg"].to_numpy(np.int64).copy()
    g4 = truth["truth_G4ID"].to_numpy(np.int64).copy()
    parent = truth["truth_parent"].to_numpy(np.int64).copy()
    status = np.where(np.isin(pdg, _EM_PDGS), ORIGIN_ANCESTOR, ORIGIN_SELF).astype(np.int8)
    status[pdg == 0] = ORIGIN_UNMATCHED
    depth = np.zeros(len(truth), dtype=np.int8)

    for _ in range(SHOWER_ORIGIN_MAX_DEPTH):
        climb = np.isin(pdg, _EM_PDGS) & (status == ORIGIN_ANCESTOR)
        no_parent = climb & ~_has_g4_parent(parent)
        status[no_parent] = ORIGIN_PRIMARY_EM
        climb &= ~no_parent
        if not climb.any():
            break
        for i in np.flatnonzero(climb):
            key = (entry[i], parent[i])
            if key not in pdg_of:
                status[i] = ORIGIN_MISSING
                continue
            g4[i], pdg[i], parent[i] = parent[i], pdg_of[key], parent_of[key]
            depth[i] += 1
    status[np.isin(pdg, _EM_PDGS) & (status == ORIGIN_ANCESTOR)] = ORIGIN_DEPTH_LIMIT

    found = np.isin(status, (ORIGIN_SELF, ORIGIN_ANCESTOR))
    has_parent = found & _has_g4_parent(parent)
    grand_pdg = np.array([pdg_of.get((e, p), 0) if ok else 0
                          for e, p, ok in zip(entry, parent, has_parent)], dtype=np.int64)
    return pd.DataFrame({
        "origin_pdg": np.where(found, pdg, 0).astype(np.int32),
        "origin_G4ID": np.where(found, g4, 0).astype(np.int32),
        "origin_parent_pdg": np.where(has_parent, grand_pdg, 0).astype(np.int32),
        "origin_parent_G4ID": np.where(has_parent, parent, 0).astype(np.int32),
        "origin_depth": depth,
        "origin_status": status,
    }, index=truth.index)


def _shower_branches(f: dict, columns: dict) -> pd.DataFrame:
    """*columns*' branches per pfp, renamed, on the preselected slices (`kept_slices`)."""
    frame = ph.loadbranches(f["recTree"], [f"rec.slc.reco.{b}" for b in columns]).rec.slc.reco
    if frame.empty:
        return pd.DataFrame()
    frame.columns = ['.'.join(str(n) for n in c if n != '') for c in frame.columns]
    # loadbranches spells the plane index I0..I2.
    frame.columns = [c.replace(".plane.I", ".plane.") for c in frame.columns]
    frame = frame[list(columns)].rename(columns=columns)

    frame = in_kept_slices(f, frame)
    frame.index = frame.index.set_names([*frame.index.names[:-1], "pfp_index"])
    return frame


def make_shower_df(f: dict) -> pd.DataFrame:
    """One row per pfp: the CAF's shower fit, and what its best match came from.

    Keyed as ``make_track_df`` is, ``(entry, rec.slc..index, pfp_index)``, on the preselected
    slices; every pfp is kept, track-like or not, because which pfps are photons is the
    analysis' cut. ``hdr`` and ``file`` ship alongside for the ``(file_key, entry)`` join.

    The CAF's -5 / -999 on the non-negative quantities become NaN (``SHOWER_NONNEGATIVE``);
    the best-plane indices take -1 for "none". Unmatched truth takes the ``track`` sentinels:
    pdg and G4ID 0, parent and interaction_id -1. ``truth.p.parent`` is uint32 in the CAF, so
    it is cast to signed before any comparison.
    """
    frame = _shower_branches(f, SHOWER_COLUMNS)
    if frame.empty:
        return pd.DataFrame()

    for col in SHOWER_NONNEGATIVE:
        frame[col] = frame[col].astype("float32").where(frame[col] >= 0)
    for col in ("bestplane_for_dedx", "bestplane_for_energy"):
        frame[col] = frame[col].where(frame[col] >= 0, -1).astype("int8")
    for p in range(3):
        frame[f"nHits_I{p}"] = frame[f"nHits_I{p}"].astype("int32")

    unmatched = np.iinfo(np.int32).min
    frame["truth_parent"] = frame["truth_parent"].astype(np.int64)
    frame.loc[frame["truth_parent"] >= 2**31, "truth_parent"] = -1
    for col, fill in (("truth_pdg", 0), ("truth_G4ID", 0), ("truth_parent", -1),
                      ("truth_interaction_id", -1)):
        frame[col] = frame[col].replace(unmatched, fill).astype("int32")
    frame.loc[frame["truth_pdg"] == 0, ["truth_parent", "truth_interaction_id"]] = -1

    frame = frame.join(_shower_origin(frame, _true_particles(f)))
    floats = [c for c in frame.columns if frame[c].dtype == np.float64]
    frame[floats] = frame[floats].astype("float32")
    return frame.sort_index()


#: The planes' CAF dE/dx and energy, the inputs the shower calo tier varies.
SHOWER_CALO_INPUTS = {
    **{f"pfp.shw.plane.{p}.{q}": f"{q}_I{p}" for p in range(3) for q in ("dEdx", "energy")},
    "pfp.shw.bestplane_for_dedx": "bestplane_for_dedx",
}


def _recombination(params) -> dict:
    """The chain's recombination parameters: MC's slot, as ``chi2pid.dedx`` uses for both."""
    return {"A": params["alpha_emb"][0], "B90": params["beta_90"][0], "R": params["R_emb"][0]}


def make_shower_calo_df(f: dict, treatment: str = "default") -> pd.DataFrame:
    """Shower dE/dx and energy per plane in every calorimetry universe of *treatment*.

    No hits are read. The CAF's ``shw.plane.N.dEdx`` is larpandora's ShowerTrajPointdEdx: the
    MEDIAN over the shower's initial-track hits of ``CalorimetryAlg::dEdx_AREA`` at its default
    phi = 90 deg. A universe applies one monotonic map to every hit's dQ/dx -> dE/dx, so the
    median commutes with it (exactly, up to an even-count median). Per plane and universe u:

        q      = R_cv^-1(dEdx_CAF)                                at phi = 90 deg
        dEdx_u = dEdx_CAF * R_u(q * c_cv / c_u) / R_cv(q)

    with R the chain's recombination (``calo.recombination_cor``) and c ``c_cal_frac``. ``cv``
    is the CAF value exactly, so LArSoft's hit selection is kept.

    Energy is larpandora's ShowerNumElectronsEnergy: the plane's summed, lifetime-corrected
    charge over the gain and a CONSTANT recombination factor (0.64). The charge scale is exact,
    E_u ∝ c_cv / c_u, because the sum is linear in every hit's charge. Recombination has no
    model in that estimate to vary, so a recombination universe scales the energy by the same
    recombination-only ratio the dE/dx takes at the shower's start, on that plane or else on the
    dE/dx best plane, and by 1 where neither has a dE/dx. That is an APPROXIMATION: the
    shower's later hits are not at its start's dQ/dx.

    Only a treatment without the per-hit chain qualifies: ``joint``'s stochastic smear does not
    commute with a median. Data carries ``cv`` alone, as ``make_calo_df`` does.
    """
    spec = chi2pid.SBND_CALO_TREATMENTS[treatment]
    if spec["calo_chain"]:
        raise ValueError(f"treatment {treatment!r} has per-hit rungs that do not commute with the "
                         "shower dE/dx median; only a chain-free treatment can be inverted")
    hdrdf = make_mchdrdf(f)
    if hdrdf.empty:
        return pd.DataFrame()
    ismc = hdrdf.ismc.iloc[0]
    universes = spec["universes"] if ismc else {"cv": spec["universes"]["cv"]}

    frame = _shower_branches(f, SHOWER_CALO_INPUTS)
    if frame.empty:
        return pd.DataFrame()
    from makedf import calo

    phi = np.pi / 2
    efield, rho = calo.Efield_sbnd, calo.LAr_density_gmL_sbnd
    cv = universes["cv"][0]
    rec_cv = _recombination(cv)
    best = frame["bestplane_for_dedx"].to_numpy()

    def positive(values):
        values = np.asarray(values, dtype=float)
        return np.where(values > 0, values, np.nan)

    dedx = {p: positive(frame[f"dEdx_I{p}"]) for p in range(3)}
    energy = {p: positive(frame[f"energy_I{p}"]) for p in range(3)}
    best_dedx = np.full(len(frame), np.nan)
    for p in range(3):
        best_dedx = np.where(best == p, dedx[p], best_dedx)

    columns = {}
    for name, (params, _, _) in universes.items():
        rec_u = _recombination(params)
        for p in range(3):
            if name == "cv":
                columns[f"shw_dEdx_I{p}_cv"] = dedx[p]
                columns[f"shw_energy_I{p}_cv"] = energy[p]
                continue
            scale = cv["c_cal_frac"][p] / params["c_cal_frac"][p]
            with np.errstate(invalid="ignore", divide="ignore"):
                q = calo.recombination(dedx[p], phi, efield, rho, **rec_cv)
                columns[f"shw_dEdx_I{p}_{name}"] = (
                    dedx[p] * calo.recombination_cor(q * scale, phi, efield, rho, **rec_u)
                    / calo.recombination_cor(q, phi, efield, rho, **rec_cv))
                start = np.where(np.isfinite(dedx[p]), dedx[p], best_dedx)
                q_start = calo.recombination(start, phi, efield, rho, **rec_cv)
                recomb = (calo.recombination_cor(q_start, phi, efield, rho, **rec_u)
                          / calo.recombination_cor(q_start, phi, efield, rho, **rec_cv))
            recomb = np.where(np.isfinite(recomb), recomb, 1.0)
            columns[f"shw_energy_I{p}_{name}"] = energy[p] * scale * recomb

    out = pd.DataFrame(columns, index=frame.index).astype("float32")
    return out.rename_axis([CALO_LEVEL_ALIASES.get(n, n) for n in out.index.names]).sort_index()


def make_shower_calo_default_df(f: dict) -> pd.DataFrame:
    """The ``default`` treatment's shower universes. For a config's ``DFS``."""
    return make_shower_calo_df(f, "default")
