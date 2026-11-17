"""Z -> q qbar NanoAOD (CERN Open Data recid 74912) -> parton-jet parquet.

Same output as ``root2par_dataset_gen_flat.py`` (QCD): one row per reco jet matched to a
parton, with the same columns, dtypes and jet selection, so the QCD-trained models read it
unchanged. Differences:

* The partons are the two Z daughters (status 23, |pdgId| 1-5, mother pdgId 23), not the two
  highest-p_T status-23 partons. This sample has extra matrix-element jets, and the p_T rule
  picks the Z quarks in only ~1% of events.
* Extra columns ``z_pt`` and ``z_mass`` (the parent Z): m_qq of the parton pair is the Z mass.
* ``pt_hat`` is the raw ``Generator_binvar``, which is -1 in this sample (no p_T-hat bins).

Each event has at most two rows (the q and the qbar), so "exactly two matched jets in the
event" is the dijet definition used by the evaluation.
"""

import argparse
import concurrent.futures
import glob
import os

import awkward as ak
import numpy as np
import polars as pl
import uproot
import vector

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.environ.get("ZQQ_ROOT_DIR", os.path.join(SCRIPT_DIR, "Root_files", "74912"))
OUTPUT_PATH = os.path.join(SCRIPT_DIR, "dataset", "PJ_dataset_zqq_ht200to400.parquet")

PARTON_PT_MIN = 10.0
PARTON_PT_MAX = 8000.0
ETA_CUT = 2.4
DR_MATCH = 0.2

JET_ID_MIN = 2

PUID_MIN = 1
PUID_PT_MAX = 50.0

Z_PDGID = 23
HARD_OUTGOING_STATUS = 23
CHUNK_EVENTS = 100_000

vector.register_awkward()

BRANCHES = [
    "event",
    "run",
    "luminosityBlock",
    "Jet_pt",
    "Jet_eta",
    "Jet_phi",
    "Jet_mass",
    "Jet_jetId",
    "Jet_puId",
    "Jet_area",
    "Jet_rawFactor",
    "Jet_nConstituents",
    "Jet_chHEF",
    "Jet_neHEF",
    "Jet_chEmEF",
    "Jet_neEmEF",
    "Jet_muEF",
    "Jet_nMuons",
    "Jet_qgl",
    "Jet_hadronFlavour",
    "Jet_partonFlavour",
    "Jet_bRegCorr",
    "Jet_bRegRes",
    "Jet_genJetIdx",
    "GenJet_pt",
    "GenJet_eta",
    "GenJet_phi",
    "GenJet_mass",
    "GenJet_hadronFlavour",
    "GenJet_partonFlavour",
    "GenPart_pt",
    "GenPart_eta",
    "GenPart_phi",
    "GenPart_mass",
    "GenPart_pdgId",
    "GenPart_status",
    "GenPart_statusFlags",
    "GenPart_genPartIdxMother",
    "Generator_binvar",
    "PSWeight",
    "Generator_weight",
    "Pileup_nTrueInt",
    "fixedGridRhoFastjetAll",
]


def process_chunk(data, fname: str) -> tuple[pl.DataFrame, dict]:
    """Matched parton-jet rows of one chunk of events, and counts for the log."""
    jets = ak.zip(
        {
            "pt": data.Jet_pt,
            "eta": data.Jet_eta,
            "phi": data.Jet_phi,
            "mass": data.Jet_mass,
            "jetId": data.Jet_jetId,
            "puId": data.Jet_puId,
            "area": data.Jet_area,
            "rawFactor": data.Jet_rawFactor,
            "nConstituents": data.Jet_nConstituents,
            "chHEF": data.Jet_chHEF,
            "neHEF": data.Jet_neHEF,
            "chEmEF": data.Jet_chEmEF,
            "neEmEF": data.Jet_neEmEF,
            "muEF": data.Jet_muEF,
            "nMuons": data.Jet_nMuons,
            "qgl": data.Jet_qgl,
            "hadronFlavour": data.Jet_hadronFlavour,
            "partonFlavour": data.Jet_partonFlavour,
            "bRegCorr": data.Jet_bRegCorr,
            "bRegRes": data.Jet_bRegRes,
            "genJetIdx": data.Jet_genJetIdx,
        },
        with_name="Momentum4D",
    )

    genjets = ak.zip(
        {
            "pt": data.GenJet_pt,
            "eta": data.GenJet_eta,
            "phi": data.GenJet_phi,
            "mass": data.GenJet_mass,
            "hadronFlavour": data.GenJet_hadronFlavour,
            "partonFlavour": data.GenJet_partonFlavour,
        },
        with_name="Momentum4D",
    )

    gen = ak.zip(
        {
            "pt": data.GenPart_pt,
            "eta": data.GenPart_eta,
            "phi": data.GenPart_phi,
            "mass": data.GenPart_mass,
            "pdgId": data.GenPart_pdgId,
        },
        with_name="Momentum4D",
    )

    # Parent of every GenPart (index -1 = no parent, clamped to 0 and masked below).
    mother_idx = data.GenPart_genPartIdxMother
    has_mother = mother_idx >= 0
    safe_mother = ak.where(has_mother, mother_idx, 0)
    mother_pdgid = ak.where(has_mother, data.GenPart_pdgId[safe_mother], 0)
    mother = gen[safe_mother]
    gen = ak.with_field(gen, mother.pt, "z_pt")
    gen = ak.with_field(gen, mother.mass, "z_mass")

    sel_jets = jets[
        (abs(jets.eta) < ETA_CUT)
        & (jets.jetId >= JET_ID_MIN)
        & ((jets.puId >= PUID_MIN) | (jets.pt >= PUID_PT_MAX))
    ]

    is_quark = (abs(gen.pdgId) >= 1) & (abs(gen.pdgId) <= 5)
    is_outgoing_hard = data.GenPart_status == HARD_OUTGOING_STATUS
    from_hard_process = (data.GenPart_statusFlags & (1 << 8)) > 0
    from_z = has_mother & (mother_pdgid == Z_PDGID)
    in_pt_window = (gen.pt > PARTON_PT_MIN) & (gen.pt < PARTON_PT_MAX)

    sel_partons = gen[
        is_quark & is_outgoing_hard & from_hard_process & from_z & in_pt_window
    ]

    pt_order = ak.argsort(sel_partons.pt, axis=1, ascending=False)
    sel_partons = sel_partons[pt_order[:, :2]]

    idx_jq = ak.argcartesian({"j": sel_jets, "q": sel_partons}, nested=True)
    pairs_jq = ak.cartesian({"j": sel_jets, "q": sel_partons}, nested=True)
    dR_jq = pairs_jq["j"].deltaR(pairs_jq["q"])
    best_jq = ak.argmin(dR_jq, axis=2, keepdims=True)
    j_best_dR = ak.fill_none(ak.flatten(dR_jq[best_jq], axis=2), 999.0)
    j_best_qidx = ak.fill_none(ak.flatten(idx_jq["q"][best_jq], axis=2), -1)

    idx_qj = ak.argcartesian({"q": sel_partons, "j": sel_jets}, nested=True)
    pairs_qj = ak.cartesian({"q": sel_partons, "j": sel_jets}, nested=True)
    dR_qj = pairs_qj["q"].deltaR(pairs_qj["j"])
    best_qj = ak.argmin(dR_qj, axis=2, keepdims=True)
    q_best_jidx = ak.fill_none(ak.flatten(idx_qj["j"][best_qj], axis=2), -1)

    jet_local_idx = ak.local_index(sel_jets, axis=1)
    safe_qidx = ak.where(j_best_qidx >= 0, j_best_qidx, 0)
    q_best_jidx_padded = ak.pad_none(q_best_jidx, 1, axis=1)
    gathered_jidx = q_best_jidx_padded[safe_qidx]
    mutual = (j_best_qidx >= 0) & ak.fill_none(gathered_jidx == jet_local_idx, False)

    match = mutual & (j_best_dR < DR_MATCH)

    mj = sel_jets[match]
    mq = sel_partons[j_best_qidx[match]]
    mdR = j_best_dR[match]

    n_genjet = ak.num(genjets, axis=1)
    gidx = mj.genJetIdx
    gj_valid = (gidx >= 0) & (gidx < n_genjet)
    safe_gidx = ak.where(gj_valid, gidx, 0)
    genjets_padded = ak.pad_none(genjets, 1, axis=1)
    gj = genjets_padded[safe_gidx]

    def flat(arr):
        return ak.to_numpy(ak.flatten(arr))

    def flat_masked_f32(values, valid):
        return ak.to_numpy(ak.flatten(ak.where(valid, values, np.nan))).astype(np.float32)

    def flat_masked_i32(values, valid):
        return ak.to_numpy(ak.flatten(ak.where(valid, values, -1))).astype(np.int32)

    stats = {
        "events": len(data),
        "events_with_two_z_daughters": int(ak.sum(ak.num(sel_partons, axis=1) == 2)),
    }
    n = int(ak.sum(ak.num(mj)))
    stats["pairs"] = n
    if n == 0:
        return pl.DataFrame(), stats

    def broadcast_event_field(evt_field):
        return flat(ak.broadcast_arrays(evt_field, mj.pt)[0])

    df = pl.DataFrame(
        {
            "event": broadcast_event_field(data.event).astype(np.int64),
            "run": broadcast_event_field(data.run).astype(np.int32),
            "luminosityBlock": broadcast_event_field(data.luminosityBlock).astype(np.int32),
            "pt_hat": broadcast_event_field(data.Generator_binvar).astype(np.float32),
            "generator_weight": broadcast_event_field(data.Generator_weight).astype(np.float32),
            # PSWeight title: [0] ISR=2 FSR=1; [1] ISR=1 FSR=2; [2] ISR=0.5 FSR=1; [3] ISR=1 FSR=0.5
            "ps_isr_up": broadcast_event_field(data.PSWeight[:, 0]).astype(np.float32),
            "ps_fsr_up": broadcast_event_field(data.PSWeight[:, 1]).astype(np.float32),
            "ps_isr_down": broadcast_event_field(data.PSWeight[:, 2]).astype(np.float32),
            "ps_fsr_down": broadcast_event_field(data.PSWeight[:, 3]).astype(np.float32),
            "pileup_nTrueInt": broadcast_event_field(data.Pileup_nTrueInt).astype(np.float32),
            "rho": broadcast_event_field(data.fixedGridRhoFastjetAll).astype(np.float32),
            "jet_pt": flat(mj.pt).astype(np.float32),
            "jet_eta": flat(mj.eta).astype(np.float32),
            "jet_phi": flat(mj.phi).astype(np.float32),
            "jet_mass": flat(mj.mass).astype(np.float32),
            "jet_energy": flat(mj.E).astype(np.float32),
            "jet_px": flat(mj.px).astype(np.float32),
            "jet_py": flat(mj.py).astype(np.float32),
            "jet_pz": flat(mj.pz).astype(np.float32),
            "jet_jetId": flat(mj.jetId).astype(np.int32),
            "jet_puId": flat(mj.puId).astype(np.int32),
            "jet_area": flat(mj.area).astype(np.float32),
            "jet_rawFactor": flat(mj.rawFactor).astype(np.float32),
            "jet_nConstituents": flat(mj.nConstituents).astype(np.int32),
            "jet_chHEF": flat(mj.chHEF).astype(np.float32),
            "jet_neHEF": flat(mj.neHEF).astype(np.float32),
            "jet_chEmEF": flat(mj.chEmEF).astype(np.float32),
            "jet_neEmEF": flat(mj.neEmEF).astype(np.float32),
            "jet_muEF": flat(mj.muEF).astype(np.float32),
            "jet_nMuons": flat(mj.nMuons).astype(np.int32),
            "jet_qgl": flat(mj.qgl).astype(np.float32),
            "jet_hadronFlavour": flat(mj.hadronFlavour).astype(np.int32),
            "jet_partonFlavour": flat(mj.partonFlavour).astype(np.int32),
            "jet_bRegCorr": flat(mj.bRegCorr).astype(np.float32),
            "jet_bRegRes": flat(mj.bRegRes).astype(np.float32),
            "has_genjet_match": flat(gj_valid),
            "genjet_pt": flat_masked_f32(gj.pt, gj_valid),
            "genjet_eta": flat_masked_f32(gj.eta, gj_valid),
            "genjet_phi": flat_masked_f32(gj.phi, gj_valid),
            "genjet_mass": flat_masked_f32(gj.mass, gj_valid),
            "genjet_hadronFlavour": flat_masked_i32(gj.hadronFlavour, gj_valid),
            "genjet_partonFlavour": flat_masked_i32(gj.partonFlavour, gj_valid),
            "parton_px": flat(mq.px).astype(np.float32),
            "parton_py": flat(mq.py).astype(np.float32),
            "parton_pz": flat(mq.pz).astype(np.float32),
            "parton_energy": flat(mq.E).astype(np.float32),
            "parton_pt": flat(mq.pt).astype(np.float32),
            "parton_eta": flat(mq.eta).astype(np.float32),
            "parton_phi": flat(mq.phi).astype(np.float32),
            "parton_mass": flat(mq.mass).astype(np.float32),
            "parton_pdgId": flat(mq.pdgId).astype(np.int32),
            "delta_R": flat(mdR).astype(np.float32),
            "z_pt": flat(mq.z_pt).astype(np.float32),
            "z_mass": flat(mq.z_mass).astype(np.float32),
            "source_file": pl.Series([fname] * n),
        }
    )
    return df, stats


def process_file(
    file_path: str,
    executor: concurrent.futures.Executor | None = None,
    chunk_events: int = CHUNK_EVENTS,
    max_events: int | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Convert one ROOT file chunk by chunk. A file that cannot be read is skipped."""
    fname = os.path.basename(file_path)
    frames: list[pl.DataFrame] = []
    totals = {"events": 0, "events_with_two_z_daughters": 0, "pairs": 0}
    try:
        with uproot.open(file_path) as f:
            tree = f["Events"]
            for data in tree.iterate(
                BRANCHES,
                step_size=chunk_events,
                entry_stop=max_events,
                decompression_executor=executor,
            ):
                df, stats = process_chunk(data, fname)
                for k, v in stats.items():
                    totals[k] += v
                if len(df):
                    frames.append(df)
    except Exception as e:
        print(f"  [SKIP] {fname}: {e}")
        return pl.DataFrame(), totals

    print(
        f"  {fname}: {totals['pairs']:,} matched parton-jet pairs "
        f"({totals['events_with_two_z_daughters']:,}/{totals['events']:,} events "
        f"with two Z daughters in the p_T window)"
    )
    return (pl.concat(frames) if frames else pl.DataFrame()), totals


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root_dir", default=DATA_DIR, help="directory with the Z ROOT files")
    ap.add_argument("--out", default=OUTPUT_PATH, help="output parquet")
    ap.add_argument("--max_files", type=int, default=None, help="convert only the first N files")
    ap.add_argument("--chunk_events", type=int, default=CHUNK_EVENTS)
    args = ap.parse_args()

    root_files = sorted(glob.glob(os.path.join(args.root_dir, "*.root")))
    if args.max_files is not None:
        root_files = root_files[: args.max_files]
    if not root_files:
        raise FileNotFoundError(f"No .root files found in: {args.root_dir}")
    print(f"Found {len(root_files)} ROOT file(s) to process.")

    out_path = args.out
    shard_dir = os.path.join(os.path.dirname(out_path) or ".", "_shards_zqq")
    os.makedirs(shard_dir, exist_ok=True)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count())
    shards = []
    total = 0
    for i, fp in enumerate(root_files, 1):
        df, _ = process_file(fp, executor, args.chunk_events)
        if len(df) == 0:
            continue
        sp = os.path.join(shard_dir, f"shard_{i:03d}.parquet")
        df.write_parquet(sp, compression="zstd", compression_level=3)
        shards.append(sp)
        total += len(df)
        del df
        print(f"  [{i}/{len(root_files)}] cumulative rows: {total:,}")

    if not shards:
        raise RuntimeError("No matched pairs found across all files.")

    lf = pl.scan_parquet(sorted(shards)).with_row_index("global_match_id")
    try:
        lf.sink_parquet(out_path, compression="zstd", compression_level=3)
    except Exception as e:
        print(f"  streaming sink unavailable ({e}); falling back to in-memory collect")
        lf.collect().write_parquet(out_path, compression="zstd", compression_level=3)

    for sp in shards:
        os.remove(sp)
    os.rmdir(shard_dir)

    # An event is identified by (run, luminosityBlock, event); a key shared by two files would
    # merge unrelated events and break the "exactly two jets" dijet rule.
    per_event = (
        pl.scan_parquet(out_path)
        .group_by(["run", "luminosityBlock", "event"])
        .agg(pl.len().alias("n"))
        .collect()
    )
    rows_per_event = per_event["n"].value_counts().sort("n")
    print("\nrows per event:", {int(a): int(b) for a, b in rows_per_event.iter_rows()})
    if per_event["n"].max() > 2:
        raise RuntimeError("an event key has more than two rows: duplicate (run, lumi, event) across files")

    n = pl.scan_parquet(out_path).select(pl.len()).collect().item()
    print(f"Done. Saved {n:,} parton-jet pairs to {out_path}")


if __name__ == "__main__":
    main()
