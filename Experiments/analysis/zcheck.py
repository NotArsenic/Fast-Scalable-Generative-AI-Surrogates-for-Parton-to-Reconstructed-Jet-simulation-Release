"""
Z0: record check of the Z -> qq sample (CERN Open Data recid 74912) against the
QCD training sample (recid 63168), from the records' metadata only (no data file
is downloaded).

Required: a ZJetsToQQ HT-binned sample whose dataset path contains the QCD
sample's campaign and global tag (RunIISummer20UL16NanoAODv9-106X_mcRun2_
asymptotic_v17), not an APV / preVFP one. Also compared: run period, conditions
named in the methodology, pileup premix.
"""

from __future__ import annotations

import re

from .census import fetch_record
from .common import OUT, Numbers, src, write_json

Z_RECID, QCD_RECID = 74912, 63168
CAMPAIGN = "RunIISummer20UL16NanoAODv9-106X_mcRun2_asymptotic_v17"
PATH = OUT / "z" / "z0_record_check.json"


def _summary(r: dict) -> dict:
    roots = [f for f in r["files"] if (f["filename"] or "").endswith(".root")]
    sizes = sorted(f["size"] for f in roots)
    name = r["primary_dataset"]
    ht = re.search(r"HT-(\d+)to(\d+|Inf)", name)
    gen = re.sub(r"^13TeV[-_]", "", name.split("_")[-1])
    return dict(recid=r["recid"], dataset=f"{name}/{r['processed_dataset']}/{r['data_tier']}",
                primary_dataset=name, processed_dataset=r["processed_dataset"], run_period=r["run_period"],
                conditions_in_methodology=r["conditions_in_methodology"], generator=gen,
                ht_range_gev=None if ht is None else [int(ht.group(1)), None if ht.group(2) == "Inf" else int(ht.group(2))],
                n_files=len(roots), n_events=(r["distribution"] or {}).get("number_events"),
                size_bytes=(r["distribution"] or {}).get("size"),
                file_size_bytes=dict(min=sizes[0], median=sizes[len(sizes) // 2], max=sizes[-1]) if sizes else None,
                pileup_premix=[p["dataset"] for p in r["pileup_premix"]])


def item_z0(numbers: Numbers) -> None:
    numbers.clear_item("z0")
    z, q = _summary(fetch_record(Z_RECID)), _summary(fetch_record(QCD_RECID))
    checks = dict(
        zjets_to_qq_ht_binned=z["primary_dataset"].startswith("ZJetsToQQ_HT-"),
        campaign_and_global_tag_in_path=CAMPAIGN in z["processed_dataset"],
        not_apv_or_previfp=not re.search(r"APV|preVFP", z["dataset"]),
        same_campaign_as_qcd=CAMPAIGN in q["processed_dataset"],
        same_run_period=z["run_period"] == q["run_period"],
        same_conditions_in_methodology=z["conditions_in_methodology"] == q["conditions_in_methodology"],
        same_pileup_premix=z["pileup_premix"] == q["pileup_premix"],
    )
    passed = all(checks.values())
    write_json(PATH, dict(
        generated_by="Experiments/run_analysis.py --item z0",
        requirement=(f"ZJetsToQQ HT-binned, dataset path containing {CAMPAIGN} (the QCD sample's), not APV/preVFP"),
        z=z, qcd=q, checks=checks, passed=passed,
        differences=[f"processed-dataset version: Z {z['processed_dataset'].rsplit('-', 1)[-1]}, "
                     f"QCD {q['processed_dataset'].rsplit('-', 1)[-1]}",
                     f"generator: Z {z['generator']}, QCD {q['generator']}",
                     f"Z covers one HT bin only: {z['ht_range_gev']} GeV"]))
    numbers.add("Z.Z0.passed", passed, item="z0", sources=[src(PATH, "passed")],
                note="; ".join(k for k, v in checks.items() if not v) or "every check passed")
    for k in ("n_files", "n_events", "size_bytes"):
        numbers.add(f"Z.Z0.{k}", z[k], item="z0", sources=[src(PATH, f"z.{k}")], unit=k.split("_")[-1])
    print(f"[z0] {z['dataset']}: {'PASSED' if passed else 'FAILED'} {checks}")
