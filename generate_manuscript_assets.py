"""Build manuscript tables from archived records and the saved diagnostic replay."""
import argparse
import json
from pathlib import Path

from make_assets import ci, plot, records, table


ROOT = Path(__file__).resolve().parent
NAMES = {"ChestX initial": "ChestX I", "ChestX repeat": "ChestX II",
         "ChestX encoder check": "ChestX III"}


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf8"))


def tables(destination):
    panels = read("evidence/panels.json")
    replay = read("effects.json")
    diagnostic = read("prediction_diagnostics.json")
    eligible = read("source_eligibility.json")
    summary = read("identity.json")
    formal = read("evidence/chest_calibration_formal.json")
    coverage, rows, alternate, flips, aligned = [], [], [], [], []
    for panel in panels:
        domain = panel["domain"]
        name = NAMES.get(panel["name"], panel["name"])
        coverage.append([name, panel["origin"], "Matched evaluation",
                         str(panel["test_support"]), str(panel["test_query"])])
        for path in panel["results"]:
            data = read("evidence/" + path)
            cell = data["formal"]["domains"][domain]
            effects = dict(zip(data["formal"]["columns"], zip(cell["contrasts"], cell["ci"])))
            matched = data.get("matched", {}).get("external_pp")
            model = data["model"].replace(" visual", "")
            delta_v = cell["diagnostics"]["leaky_support_gain_pp"]
            delta_q = cell["diagnostics"]["leaky_external_gain_pp"]
            excess = effects["matched_leakage_excess_pp"]
            assert abs(delta_v - delta_q - excess[0]) < 1e-9
            if matched is not None:
                assert abs(matched["point"] - delta_q) < 1e-9
                assert max(abs(x) for x in matched["ci"]) < 1 and excess[1][0] > 5
            rows.append([name, model, f"{cell['top1_pct']:.2f}", f"{delta_v:.2f}",
                         ci(matched["point"], matched["ci"], 2) if matched else f"{delta_q+0.0:.2f}",
                         ci(*excess, 2)])
            key = panel["name"] + " / " + data["model"]
            alternate.append([name, model] + [ci(replay[key][method]["excess"]["point"],
                                                  replay[key][method]["excess"]["ci"], 2)
                                              for method in ("nearest", "prototype")])
            rate = diagnostic[key]["packet"]
            flips.append([name, model] + [f"{rate[k]:.2f}" for k in
                                          ("wrong_to_right", "right_to_wrong", "label_changed")])
            subset = rate.get("eligibility_matched")
            if subset is not None:
                aligned.append([name, model, str(eligible["domains"][domain]["eligible"]),
                                ci(subset["query"]["point"], subset["query"]["ci"], 2),
                                ci(subset["excess"]["point"], subset["excess"]["ci"], 2)])
    known = read("evidence/chest_calibration_config.json")
    assert formal["query_patients"] == 240 and known["groups_per_class"] == 4
    coverage.append(["ChestX calibration", "Patient", "Calibration only", "60", "240"])
    assert abs(formal["brier"]["local_only"] - summary["target_only"]) < 1e-12
    assert abs(formal["brier"]["v4_fixed_transfer"] - summary["transfer"]) < 1e-12
    text = {
        "panel_table.tex": table(
            "Evaluation cohorts. Support counts are distinct sources across 64 episodes. Each full episode uses four sources and eight images per class. The matched contrast uses three sources and five images per class.",
            "tab:panels", "lllrr", ["Panel", "Source", "Purpose", "Support", "Query"], coverage),
        "primary.tex": table(
            r"Original packet classifier. Top-1 (\%) uses four sources and eight images per class. Changes and excess (pp) use three sources and five images per class. Query intervals are reported for the six prespecified follow-up combinations. All brackets give paired 95\% intervals.",
            "tab:primary", "llrrrr", ["Panel", "Encoder", "Top-1", r"$\Delta_V$", r"$\Delta_Q$", r"$E$"], rows),
        "readout.tex": table(
            r"Post hoc sensitivity to the readout. Each estimate is the excess validation gain in percentage points with a paired 95\% interval. Inputs match Table~\ref{tab:primary}.",
            "tab:readout", "llrr", ["Panel", "Encoder", "Nearest neighbour", "Cosine prototype"], alternate),
        "identity_table.tex": table(
            "Probability scores on the independent five-class ChestX panel. All rows use the same 240 queries. Lower Brier is better.",
            "tab:identity", "llr", ["Predictor", "Role in the evaluation", "Brier"],
            [[label, role, f"{summary[key]:.6f}"] for label, role, key in
             [("Unmodified probabilities", "Retrospective identity control", "identity"),
              ("Uniform probabilities", "Theoretical reference", "uniform"),
              ("Target-only selection", "Prespecified comparison", "target_only"),
              ("Frozen transfer", "Prespecified comparator", "transfer")]]),
        "paired_diagnostics.tex": table(
            r"Post hoc independent-query changes for the packet classifier. Entries are percentages of paired predictions when switching from replace to retain, averaged over outer folds, episodes and queries.",
            "tab:transitions", "llrrr", ["Panel", "Encoder", "Wrong to right", "Right to wrong", "Label changes"], flips),
        "eligible_diagnostics.tex": table(
            r"Post hoc restriction of independent queries to sources with a second qualified same-class view. Results reweight the five classes equally. Effects are in pp with paired 95\% intervals. The original validation cohort is fixed.",
            "tab:eligible", "llrrr", ["Panel", "Encoder", "Sources", r"$\Delta_Q$", r"$E$"], aligned),
    }
    adapter = read("adapter/results.json")
    stats = []
    for key, title in (("adapter", "HOSO-Adapter"), ("packet", "Packet classifier")):
        row = adapter[key]
        stats.append([title, " / ".join(f"{v:.2f}" for v in row["query_pct_retain_replace"])]
                     + [ci(row[k]["point"], row[k]["ci"], 2)
                        for k in ("validation", "query", "excess")])
    text["adapter_table.tex"] = table(
        r"New COCO panel with 240 eligible independent photographs. Query top-1 (\%) lists the retain and replace arms. The signed changes and excess are in pp with paired 95\% intervals.",
        "tab:adapter", "lrrrr",
        ["Classifier", "Query top-1", r"$\Delta_V$", r"$\Delta_Q$", r"$E$"], stats)
    for name, contents in text.items():
        (destination / name).write_text(contents, encoding="utf8")
    return records(ROOT, panels)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--figure", action="store_true")
    args = cli.parse_args()
    destination = ROOT / "manuscript"
    rows = tables(destination)
    if args.figure:
        plot(destination, rows)
