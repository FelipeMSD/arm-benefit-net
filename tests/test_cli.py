"""End-to-end test of the `armbenefit` CLI on a tiny synthetic trial (the same steps the Nextflow pipeline runs)."""

import json

import pandas as pd

from armbenefit.cli import main


def test_cli_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    main(["synthetic", "--prefix", "trial", "--n", "120", "--n-genes", "60", "--seed", "1"])
    main(["prepare", "--id", "t", "--format", "tidy", "--expression", "trial.expression.tsv.gz",
          "--clinical", "trial.clinical.csv"])
    assert json.loads((tmp_path / "t.prepare.json").read_text())["n_patients"] == 120
    checks = pd.read_csv(tmp_path / "t.checksums.tsv", sep="\t")
    assert checks.sha256.str.len().eq(64).all()

    main(["summary", "--id", "t", "--clinical", "t.clinical.csv", "--expression", "t.expression.tsv.gz",
          "--outdir", "summary"])
    assert (tmp_path / "summary" / "fig1_cohort_mqc.png").exists()

    models = ["Clinical-LR", "Ridge-S", "ArmNet"]
    for fold in range(2):
        main(["benchmark", "--id", "t", "--clinical", "t.clinical.csv", "--expression", "t.expression.tsv.gz",
              "--rep", "0", "--fold", str(fold), "--n-splits", "2", "--top-k", "30", "--no-tune",
              "--models", *models])
    oofs = sorted(str(p) for p in tmp_path.glob("t.rep0_fold*.oof.csv.gz"))
    assert len(oofs) == 2
    oof = pd.concat(pd.read_csv(f, index_col=0) for f in oofs)
    assert oof.index.nunique() == 120                 # every patient predicted exactly once per model
    assert set(oof.model) == set(models)

    main(["evaluate", "--oof", *oofs, "--outdir", "eval", "--n-boot", "50"])
    t2 = pd.read_csv(tmp_path / "eval" / "table2_prediction.csv")
    assert list(t2.model) == models and t2.auc.between(0, 1).all()
    for f in ("table3_benefit.csv", "table4_policy.csv", "fig3_benefit_mqc.png", "table2_prediction_mqc.tsv"):
        assert (tmp_path / "eval" / f).exists()
