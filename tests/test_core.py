"""Çekirdek davranış testleri:  pytest -q"""
import numpy as np
import pytest

from otsentinel.alerts import build_incidents, segments
from otsentinel.assets import TAG_NAMES, TAGS
from otsentinel.attacks import DT, TECHNIQUES, build_scenarios
from otsentinel.evaluate import eval_mask, evaluate
from otsentinel.features import FeatureBuilder, base_tag
from otsentinel.plant import STEPS_PER_DAY, simulate


@pytest.fixture(scope="module")
def normal():
    return simulate(2, seed=7)


def test_simulation_is_deterministic(normal):
    again = simulate(2, seed=7)
    assert np.array_equal(normal[TAG_NAMES].to_numpy(), again[TAG_NAMES].to_numpy())
    assert not np.array_equal(normal[TAG_NAMES].to_numpy(), simulate(2, seed=8)[TAG_NAMES].to_numpy())


def test_normal_data_has_no_attacks_and_expected_shape(normal):
    assert len(normal) == 2 * STEPS_PER_DAY
    assert normal["attack"].sum() == 0
    assert not normal[TAG_NAMES].isna().any().any()
    assert normal["NET_BS1_ProgDL"].sum() == 0           # normalde program indirme yok


def test_process_stays_in_physical_range(normal):
    prod = normal[normal["MES_Running"] == 1]
    assert 150 < prod["PO1_Temp"].min() and prod["PO1_Temp"].max() < 200
    assert 6.0 < normal["UT_AirPressure"].min() and normal["UT_AirPressure"].max() < 7.1
    assert prod["BS1_TipTemp"].max() < 100               # kilitleme sınırı 140 °C'ye yaklaşmaz


def test_scenarios_are_labelled_and_mapped():
    sc = build_scenarios(0)
    assert len({s.sid for s in sc}) == len(sc) == 11
    assert all(s.technique in TECHNIQUES for s in sc)
    df = simulate(5, seed=3, scenarios=sc)
    for k, s in enumerate(sc):
        assert (df["attack_id"].iloc[s.i0:s.i1] == k).all()
    assert df["attack"].sum() == sum(s.i1 - s.i0 for s in sc)


def test_stealth_weld_attack_keeps_reported_current_nominal():
    sc = [s for s in build_scenarios(0) if s.kind == "weld_calib"]
    clean, hit = simulate(1, seed=5), simulate(1, seed=5, scenarios=sc)
    w = slice(sc[0].i0 + 60, sc[0].i1)
    # raporlanan akım değişmez, ama uç sıcaklığı (fizik) belirgin düşer
    assert abs(clean["BS1_WeldCurrent"].iloc[w].mean() - hit["BS1_WeldCurrent"].iloc[w].mean()) < 0.05
    assert clean["BS1_TipTemp"].iloc[w].mean() - hit["BS1_TipTemp"].iloc[w].mean() > 5


def test_features_are_causal_and_named_after_known_tags(normal):
    fb = FeatureBuilder().fit(normal, np.ones(len(normal), bool))
    F = fb.transform(normal)
    assert not F.isna().any().any()
    assert all(base_tag(c) in TAGS for c in F.columns)
    # nedensellik: geleceği değiştirmek geçmiş öznitelikleri değiştirmemeli
    cut = len(normal) // 2
    mod = normal.copy()
    mod.loc[mod.index[cut:], "PO1_Temp"] += 50
    assert np.allclose(F.iloc[:cut].to_numpy(), fb.transform(mod).iloc[:cut].to_numpy())


def test_invariant_miner_finds_force_pressure_relation(normal):
    fb = FeatureBuilder().fit(normal, np.ones(len(normal), bool))
    tbl = fb.miner.table.set_index("hedef")
    assert tbl.loc["BS1_WeldForce", "secildi"]
    assert "UT_AirPressure" in tbl.loc["BS1_WeldForce", "aciklayanlar"]


def test_segments_and_evaluate():
    assert segments(np.array([0, 1, 1, 0, 1], bool)) == [(1, 3), (4, 5)]
    n = 2000
    y, aid = np.zeros(n, int), np.full(n, -1)
    y[500:600], aid[500:600] = 1, 0
    score = np.zeros(n); score[520:600] = 5
    res, delays = evaluate(score, 1.0, y, aid, eval_mask(aid, warmup_s=0))
    assert res["precision"] == 1 and res["recall"] == pytest.approx(0.8)
    assert delays[0] == 20 * DT and res["attacks_detected"] == 1


def test_incident_attribution_points_to_deviating_asset():
    feats = ["PO1_Temp|inv", "AS1_Torque|raw", "NET_BS1_ProgDL|sum"]
    n = 1000
    X, score = np.zeros((n, 3)), np.zeros(n)
    X[400:460, 0], score[400:460] = 20, 3
    ts = np.arange(n).astype("datetime64[s]")
    inc = build_incidents(score, 1.0, X, feats, ts, warmup_s=0)
    assert len(inc) == 1 and inc[0]["asset"] == "PLC_PO1"
    assert inc[0]["techniques"][0]["id"] == "T0856"


def test_live_scoring_matches_batch_scoring(normal):
    """Akış (canlı) kipinde üretilen skorlar toplu skorlamayla aynı olmalı."""
    from otsentinel.live import LiveMonitor
    from otsentinel.sentinel import ENSEMBLE, Config, Sentinel
    val = np.arange(len(normal)) >= STEPS_PER_DAY                      # 2. gün yalnız eşik için
    cfg = Config(detectors=("zscore", "invariant", "pca"), ensemble=("invariant", "pca"))
    s = Sentinel(cfg).fit(normal, val)
    part = normal.iloc[9000:9600].reset_index(drop=True)              # üretim saatlerinden 50 dk
    batch = s.score(part)[0][ENSEMBLE] / s.thresholds()[ENSEMBLE]
    mon = LiveMonitor(s)
    live = np.concatenate([mon.push(part.iloc[i:i + 6]) for i in range(0, len(part), 6)])
    assert np.allclose(live[300:], batch[300:], atol=1e-6)            # tampon dolduktan sonra birebir
