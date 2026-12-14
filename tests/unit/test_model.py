import numpy as np
import pytest
import tensorflow as tf

from taxieta.config import load_params
from taxieta.features import FeatureBuilder
from taxieta.models.data import frame_to_dataset, split_xy
from taxieta.models.model import WarmupCosine, build_model, compile_model
from taxieta.models.packaging import export_saved_model

P = load_params()
CAT, NUM, TARGET = P["features"]["categorical"], P["features"]["numeric"], P["features"]["target"]


@pytest.fixture(scope="module")
def featurised(clean_frame, zones):
    fb = FeatureBuilder(zones).fit(clean_frame)
    return fb.transform(clean_frame).assign(**{TARGET: clean_frame[TARGET].to_numpy()})


@pytest.fixture(scope="module")
def model(featurised):
    vocab = {c: sorted(featurised[c].astype(str).unique()) for c in CAT}
    x, _ = split_xy(featurised, CAT, NUM, None)
    m = build_model(
        vocab,
        NUM,
        x,
        P["model"]["embedding_dims"],
        hidden_units=32,
        residual_blocks=2,
        target_log_mean=float(np.log(featurised[TARGET]).mean()),
    )
    return compile_model(m, 1e-3, 1e-4, 5.0)


def test_forward_pass_shape_and_positive(model, featurised):
    x, _ = split_xy(featurised.head(64), CAT, NUM, None)
    y = model.predict(x, verbose=0)
    assert y.shape == (64,)
    assert (y > 0).all()


def test_initial_prediction_is_geometric_mean(model, featurised):
    """Zero-init head: an untrained net predicts exp(mean log duration) for every trip."""
    x, _ = split_xy(featurised.head(512), CAT, NUM, None)
    pred = model.predict(x, verbose=0)
    expected = np.exp(np.log(featurised[TARGET]).mean())
    np.testing.assert_allclose(pred, expected, rtol=1e-3)


def test_unseen_zone_maps_to_oov_not_error(model, featurised):
    x, _ = split_xy(featurised.head(2), CAT, NUM, None)
    x["pu_location_id"] = np.array(["99999", "unknown"], dtype=object)
    assert np.isfinite(model.predict(x, verbose=0)).all()


def test_one_epoch_reduces_loss(model, featurised):
    ds = frame_to_dataset(featurised, CAT, NUM, TARGET, batch_size=1024, shuffle=True)
    before = model.evaluate(ds, verbose=0, return_dict=True)["loss"]
    model.fit(ds, epochs=2, verbose=0)
    after = model.evaluate(ds, verbose=0, return_dict=True)["loss"]
    assert after < before


def test_saved_model_signature_matches_keras(model, featurised, tmp_path):
    path = export_saved_model(model, tmp_path / "sm", CAT, NUM)
    fn = tf.saved_model.load(str(path)).signatures["serving_default"]
    x, _ = split_xy(featurised.head(16), CAT, NUM, None)
    tf_out = fn(**{k: tf.constant(v.astype(str) if k in CAT else v) for k, v in x.items()})["duration_min"].numpy()
    np.testing.assert_allclose(tf_out, model.predict(x, verbose=0), rtol=1e-4)


def test_warmup_cosine_schedule():
    s = WarmupCosine(1e-3, warmup_steps=10, total_steps=110)
    assert float(s(0)) == 0.0
    assert float(s(10)) == pytest.approx(1e-3, rel=1e-3)
    assert float(s(110)) == pytest.approx(5e-5, rel=1e-2)
    assert float(s(60)) < float(s(20))
