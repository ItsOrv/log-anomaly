import numpy as np
import pytest

from loganomaly.inject import inject, label_windows
from loganomaly.model import (
    TrainConfig,
    build_autoencoder,
    reconstruction_error,
    threshold_from_quantile,
    train,
)
from loganomaly.templates import mine_templates, to_template
from loganomaly.windows import WindowSpec, vectorise


def make_log(n=2000):
    lines = []
    for i in range(n):
        lines.append(f"2026-07-22 02:37:{i % 60:02d},059 httpx INFO GET https://api.example.com/v1/{i} 200")
        lines.append(f"worker: processed job {i} in {i % 40}ms")
        lines.append(f"heartbeat from 10.0.0.{i % 12} ok")
    return lines


def test_masking_removes_the_variable_parts():
    left = to_template("Connected to 149.154.167.51:443 in 12ms")
    right = to_template("Connected to 149.154.175.53:443 in 900ms")
    assert left == right


def test_masking_hides_a_bot_token():
    line = 'HTTP Request: POST https://api.telegram.org/bot8642437331:AAG8SKu4R3a2VoJAu7cBQE3j/getUpdates "200 OK"'
    template = to_template(line)
    assert "AAG8SKu4R3a2VoJAu7cBQE3j" not in template
    assert "8642437331" not in template


@pytest.mark.parametrize(
    "line,expected",
    [
        ("user a1b2c3d4-e5f6-7890-abcd-ef1234567890 joined", "<UUID>"),
        ("mail to ops@example.com bounced", "<EMAIL>"),
        ("mac 52:54:00:ea:44:3c seen", "<MAC>"),
        ("reading /var/lib/postgresql/data/base", "<PATH>"),
    ],
)
def test_each_mask_fires(line, expected):
    assert expected in to_template(line)


def test_mining_keeps_frequent_templates_only():
    lines = make_log(50) + ["a one-off line that appears exactly once"]
    index = mine_templates(lines, min_count=5)

    assert index.size >= 1
    assert all(index.counts[t] >= 5 for t in index.templates)
    assert index.position("a one-off line that appears exactly once") == -1


def test_vectorise_shape_and_normalisation():
    lines = make_log(400)
    index = mine_templates(lines, min_count=5)
    x = vectorise(lines, index, WindowSpec(size=100, stride=50))

    assert x.shape[1] == index.size + 1
    # Every line lands in exactly one column, so the row sums to one.
    np.testing.assert_allclose(x.sum(axis=1), 1.0, atol=1e-5)


def test_unknown_column_counts_unseen_templates():
    lines = make_log(200)
    index = mine_templates(lines, min_count=5)

    novel = ["kernel: something nobody has ever logged before"] * 100
    x = vectorise(lines[:100] + novel, index, WindowSpec(size=100, stride=100))

    assert x[0, -1] < 0.2
    assert x[-1, -1] > 0.8


def test_vectorise_rejects_a_short_log():
    index = mine_templates(make_log(100), min_count=5)
    with pytest.raises(ValueError, match="at least"):
        vectorise(["one line"], index, WindowSpec(size=200, stride=100))


@pytest.mark.parametrize("field,value", [("size", 1), ("stride", 0)])
def test_window_spec_validates(field, value):
    with pytest.raises(ValueError, match=field):
        WindowSpec(**{field: value})


def test_injection_lengthens_the_log_and_records_offsets():
    lines = make_log(400)
    result = inject(lines, seed=0, count=3, span=50)

    assert result.injections
    assert len(result.lines) >= len(lines)
    for injection in result.injections:
        assert 0 <= injection.start_line < len(result.lines)


def test_injection_covers_all_three_kinds():
    result = inject(make_log(600), seed=1, count=6, span=60)
    kinds = {injection.kind for injection in result.injections}
    assert kinds == {"novel", "burst", "silence"}


def test_labels_mark_windows_overlapping_an_injection():
    result = inject(make_log(400), seed=0, count=3, span=50)
    labels = label_windows(40, result.injections, window_size=100, stride=100)

    assert len(labels) == 40
    assert sum(labels) > 0
    assert set(labels) <= {0, 1}


def test_autoencoder_output_matches_input_width():
    model = build_autoencoder(24, TrainConfig())
    assert model.output_shape[-1] == 24


def test_model_reconstructs_what_it_trained_on_better_than_noise():
    rng = np.random.default_rng(0)
    normal = np.abs(rng.normal(0.1, 0.01, size=(300, 12))).astype(np.float32)
    model, _ = train(normal, TrainConfig(epochs=30, seed=0))

    strange = np.abs(rng.normal(0.8, 0.05, size=(50, 12))).astype(np.float32)
    assert reconstruction_error(model, strange).mean() > reconstruction_error(model, normal).mean()


def test_threshold_tracks_the_quantile():
    errors = np.linspace(0, 1, 1001)
    assert threshold_from_quantile(errors, 0.99) == pytest.approx(0.99, abs=0.01)
