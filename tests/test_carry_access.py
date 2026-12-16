import numpy as np
import pytest
from experiments.arithmetic.anchor_sweep import trial
from experiments.arithmetic.carry_access import trial as scalar
from neural_circuits.hybrid import anchored, signed_count


@pytest.mark.parametrize("case", ["cin","add","invert","sub","mode","constants","one_error"])
@pytest.mark.parametrize("method", ["signed","anchor"])
def test_word_miter(case, method):
    assert trial(8, 31, 2048, case, method=method)["status"] == "unsat"


@pytest.mark.parametrize("w", range(2, 9))
def test_swap_probability(w):
    # All A,B, including swaps where a0=a1.
    a = np.arange(1 << w)[:,None]
    b = np.arange(1 << w)[None,:]
    swap = a ^ (3 * ((a ^ (a >> 1)) & 1))
    for h in range(2, w+1):
        assert np.mean(((a+b) >> h) != ((swap+b) >> h)) == 2.**(-h-1)
    for start in range(w-1):
        swapped = a ^ ((((a >> start) ^ (a >> (start+1))) & 1)*(3 << start))
        diff = (a+b) ^ (swapped+b)
        assert np.any(diff >> w)
        for gap in range(2,w-start+1):
            visible = ~(((1 << gap)-1) << start)
            assert np.mean((diff & visible) != 0) == 2.**(-gap-1)


def test_signed_random_literals_adversarial_labels():
    rng = np.random.default_rng(79)
    X = rng.integers(0,2,(512,25),dtype=np.uint8)
    L = X ^ rng.integers(0,2,25,dtype=np.uint8)
    weights = 1 << np.arange(12)
    val = (L[:,:12]+L[:,12:24]) @ weights + L[:,-1]
    Y = ((val[:,None] >> np.arange(13)) & 1).astype(np.uint8)
    Y ^= rng.integers(0,2,13,dtype=np.uint8)
    Y = Y[:,rng.permutation(13)]
    dirty = Y.copy()
    dirty[0] ^= 1
    for learner in (anchored, signed_count):
        model = learner.fit(X, dirty)
        assert np.array_equal(model.predict(X), Y)


def test_missing_sums_and_scalar():
    assert trial(8, 11, 8192, hidden=4)["status"] == "unsat"
    assert scalar(8, 11, True, batch=2048)["exact"]


@pytest.mark.parametrize("learner", [anchored, signed_count])
def test_invalid(learner):
    with pytest.raises(ValueError):
        learner.fit([[1,2]], [[0]])
