import numpy as np

from genetools.io.omega import read_omega


def test_unconverged_row_is_treated_as_absent(tmp_path):
    (tmp_path / "omega.dat").write_text("  0.437     0.000     0.000\n")
    assert read_omega(tmp_path, ".dat") is None


def test_converged_rows_are_kept(tmp_path):
    (tmp_path / "omega.dat").write_text("  0.437     0.000     0.000\n  0.612     0.769    -0.128\n")
    monitor = read_omega(tmp_path, ".dat")
    assert np.allclose(monitor["ky"], [0.612])
    assert np.allclose(monitor["gamma"], [0.769])
    assert np.allclose(monitor["omega"], [-0.128])
