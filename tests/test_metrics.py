"""Hand-worked tests for the metrics module.

Every formula used in the project is verified here on tiny arrays whose
answer we compute by hand, so that the rest of the code can trust the
implementations.
"""
import math
import numpy as np

from src.metrics import mse, psnr, iou, count_error, precision_recall_f1


def test_mse():
    a = np.array([[0, 255], [10, 20]], dtype=np.uint8)
    b = np.array([[0, 0], [10, 25]], dtype=np.uint8)
    # diffs^2 = [[0, 65025], [0, 25]] -> mean = (65025 + 25) / 4 = 16262.5
    assert math.isclose(mse(a, b), 16262.5)


def test_psnr():
    a = np.zeros((2, 2), dtype=np.uint8)
    b = np.full((2, 2), 255, dtype=np.uint8)
    # MSE = 255^2 = 65025 -> PSNR = 10*log10(255^2 / 255^2) = 0 dB
    assert math.isclose(psnr(a, b), 0.0)
    # identical images -> inf
    assert math.isinf(psnr(a, a))


def test_iou():
    a = np.array([[1, 1, 0, 0]], dtype=np.uint8)
    b = np.array([[1, 0, 0, 0]], dtype=np.uint8)
    # inter = 1, union = 2 -> IoU = 0.5
    assert math.isclose(iou(a, b), 0.5)
    # both empty -> 1.0 by convention
    assert iou(np.zeros((3, 3)), np.zeros((3, 3))) == 1.0


def test_count_error():
    assert count_error(5, 3) == 2
    assert count_error(3, 5) == 2
    assert count_error(0, 0) == 0


def test_precision_recall_f1():
    pred = np.array([[1, 1, 0, 0, 1]], dtype=np.uint8)
    gt = np.array([[1, 0, 0, 0, 0]], dtype=np.uint8)
    # tp=1, fp=2, fn=0 -> prec=1/3, rec=1, f1=0.5
    p, r, f = precision_recall_f1(pred, gt)
    assert math.isclose(p, 1 / 3)
    assert math.isclose(r, 1.0)
    assert math.isclose(f, 0.5)


if __name__ == "__main__":
    # Run as a plain script so it works without pytest on a fresh Colab.
    test_mse(); print("mse ok")
    test_psnr(); print("psnr ok")
    test_iou(); print("iou ok")
    test_count_error(); print("count_error ok")
    test_precision_recall_f1(); print("precision_recall_f1 ok")
