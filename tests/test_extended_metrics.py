"""Hand-calculated confusion matrix and empty-mask conventions."""
import numpy as np
import pytest
from src.metrics import segmentation_metrics,compute_iou,compute_dice


def test_manual_confusion():
    pred=np.array([[1,1,1],[0,0,0]],dtype=np.uint8)
    gt=np.array([[1,0,0],[1,0,0]],dtype=np.uint8)
    m=segmentation_metrics(pred,gt)
    assert (m['tp'],m['fp'],m['fn'],m['tn'])==(1,2,1,2)
    assert m['iou']==.25 and m['dice']==.4
    assert m['precision']==1/3 and m['recall']==.5
    assert m['false_positive_rate']==.5 and m['false_negative_rate']==.5


@pytest.mark.parametrize('seed',range(10))
def test_shared_metric_consistency(seed):
    rng=np.random.default_rng(seed)
    a=(rng.random((21,19))>.95).astype(np.uint8)
    b=(rng.random(a.shape)>.92).astype(np.uint8)
    m=segmentation_metrics(a,b)
    assert m['iou']==compute_iou(a,b)
    assert m['dice']==compute_dice(a,b)


def test_empty_metrics():
    a=np.zeros((3,3),np.uint8)
    m=segmentation_metrics(a,a)
    assert m['iou']==m['dice']==m['precision']==m['recall']==1
