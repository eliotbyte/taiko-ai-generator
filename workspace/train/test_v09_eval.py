"""Tests for v0.9 event validation metrics."""
from __future__ import annotations
import sys
from pathlib import Path
import torch
_WS=Path(__file__).resolve().parents[1]
if str(_WS) not in sys.path: sys.path.insert(0,str(_WS))
from train.v09_eval import event_metrics
from train.v09_tokens import V09_TOK_DON, V09_TOK_KA

def test_event_metrics_reports_perfect_don_ka_f1():
 logits=torch.full((1,2,69),-8.0)
 logits[0,0,V09_TOK_DON]=8; logits[0,1,V09_TOK_KA]=8
 result=event_metrics(logits,torch.tensor([[V09_TOK_DON,V09_TOK_KA]]),torch.ones(1,2))
 assert result["token_accuracy"]==1.0
 assert result["type_macro_f1"]==1.0


def test_event_metrics_ignores_masked_padding_tokens():
 logits=torch.full((1,3,69),-8.0)
 logits[0,0,V09_TOK_DON]=8
 logits[0,1,0]=8  # deliberately wrong PAD prediction; must be ignored
 logits[0,2,0]=8
 result=event_metrics(logits,torch.tensor([[V09_TOK_DON,0,0]]),torch.tensor([[1.0,0.0,0.0]]))
 assert result["token_accuracy"]==1.0
 assert result["type_macro_f1"]==0.5  # DON correct, KA absent from both target/pred


def test_event_metrics_exposes_single_type_collapse_as_zero_entropy():
 logits=torch.full((1,2,69),-8.0)
 logits[:,:,V09_TOK_DON]=8
 result=event_metrics(logits,torch.tensor([[V09_TOK_DON,V09_TOK_KA]]),torch.ones(1,2))
 assert result["type_entropy"] < 1e-6
 assert result["type_macro_f1"] < 0.5


def test_event_metrics_entropy_is_log_two_for_balanced_types():
 logits=torch.full((1,2,69),-8.0)
 logits[0,0,V09_TOK_DON]=8; logits[0,1,V09_TOK_KA]=8
 result=event_metrics(logits,torch.tensor([[V09_TOK_DON,V09_TOK_KA]]),torch.ones(1,2))
 assert abs(result["type_entropy"]-0.693147) < 1e-4
