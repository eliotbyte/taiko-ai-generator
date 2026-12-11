"""Production-smoke contracts for v0.9 decoding, loss, and checkpoint score."""
from __future__ import annotations
import sys
from pathlib import Path
import torch
_WS=Path(__file__).resolve().parents[1]
if str(_WS) not in sys.path: sys.path.insert(0,str(_WS))
from train.v09_grammar import apply_v09_grammar_mask
from train import v09_model
from train.v09_model import V09EventModel,v09_loss_parts
from train.train_v09 import deploy_score
from train.v09_tokens import V09_TOK_BOS,V09_TOK_DON,V09_TOK_EOS,V09_TOK_GAP_BASE,V09_TOK_KA

def test_grammar_after_bos_allows_gap_not_eos_or_hit():
 logits=torch.zeros(1,69); out=apply_v09_grammar_mask(logits,torch.tensor([V09_TOK_BOS]))
 assert out[0,V09_TOK_DON] < -1e8 and out[0,V09_TOK_KA] < -1e8
 assert out[0,V09_TOK_GAP_BASE] == 0 and out[0,V09_TOK_EOS] < -1e8

def test_grammar_forbids_eos_after_gaps_until_first_hit():
 logits=torch.zeros(1,69)
 out=apply_v09_grammar_mask(logits,torch.tensor([V09_TOK_GAP_BASE]))
 assert out[0,V09_TOK_EOS] < -1e8
 assert out[0,V09_TOK_DON] == 0 and out[0,V09_TOK_KA] == 0

def test_loss_parts_separates_gap_and_hit_ce():
 logits=torch.zeros(1,2,69); targets=torch.tensor([[V09_TOK_GAP_BASE,V09_TOK_DON]]); mask=torch.ones(1,2)
 parts=v09_loss_parts(logits,targets,mask)
 assert parts["gap_ce"] > 0 and parts["hit_ce"] > 0 and parts["loss"] > 0

def test_ka_weight_raises_only_ka_target_hit_ce():
 logits=torch.zeros(1,2,69); targets=torch.tensor([[V09_TOK_DON,V09_TOK_KA]]); mask=torch.ones(1,2)
 base=v09_loss_parts(logits,targets,mask,ka_weight=1.)
 weighted=v09_loss_parts(logits,targets,mask,ka_weight=2.)
 assert weighted["hit_ce"] > base["hit_ce"]
 assert weighted["gap_ce"] == base["gap_ce"]

def test_seeded_type_sampling_can_choose_ka_and_repeat_guard_blocks_third_don():
 assert hasattr(v09_model,"sample_v09_hit_type")
 logits=torch.tensor([[0.2,0.0]])
 choice=v09_model.sample_v09_hit_type(logits,temperature=10.,generator=torch.Generator().manual_seed(0))
 assert choice.item()==V09_TOK_KA
 guarded=v09_model.sample_v09_hit_type(torch.tensor([[8.,0.]]),temperature=.85,generator=torch.Generator().manual_seed(1),previous_hit=torch.tensor([V09_TOK_DON]),same_hit_run=torch.tensor([2]))
 assert guarded.item()==V09_TOK_KA

def test_generate_replaces_third_identical_hit_without_changing_gap_timing(monkeypatch):
 model=V09EventModel(d_model=8,n_heads=1,n_layers=1,max_slots=2,max_seq=8)
 def fake_forward(*,token_in,**_):
  logits=torch.full((1,token_in.shape[1],69),-10.)
  logits[0,-1,V09_TOK_GAP_BASE if token_in.shape[1] in (1,3,5) else V09_TOK_DON]=10.
  return {"logits":logits}
 monkeypatch.setattr(model,"forward",fake_forward)
 tokens=model.generate(slot_mel=torch.zeros(1,2,80),slot_onset=torch.zeros(1,2),slot_bpm=torch.ones(1,2),audio_mask=torch.ones(1,2),max_steps=7,type_temperature=.05,seed=1)
 assert tokens[0].tolist()==[V09_TOK_BOS,V09_TOK_GAP_BASE,V09_TOK_DON,V09_TOK_GAP_BASE,V09_TOK_DON,V09_TOK_GAP_BASE,V09_TOK_KA]

def test_deploy_score_penalizes_empty_or_single_type_chart():
 base={"golden_f1":.5,"density_err":.02,"alternation":.5,"pattern":{"ka_ratio":.3,"top_bar_pct":.2,"don":500,"ka":250},"boredom":{"boredom_score":.2}}
 bad={**base,"pattern":{**base["pattern"],"ka_ratio":0.,"don":0,"ka":0}}
 assert deploy_score(base) > deploy_score(bad)

def test_deploy_score_hard_rejects_long_zero_ka_chart():
 bad={"golden_f1":.8,"density_err":.02,"pattern":{"ka_ratio":0.,"top_bar_pct":.2,"don":500,"ka":0},"boredom":{"boredom_score":.1}}
 assert deploy_score(bad)==0.
