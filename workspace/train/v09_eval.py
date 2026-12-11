"""Cheap validation metrics for v0.9 event targets."""
from __future__ import annotations
import torch
from .v09_model import v09_loss
from .v09_tokens import V09_TOK_DON, V09_TOK_KA

@torch.no_grad()
def event_metrics(logits, targets, mask):
 pred=logits.argmax(-1); valid=mask.bool(); correct=(pred[valid]==targets[valid]).float().mean().item() if valid.any() else 0.
 f1=[]
 for token in (V09_TOK_DON,V09_TOK_KA):
  tp=((pred==token)&(targets==token)&valid).sum().item(); fp=((pred==token)&(targets!=token)&valid).sum().item(); fn=((pred!=token)&(targets==token)&valid).sum().item()
  p=tp/(tp+fp) if tp+fp else 0.; r=tp/(tp+fn) if tp+fn else 0.; f1.append(2*p*r/(p+r) if p+r else 0.)
 types=pred[(pred==V09_TOK_DON)|(pred==V09_TOK_KA)]
 entropy=0.
 if types.numel():
  probs=torch.stack(((types==V09_TOK_DON).float().mean(),(types==V09_TOK_KA).float().mean())).clamp_min(1e-8); entropy=float(-(probs*probs.log()).sum().item())
 return {"loss":float(v09_loss(logits,targets,mask).item()),"token_accuracy":correct,"type_macro_f1":sum(f1)/2,"type_entropy":entropy}

@torch.no_grad()
def eval_v09_loader(model, loader, device, *, max_batches=1):
 model.eval(); rows=[]
 for step,b in enumerate(loader,1):
  b={k:v.to(device) for k,v in b.items()}; logits=model(token_in=b['token_in'],token_mask=b['token_mask'],slot_mel=b['slot_mel'],slot_onset=b['slot_onset'],slot_bpm=b['slot_bpm'],audio_mask=b['audio_mask'])['logits']; rows.append(event_metrics(logits,b['token_out'],b['token_mask']))
  if step>=max_batches: break
 model.train(); return {k:sum(r[k] for r in rows)/max(len(rows),1) for k in ("loss","token_accuracy","type_macro_f1","type_entropy")}
