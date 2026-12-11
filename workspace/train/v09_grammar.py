"""Legal-next mask for v0.9 GAP/DON/KA event language."""
from __future__ import annotations
import torch
from .v09_tokens import V09_TOK_BOS,V09_TOK_EOS,V09_TOK_PAD,V09_TOK_DON,V09_TOK_KA,V09_TOK_GAP_BASE,V09_VOCAB_SIZE
def apply_v09_grammar_mask(logits, previous, has_hit=None):
 out=logits.clone()
 if has_hit is None: has_hit=torch.zeros_like(previous,dtype=torch.bool)
 for b,prev in enumerate(previous.tolist()):
  legal=torch.zeros(V09_VOCAB_SIZE,dtype=torch.bool,device=logits.device)
  gaps=slice(V09_TOK_GAP_BASE,V09_VOCAB_SIZE)
  if prev in (V09_TOK_PAD,V09_TOK_BOS,V09_TOK_DON,V09_TOK_KA):
   legal[gaps]=True
   if bool(has_hit[b]): legal[V09_TOK_EOS]=True
  elif V09_TOK_GAP_BASE<=prev<V09_VOCAB_SIZE: legal[gaps]=True; legal[V09_TOK_DON]=True; legal[V09_TOK_KA]=True
  elif prev==V09_TOK_EOS: legal[V09_TOK_EOS]=True
  out[b,~legal]=-1e9
 return out
