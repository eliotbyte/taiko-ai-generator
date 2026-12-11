"""v0.9 event AR model with local audio context."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from .v09_tokens import V09_TOK_DON, V09_TOK_KA, V09_TOK_PAD, V09_VOCAB_SIZE


def sample_v09_hit_type(
    type_logits, *, temperature=0.85, generator=None, previous_hit=None, same_hit_run=None, max_same_hit_run=2,
):
    """Sample DON/KA only; optionally mask the third same type in a hit run."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scores = type_logits.float().clone()
    if previous_hit is not None and same_hit_run is not None:
        blocked = same_hit_run >= max_same_hit_run
        for token, index in ((V09_TOK_DON, 0), (V09_TOK_KA, 1)):
            scores[blocked & (previous_hit == token), index] = float("-inf")
    selected = torch.multinomial(torch.softmax(scores / temperature, dim=-1), 1, generator=generator)
    return selected.squeeze(-1) + V09_TOK_DON

class V09EventModel(nn.Module):
    def __init__(self, *, d_model=256, n_heads=4, n_layers=4, n_mels=80, max_slots=2048, max_seq=1024):
        super().__init__(); self.max_slots=max_slots; self.max_seq=max_seq
        self.audio_in=nn.Linear(n_mels+6,d_model); self.context=nn.Conv1d(d_model,d_model,9,padding=4)
        self.audio_pos=nn.Embedding(max_slots,d_model); self.tok=nn.Embedding(V09_VOCAB_SIZE,d_model,padding_idx=V09_TOK_PAD); self.pos=nn.Embedding(max_seq,d_model)
        layer=nn.TransformerDecoderLayer(d_model,n_heads,d_model*4,0.1,batch_first=True,norm_first=True)
        self.decoder=nn.TransformerDecoder(layer,n_layers); self.out=nn.Linear(d_model,V09_VOCAB_SIZE)
    def encode_audio(self, mel,onset,bpm,mask):
        b,s,_=mel.shape; idx=torch.arange(s,device=mel.device,dtype=mel.dtype)
        beat=idx.remainder(4)/4; bar=idx.remainder(16)/16
        extra=torch.stack((onset, bpm, beat.sin().expand(b,-1), beat.cos().expand(b,-1), bar.sin().expand(b,-1), bar.cos().expand(b,-1)),-1)
        mem=self.audio_in(torch.cat((mel,extra),-1)); mem=mem+self.context(mem.transpose(1,2)).transpose(1,2)
        mem=mem+self.audio_pos(idx.long().clamp(max=self.max_slots-1)).unsqueeze(0)
        return mem, mask==0
    def forward(self, *, token_in, token_mask, slot_mel, slot_onset, slot_bpm, audio_mask):
        b,t=token_in.shape; mem,mk=self.encode_audio(slot_mel,slot_onset,slot_bpm,audio_mask)
        pos=torch.arange(t,device=token_in.device); tgt=self.tok(token_in)+self.pos(pos.clamp(max=self.max_seq-1)).unsqueeze(0)
        causal=nn.Transformer.generate_square_subsequent_mask(t,device=token_in.device)
        h=self.decoder(tgt,mem,tgt_mask=causal,tgt_key_padding_mask=token_mask==0,memory_key_padding_mask=mk)
        return {"logits":self.out(h)}
    @torch.no_grad()
    def generate(self, *, slot_mel, slot_onset, slot_bpm, audio_mask, max_steps=1024, type_temperature=0.85, max_same_hit_run=2, seed=None):
        from .v09_tokens import V09_TOK_BOS, V09_TOK_EOS
        tokens=torch.full((slot_mel.shape[0],1),V09_TOK_BOS,dtype=torch.long,device=slot_mel.device)
        seen_hit=torch.zeros(slot_mel.shape[0],dtype=torch.bool,device=slot_mel.device)
        previous_hit=torch.full_like(seen_hit,dtype=torch.long,fill_value=V09_TOK_PAD)
        same_hit_run=torch.zeros_like(previous_hit)
        generator=None if seed is None else torch.Generator(device=slot_mel.device).manual_seed(seed)
        for _ in range(max_steps-1):
            out=self(token_in=tokens,token_mask=torch.ones_like(tokens,dtype=torch.float32),slot_mel=slot_mel,slot_onset=slot_onset,slot_bpm=slot_bpm,audio_mask=audio_mask)["logits"][:,-1]
            from .v09_grammar import apply_v09_grammar_mask
            masked=apply_v09_grammar_mask(out,tokens[:,-1],seen_hit)
            nxt=masked.argmax(-1)
            is_hit=(nxt==V09_TOK_DON)|(nxt==V09_TOK_KA)
            if is_hit.any():
                sampled=sample_v09_hit_type(out[:,[V09_TOK_DON,V09_TOK_KA]],temperature=type_temperature,generator=generator,previous_hit=previous_hit,same_hit_run=same_hit_run,max_same_hit_run=max_same_hit_run)
                nxt=torch.where(is_hit,sampled,nxt)
            changed=is_hit & (nxt != previous_hit)
            same_hit_run=torch.where(is_hit & ~changed,same_hit_run+1,torch.where(is_hit,torch.ones_like(same_hit_run),same_hit_run))
            previous_hit=torch.where(is_hit,nxt,previous_hit)
            nxt=nxt.unsqueeze(1); tokens=torch.cat((tokens,nxt),1)
            seen_hit |= (nxt[:,0]==3)|(nxt[:,0]==4)
            if (nxt==V09_TOK_EOS).all(): break
        return tokens

def v09_loss(logits, targets, mask, *, ka_weight=1.84, hit_loss_weight=1.5):
    return v09_loss_parts(logits,targets,mask,ka_weight=ka_weight,hit_loss_weight=hit_loss_weight)["loss"]

def v09_loss_parts(logits, targets, mask, *, ka_weight=1.84, hit_loss_weight=1.5):
    ce=F.cross_entropy(logits.flatten(0,1),targets.flatten(),reduction="none").view_as(targets); valid=mask.float()
    gap=((targets>=5)&valid.bool()).float(); hit=(((targets==3)|(targets==4))&valid.bool()).float()
    def mean(m): return (ce*m).sum()/m.sum().clamp(min=1)
    gap_ce=mean(gap)
    hit_weights=hit*(1+(float(ka_weight)-1)*(targets==V09_TOK_KA).float())
    hit_ce=(ce*hit_weights).sum()/hit.sum().clamp(min=1)
    return {"loss":.5*(gap_ce+float(hit_loss_weight)*hit_ce),"gap_ce":gap_ce,"hit_ce":hit_ce}
