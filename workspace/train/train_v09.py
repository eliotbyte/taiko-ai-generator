"""v0.9 event trainer: smoke-safe, golden-gated checkpoints."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader
_WS=Path(__file__).resolve().parents[1]
if str(_WS) not in sys.path: sys.path.insert(0,str(_WS))
from train.chart_boredom import boredom_gate
from train.songs import select_m3_songs
from train.v09_dataset import V09SongDataset,collate_v09
from train.v09_eval import eval_v09_loader
from train.v09_golden import eval_golden_v09,format_golden_v09
from train.v09_model import V09EventModel,v09_loss_parts

def deploy_score(g):
 p=g.get("pattern",{}); b=g.get("boredom",{}); score=float(g.get("golden_f1",0))*boredom_gate(float(b.get("boredom_score",.5)))
 if int(p.get("don",0))+int(p.get("ka",0))>=20 and int(p.get("ka",0))==0: return 0.
 if float(p.get("ka_ratio",0))<.15: score*=.5
 if float(p.get("top_bar_pct",1))>.7: score*=.65
 if int(p.get("don",0))+int(p.get("ka",0))<10: score*=.7
 if float(g.get("density_err",1))>.15: score*=.7
 return score
def main():
 p=argparse.ArgumentParser(); p.add_argument("--epochs",type=int,default=1); p.add_argument("--max-batches",type=int,default=2,help="-1 = full epoch"); p.add_argument("--batch-size",type=int,default=2); p.add_argument("--device",default="auto"); p.add_argument("--storage",default="mmap"); p.add_argument("--lr",type=float,default=3e-4); p.add_argument("--ka-weight",type=float,default=1.84); p.add_argument("--hit-loss-weight",type=float,default=1.5); p.add_argument("--eval-every",type=int,default=1); p.add_argument("--max-eval-batches",type=int,default=1); p.add_argument("--golden-every",type=int,default=1); p.add_argument("--golden-limit",type=int,default=2); p.add_argument("--out-dir",type=Path,default=Path("workspace/train/outputs/v09")); a=p.parse_args()
 if a.device not in ("auto","cuda") or not torch.cuda.is_available(): raise RuntimeError("train_v09 requires CUDA; use --device cuda on a CUDA host")
 d=torch.device("cuda"); train=DataLoader(V09SongDataset(select_m3_songs(split="train"),storage=a.storage),batch_size=a.batch_size,shuffle=True,collate_fn=collate_v09); val=DataLoader(V09SongDataset(select_m3_songs(split="val"),storage=a.storage),batch_size=a.batch_size,collate_fn=collate_v09)
 m=V09EventModel().to(d); opt=torch.optim.AdamW(m.parameters(),lr=a.lr); best=-1.; history=[]; a.out_dir.mkdir(parents=True,exist_ok=True)
 for ep in range(1,a.epochs+1):
  m.train(); sums={"loss":0.,"gap_ce":0.,"hit_ce":0.}; n=0
  for step,b in enumerate(train,1):
   b={k:v.to(d) for k,v in b.items()}; opt.zero_grad(); parts=v09_loss_parts(m(token_in=b['token_in'],token_mask=b['token_mask'],slot_mel=b['slot_mel'],slot_onset=b['slot_onset'],slot_bpm=b['slot_bpm'],audio_mask=b['audio_mask'])['logits'],b['token_out'],b['token_mask'],ka_weight=a.ka_weight,hit_loss_weight=a.hit_loss_weight); parts['loss'].backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); n+=1
   for k in sums:sums[k]+=float(parts[k]); print(f"ep={ep} step={step} loss={parts['loss'].item():.4f} gap_ce={parts['gap_ce'].item():.4f} hit_ce={parts['hit_ce'].item():.4f}",flush=True)
   if a.max_batches>=0 and step>=a.max_batches: break
  row={k:v/max(n,1) for k,v in sums.items()}
  if ep%a.eval_every==0: row["val"]=eval_v09_loader(m,val,d,max_batches=a.max_eval_batches); print("val "+str(row["val"]),flush=True)
  if ep%a.golden_every==0:
   g=eval_golden_v09(m,d,storage=a.storage,limit=a.golden_limit); row["golden"]=g; row["deploy_score"]=deploy_score(g); print("golden "+format_golden_v09(g)+f" deploy={row['deploy_score']:.4f}",flush=True)
   if row["deploy_score"]>best and row["deploy_score"]>0:
    best=row["deploy_score"]; torch.save({"model":m.state_dict(),"d_model":m.audio_in.out_features,"n_heads":4,"n_layers":len(m.decoder.layers),"max_slots":m.max_slots,"max_seq":m.max_seq,"best_deploy_score":best,"epoch":ep},a.out_dir/"v09_best.pt")
  history.append(row)
 (a.out_dir/"v09_report.json").write_text(json.dumps(history,indent=2,default=str),encoding="utf-8")
if __name__=="__main__": main()
