"""Check candidate gauge sets on specified frames without loading temperatures or fitting CTE."""
import argparse
import importlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from measure import read_gray, track


def check(config,alignment,repo,frames):
    cfg=json.loads(config.read_text(encoding="utf-8-sig"))
    sys.path.insert(0,str(repo.resolve()))
    core=importlib.import_module("ezdic_core")
    settings=cfg["tracking"];side=settings["subset_px"];h=side//2
    root=(config.parent/cfg["images"]).resolve()
    files=pd.read_csv(alignment,usecols=["frame","filename"]).set_index("frame").filename
    ref=read_gray(root/files[0])
    groups={v["id"]:np.unique(np.asarray(v["gauges"]).reshape(-1,2),axis=0) for v in cfg["directions"]}
    if not frames or len(set(frames))!=len(frames) or min(frames)<1 or max(frames)>=len(files):
        raise ValueError("Specify distinct non-reference frame IDs within the sequence")
    rows=[]
    for frame in frames:
        image=read_gray(root/files[frame])
        for key,points in groups.items():
            for x,y in points:
                margin=min(x,y,ref.shape[1]-1-x,ref.shape[0]-1-y)
                if margin<h+settings["radius_px"]+2:
                    raise ValueError(f"{key}: incomplete search support at {x},{y}")
                patch=ref[y-h:y+h+1,x-h:x+h+1]
                q,score,error,valid=track(core,ref,image,(x,y),settings)
                rows.append((key,frame,x,y,*q,float(patch.std()),np.mean((patch==0)|(patch==255)),score,error,valid))
    return pd.DataFrame(rows,columns="id frame ref_x ref_y x y gray_sd saturation_fraction corr fb_px valid".split())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("config","alignment","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--frames",type=int,nargs="+",required=True)
    a=p.parse_args()
    check(a.config,a.alignment,a.repo,a.frames).to_csv(a.output,index=False,encoding="utf-8-sig")
