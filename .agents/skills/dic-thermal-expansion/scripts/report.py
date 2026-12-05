"""Render the reference-frame virtual gauges and primary CTE fits from one measured run."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle


def _cover(run,output,detailed=False):
    cfg=json.loads((run/"config.json").read_text(encoding="utf-8-sig"))
    prov=json.loads((run/"provenance.json").read_text(encoding="utf8"))
    aligned=pd.read_csv(run/"alignment.csv")
    fits=pd.read_csv(run/"fits.csv")
    opts=cfg.get("report",{})
    window=opts.get("window",cfg["windows"][0]["name"])
    rows=fits.loc[fits.window==window].set_index("id")
    directions=[v for v in cfg["directions"] if v["id"] in rows.index]
    if not directions:
        raise ValueError(f"No fits match report window {window}")
    grid=None
    if detailed:
        configured=opts.get("grid_file")
        path=run/configured if configured else run/"grid.csv"
        if configured or path.exists():
            grid=pd.read_csv(path).set_index(["id","frame"],verify_integrity=True)
            primary=pd.read_csv(run/"frames.csv").set_index(["id","frame"],verify_integrity=True)
    frame=Path(prov["images"])/aligned.filename.iloc[0]
    with Image.open(frame) as image:
        ref=np.asarray(image)
    side=cfg["tracking"]["subset_px"]
    plt.rcParams.update({"font.family":"Microsoft YaHei","pdf.fonttype":42,"axes.unicode_minus":False})
    with PdfPages(output) as pdf:
        for start in range(0,len(directions),16):
            group=directions[start:start+16]
            fig=plt.figure(figsize=(8.27,11.69))
            fig.text(.09,.949,opts.get("title","试样的面内线膨胀系数"),fontsize=18,weight="bold")
            ranges=rows.loc[[v["id"] for v in group],["Tmin_C","Tmax_C"]].round(2).drop_duplicates()
            subtitle=f'{window}   {ranges.iloc[0,0]:.2f}–{ranges.iloc[0,1]:.2f} °C' if len(ranges)==1 else f'{window}（各方向实测温区见 fits.csv）'
            fig.text(.09,.92,subtitle,fontsize=10)
            ax=fig.add_axes([.08,.515,.84,.378])
            ax.imshow(ref,cmap="gray",vmin=0,vmax=255)
            for j,v in enumerate(group):
                ends=np.asarray(v["gauges"])
                color=("#6affde","#ffbf62","#e0a0ff")[j%3]
                for a,b in ends:
                    ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=.55)
                    for x,y in [a,b]:
                        ax.add_patch(Rectangle((x-side//2,y-side//2),side,side,fill=False,ec=color,lw=.55))
                label=v.get("label_xy",[ends[0,0,0],ends[0,0,1]-side])
                ax.text(*label,v["id"],color="white",size=7,bbox=dict(fc="black",ec="none",pad=1))
            ax.set_xlim(-.5,ref.shape[1]-.5); ax.set_ylim(ref.shape[0]-.5,-.5); ax.axis("off")
            ax=fig.add_axes([.08,.075,.84,.405]);ax.axis("off")
            cells=[]
            for v in group:
                r=rows.loc[v["id"]]
                cells.append([v["id"],v.get("display_name",v["sample"]),f"{r.CTE_micro_per_K:+.2f}",f"{r.R2:.3f}" if np.isfinite(r.R2) else "—"])
            widths=[.16,.43,.24,.17]
            heads=["位置 / 方向","试样",r"CTE ($10^{-6}$ K$^{-1}$)","主拟合 R²"]
            if detailed:
                if grid is None:
                    widths=[.19,.31,.22,.14,.14]
                    heads.append("有效帧")
                    for entry,v in zip(cells,group):
                        entry.append(str(int(rows.loc[v["id"],"n"])))
                else:
                    widths=[.15,.25,.16,.16,.14,.14]
                    heads=["位置 / 方向","试样",r"CTE ($10^{-6}$/K)","网格 CTE","主拟合 R²","有效帧¹"]
                    for entry,v in zip(cells,group):
                        ident=v["id"]
                        r=rows.loc[ident]
                        h=primary.loc[ident].dropna(subset=["microstrain"])
                        h=h[h.temperature_C.between(r.Tmin_C,r.Tmax_C)]
                        z=h.join(grid.loc[ident],how="inner",lsuffix="_main",rsuffix="_grid")
                        np.testing.assert_allclose(z.temperature_C_main,z.temperature_C_grid,atol=1e-7,rtol=0)
                        z=z.dropna(subset=["microstrain_grid"])
                        slope=np.polyfit(z.temperature_C_main,z.microstrain_grid,1)[0] if len(z)>=3 and z.temperature_C_main.nunique()>1 else np.nan
                        entry.insert(3,f"{slope:+.2f}" if np.isfinite(slope) else "—")
                        entry.append(f"{int(r.n)}/{len(z)}")
                    fig.text(.09,.055,"¹ 标距拟合帧数 / 配对有效网格帧数，两列 CTE 单位相同。",size=8)
            table=ax.table(cellText=cells,colLabels=heads,
                           colWidths=widths,cellLoc="left",colLoc="left",loc="upper center",edges="horizontal")
            table.auto_set_font_size(False);table.set_fontsize(9);table.scale(1,1.26)
            pdf.savefig(fig);plt.close(fig)


def report(run,output,*,summary_only=False,detailed_output=None):
    from tempfile import TemporaryDirectory
    from curve_report import curve_report
    output=Path(output)
    detailed=Path(detailed_output) if detailed_output else output.with_stem(output.stem+"_热膨胀响应")
    if not summary_only and detailed.resolve()==output.resolve():
        raise ValueError("Two distinct PDF paths are required")
    _cover(run,output)
    if not summary_only:
        with TemporaryDirectory() as folder:
            cover=Path(folder)/"cover.pdf"
            _cover(run,cover,detailed=True)
            curve_report(run,cover,detailed)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("pdf",type=Path)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--summary-only",action="store_true",help="Only export the summary when explicitly requested")
    group.add_argument("--detailed-output",type=Path,help="Filename for the additional curve report")
    args=p.parse_args()
    report(args.run,args.pdf,summary_only=args.summary_only,detailed_output=args.detailed_output)
