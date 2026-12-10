"""H1: listening sheet for the most confused class pairs of the CLAP head on test2 (single + bg scenes).
20 rows per pair: every confusion between the two classes first, then correct examples of both to fill up.
Fill in heard_as / distinguishable while listening (play the source clip; the scene wav adds HRTF + background)."""
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent.parent
d = pd.read_csv(HERE / "results_v2/data_test2_binaural/head_clap_general_cuda/per_event.csv")
d = d[d.condition != "multi"]
man = pd.read_csv(HERE / "train_sfx/manifest.csv")
man["base"] = man.file.str.split("/").str[-1]
man = man.drop_duplicates("base").set_index("base")
pairs = [("GlassBreak", "MetalHit"), ("Impact", "MetalHit"), ("Door", "Impact"), ("Hiss", "Vehicle"), ("Reload", "Vehicle"), ("Dog", "Voice")]
rows = []
for a, b in pairs:
    conf = d[((d.cls == a) & (d.pred_class == b)) | ((d.cls == b) & (d.pred_class == a))]
    ok = d[d.cls.isin([a, b]) & (d.pred_class == d.cls)].sample(frac=1, random_state=0)
    sel = pd.concat([conf, ok]).head(20)
    for r in sel.itertuples():
        m = man.loc[r.file] if r.file in man.index else None
        rows.append(dict(pair=f"{a}/{b}", label=r.cls, head_pred=r.pred_class, confused=r.cls != r.pred_class,
                         scene_wav=f"data_test2_binaural/{r.wav}", acoustics=r.acoustics, bg_type=r.bg_type, snr_db=r.snr_db,
                         source_clip="train_sfx/" + m.file if m is not None else r.file,
                         source=m.source if m is not None else "", title=(m.title if m is not None else ""),
                         heard_as="", distinguishable=""))
out = pd.DataFrame(rows)
out.to_csv(Path(__file__).with_name("h1_listening_sheet.csv"), index=False, encoding="utf-8-sig")
print(out.groupby("pair").agg(n=("label", "size"), confused=("confused", "sum")).to_string())
print(out.groupby("pair").source.value_counts().unstack(fill_value=0).to_string())
