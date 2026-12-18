"""Local version of the notebook's live demo:   python scripts/demo_app.py   (then open http://127.0.0.1:7860)
Re-fits the selected model (random forest with the tuned settings from outputs/results.json) on train + validation,
exactly as in the final test, and serves the same Gradio interface as the notebook."""
import ast
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gradio as gr
from sklearn.base import clone

from empml import experiment as E
from empml.data import load_dataset

X, y, G, _, _ = load_dataset()
X_tr, X_va, X_te, y_tr, y_va, y_te = E.split(X, y, G)
R = json.load(open("outputs/results.json"))
best = R["selected"]
est, _ = E.model_grids()[best]
model = clone(est).set_params(**{k if k.startswith("model__") else "model__" + k: v
                                         for k, v in ast.literal_eval(R["tuning"][best]["params"]).items()})
model.fit(pd.concat([X_tr, X_va]), pd.concat([y_tr, y_va]))
print("Demo model:", best, R["tuning"][best]["params"])

EDU = {"No formal schooling": 0, "Primary completed": 3, "Secondary completed": 5,
       "Post-secondary (non-university)": 6, "University completed": 8, "Post-graduate": 9}
REGION = ["Urban governorates", "Lower Egypt", "Upper Egypt"]


def demo_predict(gender, age, education, region, urban):
    row = pd.DataFrame([{c: np.nan for c in X.columns}])     # unknown answers -> imputed by the pipeline
    row["female"] = 1.0 if gender == "Female" else 0.0
    row["age"], row["education"], row["urban"] = float(age), float(EDU[education]), 1.0 if urban == "Urban" else 0.0
    row["region_lower"], row["region_upper"], row["region_frontier"] = float(region == "Lower Egypt"), float(region == "Upper Egypt"), 0.0
    p = float(model.predict_proba(row)[0, 1])
    return ("Employed" if p >= 0.5 else "Not employed"), round(p, 3)


if __name__ == "__main__":
    gr.Interface(
        fn=demo_predict,
        inputs=[gr.Radio(["Male", "Female"], value="Male", label="Gender"),
                gr.Slider(18, 80, value=30, step=1, label="Age"),
                gr.Dropdown(list(EDU), value="Secondary completed", label="Education"),
                gr.Dropdown(REGION, value="Lower Egypt", label="Region"),
                gr.Radio(["Urban", "Rural"], value="Urban", label="Area")],
        outputs=[gr.Textbox(label="Model prediction"), gr.Number(label="P(employed)")],
        title="Employment status in Egypt (Afrobarometer 2015) - educational demo",
        description="Educational demo only - NOT a tool for decisions about real people. Try changing only the gender.",
        flagging_mode="never",
    ).launch(server_name="127.0.0.1", server_port=7860)
