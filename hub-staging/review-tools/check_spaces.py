"""Localhost QA for both staged apps; no Hub publication or compute dispatch."""
import importlib.util, os
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
from pathlib import Path
import gradio, httpx
from gradio_client import Client

root=Path(__file__).resolve().parents[1]
assert gradio.__version__=="5.49.1", gradio.__version__
for name in ["submission", "explainer"]:
    spec=importlib.util.spec_from_file_location("qa_"+name, root/name/"app.py")
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    app=m.build()
    _, url, share = app.launch(server_name="127.0.0.1", share=False, prevent_thread_lock=True, quiet=True)
    try:
        assert share is None
        assert httpx.get(url).status_code == 200
        config=httpx.get(url+"config").json()
        assert config["components"]
        if name=="submission":
            assert dict(m.plot_readiness(m.evidence()))["Evidence-backed verdict"]=="Recorded"
            vals=[str(x.get("props",{}).get("value","")) for x in config["components"]]
            assert any("inconclusive" in val.lower() for val in vals)
        else:
            c=Client(url, verbose=False)
            runs=[r for r in m.choices() if "recovery-s" in r]
            assert len(runs)==2,runs
            props=[x.get("props",{}) for x in config["components"]]
            assert any(p.get("label")=="Sampling comparison" and p.get("value")=="g7-anchor" for p in props)
            default_run=next(p["value"] for p in props if p.get("label")=="Staged run")
            assert default_run in runs
            assert any(p.get("selected") == "run" for p in props)
            changed=c.predict("cpu-smoke-final","nf","FID","g7-anchor",api_name="/change_run")
            assert changed[0]["value"] == "common" and changed[0]["choices"],changed
            changed=c.predict(default_run,"nf","FID","common",api_name="/change_run")
            assert changed[0]["value"] == "g7-anchor"
            for run in runs:
                anchor=c.predict(run,"matched","FID","g7-anchor",api_name="/show_run")
                timing=c.predict(run,"nf","FID","total-nfe-60",api_name="/show_run")
                for n in (120,240):
                    point=c.predict(run,"nf","Recall",f"total-nfe-{n}",api_name="/show_run")
                    assert not point[2]["data"] and len(point[3]["data"])==3,point
                print(name, run, "anchor and all equal-NFE callbacks passed")
                assert len(anchor[2]["data"])==3 and len(anchor[3]["data"])==3 and "<circle" in anchor[4],anchor
                assert anchor[1] is not None
                assert not timing[2]["data"] and len(timing[3]["data"])==3,timing
        print(name,"HTTP 200 / UI config passed")
    finally:
        app.close()
