from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from steamlensai.ui import upload_tab


def test_new_upload_replaces_previous_summaries(monkeypatch):
    app = AppTest.from_file(
        str(Path(upload_tab.__file__).parents[1] / "app.py"), default_timeout=20
    )
    report = pd.DataFrame(
        [
            {
                "steam_appid": 42,
                "Theme": "Audio",
                "#Reviews": 1,
                "Positive": 1,
                "Negative": 0,
                "LikeRatio": "100.0%",
                "DislikeRatio": "0.0%",
                "Positive_Reviews": ["Great music"],
                "Negative_Reviews": [],
            }
        ]
    )
    result = {
        "final_report": report,
        "game_name_mapping": {42: "Game - Example"},
        "processing_time": 1.0,
        "valid_files": ["new.parquet"],
        "skipped_files": [],
    }
    app.session_state["result"] = result
    app.session_state["summarized_report"] = report.assign(
        Positive_Summary="Old summary", Negative_Summary="None"
    )
    app.session_state["summary_time"] = 10.0
    monkeypatch.setattr(upload_tab, "process_uploaded_files", lambda files, themes: result)
    monkeypatch.setattr(
        upload_tab.st,
        "file_uploader",
        lambda *args, **kw: [object()] if kw.get("accept_multiple_files") else None,
    )
    app.run()
    assert not app.exception
    assert app.success[0].value == "Old summary"
    app.button[0].click().run()
    assert not app.exception
    assert "summarized_report" not in app.session_state
    assert "summary_time" not in app.session_state
    assert app.metric[0].value == "1"
