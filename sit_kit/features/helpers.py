import pandas as pd
import sqlite3
import numpy as np


def get_feature_artifacts(ledger_path, dataset_name, tool_name, stage="extract", status="done"):
    """Query ledger for all extracted artifacts for a given dataset/tool."""
    con = sqlite3.connect(ledger_path)
    query = """
        SELECT id, clip, artifact
        FROM tasks
        WHERE dataset=? AND tool=? AND stage=? AND status=?
    """
    df = pd.read_sql_query(query, con, params=[dataset_name, tool_name, stage, status])
    con.close()
    return df
