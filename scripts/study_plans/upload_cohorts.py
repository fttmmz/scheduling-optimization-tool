"""Insert a cohort set into the student_cohorts table (run student_cohorts.sql first).

    .venv311/Scripts/python.exe scripts/study_plans/upload_cohorts.py "UOS programs studyplan/cohorts/cohort_set_fall.json"

Adds ONE row; nothing is updated or deleted. The loader always uses the newest row, so to undo an
upload, delete that row in the Supabase dashboard. Uses SUPABASE_SERVER_KEY from src/backend/.env.
"""
import json
import pathlib
import sys

from dotenv import dotenv_values
from supabase import create_client
from supabase.lib.client_options import SyncClientOptions

ROOT = pathlib.Path(__file__).resolve().parents[2]


def main():
    data = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
    env = dotenv_values(ROOT / "src" / "backend" / ".env")
    client = create_client(env["NEXT_PUBLIC_SUPABASE_URL"], env["SUPABASE_SERVER_KEY"],
                           options=SyncClientOptions(auto_refresh_token=False, persist_session=False))
    res = client.table("student_cohorts").insert({"season": data["season"], "cohorts": data}).execute()
    row = res.data[0]
    print(f"inserted student_cohorts id {row['id']} ({data['season']}, {len(data['cohorts'])} cohorts)")


if __name__ == "__main__":
    main()
