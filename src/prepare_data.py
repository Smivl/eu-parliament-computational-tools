# Command line for the data preparation steps
import sys

USAGE = """Prepares the data. Run from the repo root, with one or more steps in order:

    python src/prepare_data.py download build                  # HowTheyVote, terms 9-10
    python src/prepare_data.py group-history merged verify     # + 2004-2019 (VoteWatch)

download       fetch the pinned HowTheyVote release into data/raw/ (only missing files)
build          build data/processed/*.parquet from it (~30 s, ~2.5 GB RAM)
group-history  dated group and party memberships of every MEP from the EP open-data API
               (~20 min the first time, cached in data/raw/ep_api/)
merged         build data/processed/merged_*.parquet, 2004-2026; needs the VoteWatch
               export in data/raw/<config.VOTEWATCH_DIR>/ and the group history (~5 min)
verify         check the merged data; writes results/final/tables/data_checks.csv
"""

STEPS = ["download", "build", "group-history", "merged", "verify"]


def run(step):
    if step == "download":
        from data_sources import howtheyvote
        howtheyvote.download()
    elif step == "build":
        from data_sources import howtheyvote
        howtheyvote.build()
    elif step == "group-history":
        from data_sources import ep_api
        ep_api.main()
    elif step == "merged":
        from data_sources import merged
        merged.build()
    elif step == "verify":
        from data_sources import verify_merged
        verify_merged.main()


if __name__ == "__main__":
    steps = sys.argv[1:]
    if not steps or any(s not in STEPS for s in steps):
        print(USAGE)
        sys.exit(1)
    for s in steps:
        run(s)
