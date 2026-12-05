# Loads terms 9-10 (HowTheyVote) or, with all_terms=True, the merged 2004-2026 data
from data_sources import howtheyvote


def load(all_terms=False):
    if all_terms:
        from data_sources.merged import load_terms
        return load_terms()
    return howtheyvote.load()
