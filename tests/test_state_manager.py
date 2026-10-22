import tempfile
from pathlib import Path
from crawler.storage.state_manager import StateManager


def test_state_manager_save_and_load():
    with tempfile.TemporaryDirectory() as tmpdir:
        state_file = Path(tmpdir) / "state.json"
        mgr = StateManager(state_file)

        # Initial state empty
        assert mgr.state == {}
        assert mgr.get_resume_page("topcv", default=1) == 1

        # Checkpoint TopCV at page 3
        mgr.save_checkpoint("topcv", page=3, crawled_count=15, status="running")
        assert mgr.get_resume_page("topcv", default=1) == 3
        assert mgr.get_source_state("topcv")["total_crawled"] == 15

        # Mark interrupted
        mgr.mark_interrupted("topcv", page=4)
        assert mgr.get_resume_page("topcv", default=1) == 4
        assert mgr.get_source_state("topcv")["status"] == "interrupted"

        # Reload from disk
        mgr2 = StateManager(state_file)
        assert mgr2.get_resume_page("topcv", default=1) == 4
        assert mgr2.get_source_state("topcv")["status"] == "interrupted"

        # Mark completed -> resume should start from default (1)
        mgr2.mark_completed("topcv")
        assert mgr2.get_resume_page("topcv", default=1) == 1

        # Reset state
        mgr2.reset("topcv")
        assert mgr2.get_source_state("topcv") == {}
