"""Offline checks for the GitHub-to-Hub mirror. Run from the repo root."""

from hashlib import sha256
import unittest
from unittest.mock import patch

import sync_hf as sync


class MirrorTests(unittest.TestCase):
    def test_card_preserves_metadata_and_uses_the_featured_workflow(self):
        newer = "workflows/SeedVR2_LongVideo_RIFE_v2.10.json"
        older = "workflows/SeedVR2_LongVideo_RIFE_v2.9.json"
        files = {older, newer, "workflows/a b.json", "CHANGELOG.md"}
        readme = (f"# Demo\n\n[New]({newer}) [Old]({older}) [Other](./workflows/a%20b.json)\n"
                  f"[External](https://example.org/workflows/model.json)\ngit clone {sync.GITHUB}.git\n")
        card = sync.card(readme, files, "a" * 40)
        self.assertTrue(card.startswith("---\nlicense: mit"))
        self.assertIn("**v2.10**", card)
        self.assertIn(f"workflow]({sync.HUB}/resolve/main/{newer}?download=true)", card)
        self.assertIn("workflows/a%20b.json?download=true", card)
        self.assertIn("https://example.org/workflows/model.json)", card)
        self.assertIn(f"git clone {sync.HUB}", card)
        self.assertIn(f"{sync.GITHUB}/commit/" + "a" * 40, card)

    def test_missing_workflow_stops_publication(self):
        with self.assertRaisesRegex(ValueError, "Missing workflow"):
            sync.card("# Demo\n[Broken](workflows/missing.json)", {}, "a" * 40)

    def test_comparison_media_use_direct_hub_links(self):
        files = {"media/a b.png", "media/video.mp4"}
        readme = ("# Demo\n![Image](./media/a%20b.png) [Video](media/video.mp4?raw=true)\n"
                  "[External](https://example.org/media/video.mp4?raw=true)")
        card = sync.card(readme, files, "a" * 40)
        self.assertIn(f"![Image]({sync.HUB}/resolve/main/media/a%20b.png)", card)
        self.assertIn(f"[Video]({sync.HUB}/resolve/main/media/video.mp4)", card)
        self.assertIn("https://example.org/media/video.mp4?raw=true", card)
        self.assertNotIn("Download the SeedVR2", card)
        for missing in files:
            with self.assertRaisesRegex(ValueError, "Missing media"):
                sync.card(readme, files - {missing}, "a" * 40)

    def test_plan_changes_only_managed_paths(self):
        previous = {"old.py": "1", "kept.py": "2", "updated.py": "3", "edited.py": "4"}
        remote = {**previous, "edited.py": "different", "hub-only.txt": "5", ".gitattributes": "6"}
        files = {"kept.py": "2", "updated.py": "7", "added.py": "8", "README.md": "9"}
        with patch.object(sync, "git", return_value=b"data"):
            ops = list(sync.operations(files, previous, remote, "new", "old"))
        self.assertEqual({op.path_in_repo for op in ops if isinstance(op, sync.CommitOperationAdd)},
                         {"updated.py", "added.py", "README.md"})
        self.assertEqual([op.path_in_repo for op in ops if isinstance(op, sync.CommitOperationDelete)],
                         ["old.py"])
        self.assertEqual(list(sync.operations(files, files, files, "same", "same")), [])

    def test_hub_lfs_skips_identical_media_only(self):
        video = "media/comparison.mp4"
        args = ({video: "blob"}, {}, {video: "pointer"}, "same", "same")
        hashes = {video: sha256(b"video").hexdigest()}
        with patch.object(sync, "git", return_value=b"video"):
            self.assertEqual(list(sync.operations(*args, lfs_hashes=hashes)), [])
        with patch.object(sync, "git", return_value=b"revised"):
            updates = list(sync.operations(*args, lfs_hashes=hashes))
            self.assertEqual([op.path_in_repo for op in updates], [video])

    def test_git_tree_skips_automation_and_uses_original_content(self):
        files = sync.tree("HEAD")
        self.assertIn(".gitignore", files)
        self.assertFalse(any(name.startswith(".github/") for name in files))
        self.assertNotIn(".gitattributes", files)
        readme = sync.git("cat-file", "blob", files["README.md"]).decode()
        revision = sync.git("rev-parse", "HEAD").decode().strip()
        card = sync.card(readme, files, revision)
        self.assertIn("download=true", card)
        self.assertEqual(sync.previous_tree(card), files)
