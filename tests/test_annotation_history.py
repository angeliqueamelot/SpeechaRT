import tempfile
import unittest
from pathlib import Path

from SpeechaRT.annotation_history import (
    list_annotation_revisions,
    record_annotation_revision,
    restore_annotation_revision,
)


class AnnotationHistoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.audio = self.root / "sample.wav"
        self.audio.touch()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def record(self):
        return record_annotation_revision(
            self.audio,
            self.root,
            corrected=True,
            corrected_by="Alice",
        )

    def test_records_both_annotation_types_and_skips_unchanged_versions(self) -> None:
        trs = self.root / "sample.trs"
        textgrid = self.root / "sample.TextGrid"
        trs.write_text("TRS initial", encoding="utf-8")
        textgrid.write_text("TextGrid initial", encoding="utf-8")

        revision, archived = self.record()
        repeated_revision, repeated = self.record()

        self.assertTrue(archived)
        self.assertFalse(repeated)
        self.assertEqual(repeated_revision.revision_id, revision.revision_id)
        self.assertEqual(set(revision.files), {"sample.trs", "sample.TextGrid"})
        revisions_directory = (
            self.root
            / ".praaline-history"
            / "sample.wav"
            / "revisions"
            / revision.revision_id
            / "annotations"
        )
        self.assertEqual(
            (revisions_directory / "sample.trs").read_text(encoding="utf-8"),
            "TRS initial",
        )
        self.assertEqual(
            (revisions_directory / "sample.TextGrid").read_text(encoding="utf-8"),
            "TextGrid initial",
        )

    def test_restores_prior_annotation_and_keeps_current_state_archived(self) -> None:
        textgrid = self.root / "sample.TextGrid"
        textgrid.write_text("first correction", encoding="utf-8")
        first, _archived = self.record()
        textgrid.write_text("second correction", encoding="utf-8")
        second, _archived = self.record()

        restore_annotation_revision(
            self.audio,
            self.root,
            first.revision_id,
            corrected=True,
            corrected_by="Alice",
        )

        self.assertEqual(textgrid.read_text(encoding="utf-8"), "first correction")
        self.assertEqual(
            {revision.revision_id for revision in list_annotation_revisions(
                self.audio, self.root
            )},
            {first.revision_id, second.revision_id},
        )

        restore_annotation_revision(
            self.audio,
            self.root,
            second.revision_id,
            corrected=True,
            corrected_by="Alice",
        )
        self.assertEqual(textgrid.read_text(encoding="utf-8"), "second correction")

    def test_restores_a_version_with_no_annotations(self) -> None:
        empty_revision, _archived = self.record()
        trs = self.root / "sample.trs"
        trs.write_text("new annotation", encoding="utf-8")
        self.record()

        restore_annotation_revision(
            self.audio,
            self.root,
            empty_revision.revision_id,
            corrected=True,
            corrected_by="Alice",
        )

        self.assertFalse(trs.exists())


if __name__ == "__main__":
    unittest.main()
