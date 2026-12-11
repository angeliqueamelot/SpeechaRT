import shutil
import tempfile
import unittest
from pathlib import Path

from SpeechaRT.corpus import (
    CORPUS_INDEX_FILENAME,
    CorrectionInfo,
    discover_audio_files,
    load_corpus_catalog,
    load_corpus_corrections,
    make_corpus_entry,
    save_corpus_catalog,
    save_corpus_corrections,
)


class CorpusTests(unittest.TestCase):
    def test_discovers_audio_recursively_and_ignores_other_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            nested = root / "speaker_1"
            nested.mkdir()
            wav = nested / "sample.wav"
            flac = root / "other.FLAC"
            wav.touch()
            flac.touch()
            (root / "notes.txt").touch()

            audio_files = discover_audio_files(root)

        self.assertEqual(audio_files, tuple(sorted((wav.resolve(), flac.resolve()))))

    def test_associates_textgrid_case_insensitively(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audio = root / "Interview.WAV"
            annotation = root / "interview.TextGrid"
            audio.touch()
            annotation.touch()

            entry = make_corpus_entry(audio)

        self.assertEqual(entry.audio_path, audio.resolve())
        self.assertEqual(entry.annotation_path, annotation.resolve())

    def test_associates_trs_and_textgrid_independently(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audio = root / "sample.wav"
            textgrid = root / "sample.TextGrid"
            trs = root / "sample.trs"
            audio.touch()
            textgrid.touch()
            trs.touch()

            entry = make_corpus_entry(audio)

        self.assertEqual(entry.trs_path, trs.resolve())
        self.assertEqual(entry.textgrid_path, textgrid.resolve())
        self.assertEqual(entry.annotation_path, textgrid.resolve())

    def test_catalog_round_trip_uses_relative_paths_and_is_portable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "corpus"
            nested = root / "speaker_1"
            nested.mkdir(parents=True)
            audio = nested / "sample.wav"
            trs = nested / "sample.trs"
            textgrid = nested / "sample.TextGrid"
            audio.touch()
            trs.touch()
            textgrid.touch()
            entry = make_corpus_entry(audio)
            corrections = {str(audio.resolve()): CorrectionInfo(True, "Zoë, A.")}

            save_corpus_catalog(root, (entry,), corrections)
            catalog_text = (root / CORPUS_INDEX_FILENAME).read_text(encoding="utf-8")
            copied_root = Path(temporary) / "copied-corpus"
            shutil.copytree(root, copied_root)
            catalog = load_corpus_catalog(copied_root)

        self.assertIn("speaker_1/sample.wav", catalog_text)
        self.assertNotIn(str(root), catalog_text)
        self.assertEqual(len(catalog.entries), 1)
        self.assertEqual(catalog.entries[0].audio_path, (copied_root / "speaker_1/sample.wav").resolve())
        self.assertEqual(catalog.entries[0].trs_path, (copied_root / "speaker_1/sample.trs").resolve())
        self.assertEqual(catalog.entries[0].textgrid_path, (copied_root / "speaker_1/sample.TextGrid").resolve())
        self.assertEqual(
            catalog.corrections[str(catalog.entries[0].audio_path)],
            CorrectionInfo(True, "Zoë, A."),
        )

    def test_catalog_ignores_missing_files_and_counts_them(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audio = root / "sample.wav"
            textgrid = root / "sample.TextGrid"
            audio.touch()
            textgrid.touch()
            entry = make_corpus_entry(audio)
            save_corpus_catalog(root, (entry,), {})
            textgrid.unlink()
            catalog = load_corpus_catalog(root)
            audio.unlink()
            catalog_without_audio = load_corpus_catalog(root)

        self.assertEqual(len(catalog.entries), 1)
        self.assertIsNone(catalog.entries[0].textgrid_path)
        self.assertEqual(catalog.missing_audio_count, 0)
        self.assertEqual(catalog.missing_annotation_count, 1)
        self.assertEqual(catalog_without_audio.entries, ())
        self.assertEqual(catalog_without_audio.missing_audio_count, 1)

    def test_catalog_rejects_paths_outside_the_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / CORPUS_INDEX_FILENAME).write_text(
                "version,audio,trs,textgrid,corrected,corrected_by\n"
                "1,../outside.wav,,,false,\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "hors corpus"):
                load_corpus_catalog(root)

    def test_rejects_missing_corpus_folder(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            missing = Path(temporary) / "missing"

            with self.assertRaisesRegex(ValueError, "introuvable"):
                discover_audio_files(missing)

    def test_saves_and_loads_correction_metadata_recursively(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            speaker_folder = root / "speaker_1"
            speaker_folder.mkdir()
            audio = speaker_folder / "sample.wav"
            audio.touch()
            corrections = {
                str(audio.resolve()): CorrectionInfo(corrected=True, corrected_by="Alice")
            }

            save_corpus_corrections(root, corrections)
            loaded = load_corpus_corrections(root)

        self.assertEqual(loaded, corrections)

    def test_saves_correction_paths_relative_to_metadata_folder(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            speaker_folder = root / "speaker_1"
            speaker_folder.mkdir()
            audio = speaker_folder / "sample.wav"
            audio.touch()

            save_corpus_corrections(
                root,
                {str(audio.resolve()): CorrectionInfo(True, "Camille")},
            )
            data = (root / ".praaline-corpus.json").read_text(encoding="utf-8")

        self.assertIn("speaker_1/sample.wav", data)
        self.assertNotIn(str(root), data)

    def test_rejects_malformed_correction_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            metadata = root / ".praaline-corpus.json"
            metadata.write_text('{"version": 1, "files": {"audio.wav": {}}}')

            with self.assertRaisesRegex(ValueError, "Entrée de correction invalide"):
                load_corpus_corrections(root)


if __name__ == "__main__":
    unittest.main()
