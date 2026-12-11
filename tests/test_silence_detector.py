import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from SpeechaRT.app import PraalineSimpleApp
from SpeechaRT.corpus import CorpusEntry
from SpeechaRT.silence_detector import (
    SilenceDetectionError,
    SilenceDetectionResult,
    SilenceRange,
    detect_silences,
    write_silence_trs,
)
from SpeechaRT.visualization import (
    AudioVisualizer,
    add_trs_boundary,
    add_trs_turn,
    move_trs_boundary,
    parse_trs,
    set_trs_interval_text,
)


class SilenceDetectorTests(unittest.TestCase):
    def test_registered_silence_result_opens_in_visualization(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            audio = Path(temporary) / "sample.wav"
            output = Path(temporary) / "sample.trs"
            entry = CorpusEntry(audio_path=audio)
            app = PraalineSimpleApp.__new__(PraalineSimpleApp)
            app._silence_entry = entry
            app._corpus_entries = {}
            app._current_entry = entry
            app._corpus_root = None
            app._correction_info = {}
            app.visualizer = Mock()
            app.visualization_tab = object()
            app.notebook = Mock()
            app._status = Mock()

            app._register_silence_result(output)

        app.visualizer.load_trs.assert_called_once_with(output)
        app.notebook.select.assert_called_once_with(app.visualization_tab)

    def test_detects_long_pause_and_ignores_short_pause(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            audio = Path(temporary) / "sample.wav"
            samples = np.concatenate(
                (
                    np.full(400, 0.2, dtype=np.float32),
                    np.zeros(200, dtype=np.float32),
                    np.full(400, 0.2, dtype=np.float32),
                    np.zeros(500, dtype=np.float32),
                    np.full(400, 0.2, dtype=np.float32),
                )
            )
            sf.write(audio, samples, 1000)

            result = detect_silences(audio, -35.0, 0.3)

        self.assertEqual(result.silences, (SilenceRange(1000, 1500),))
        self.assertLess(result.effective_threshold_db, -35.0)

    def test_writes_parseable_transcriber_file_with_pause_marker(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            audio = Path(temporary) / "sample.wav"
            output = Path(temporary) / "sample.trs"
            sf.write(audio, np.full(1000, 0.1, dtype=np.float32), 1000)
            detection = SilenceDetectionResult(
                sample_rate=1000,
                frame_count=1000,
                effective_threshold_db=-35.0,
                silences=(SilenceRange(200, 500),),
            )

            write_silence_trs(audio, output, detection, "Speaker & One")
            tiers = parse_trs(output)

        self.assertEqual(len(tiers), 1)
        self.assertEqual(tiers[0].name, "Speaker & One")
        self.assertEqual(
            [
                (interval.start, interval.end, interval.text)
                for interval in tiers[0].intervals
            ],
            [(0.2, 0.5, "#")],
        )

    def test_generated_trs_allows_editing_silence_and_annotating_speech(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            audio = Path(temporary) / "sample.wav"
            output = Path(temporary) / "sample.trs"
            sf.write(audio, np.full(1000, 0.1, dtype=np.float32), 1000)
            detection = SilenceDetectionResult(
                sample_rate=1000,
                frame_count=1000,
                effective_threshold_db=-35.0,
                silences=(SilenceRange(200, 500),),
            )
            write_silence_trs(audio, output, detection, "Locuteur 1")

            silence = parse_trs(output)[0].intervals[0]
            set_trs_interval_text(output, silence, "pause")
            silence = parse_trs(output)[0].intervals[0]
            add_trs_boundary(output, silence, 0.35)
            silence = parse_trs(output)[0].intervals[0]
            move_trs_boundary(output, silence, "start", 0.15)
            silence = parse_trs(output)[0].intervals[0]
            move_trs_boundary(output, silence, "end", 0.45)
            add_trs_turn(output, "spk1", 0.6, 0.9, "parole")
            intervals = parse_trs(output)[0].intervals

        self.assertEqual(
            [(interval.start, interval.end, interval.text) for interval in intervals],
            [
                (0.15, 0.45, "pause"),
                (0.45, 0.5, ""),
                (0.6, 0.9, "parole"),
            ],
        )

    def test_generated_trs_empty_gap_supports_add_annotate_and_remove(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            audio = Path(temporary) / "sample.wav"
            output = Path(temporary) / "sample.trs"
            sf.write(audio, np.full(1000, 0.1, dtype=np.float32), 1000)
            detection = SilenceDetectionResult(
                sample_rate=1000,
                frame_count=1000,
                effective_threshold_db=-35.0,
                silences=(SilenceRange(200, 500),),
            )
            write_silence_trs(audio, output, detection, "Locuteur 1")

            visualizer = AudioVisualizer.__new__(AudioVisualizer)
            visualizer.annotation_path = output
            visualizer._annotation_format = "trs"
            visualizer.tiers = parse_trs(output)
            visualizer._visible_tier_indices = {0}
            visualizer.duration = 1.0
            visualizer._undo_stack = []
            visualizer._capture_annotation_edit = Mock(
                return_value=(output, output.read_bytes())
            )
            visualizer._commit_annotation_edit = Mock()
            visualizer._status = Mock()
            visualizer._update_tool_buttons = Mock()
            visualizer._redraw = Mock()
            visualizer.selection = None
            visualizer._extended_boundary = None

            visualizer._add_trs_annotation_boundary(0, 0.75)
            visualizer.tiers = parse_trs(output)
            blank_segments = visualizer.tiers[0].intervals[1:]
            self.assertEqual(
                [(item.start, item.end, item.text) for item in blank_segments],
                [(0.5, 0.75, ""), (0.75, 1.0, "")],
            )

            visualizer.winfo_toplevel = Mock()
            with patch(
                "SpeechaRT.visualization.simpledialog.askstring",
                return_value="parole",
            ):
                visualizer._add_annotation(0, 0.5, 0.75)

            visualizer.tiers = parse_trs(output)
            visualizer._delete_annotation_boundary(0, 2)
            intervals = parse_trs(output)[0].intervals

        self.assertEqual(
            [(item.start, item.end, item.text) for item in intervals],
            [(0.2, 0.5, "#"), (0.5, 1.0, "parole")],
        )

    def test_bridges_brief_energy_spike_inside_pause(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            audio = Path(temporary) / "sample.wav"
            pause = np.zeros(900, dtype=np.float32)
            pause[240:260] = 0.2
            samples = np.concatenate(
                (
                    np.full(400, 0.2, dtype=np.float32),
                    pause,
                    np.full(400, 0.2, dtype=np.float32),
                )
            )
            sf.write(audio, samples, 1000)

            result = detect_silences(audio, -35.0, 0.3)

        self.assertEqual(result.silences, (SilenceRange(400, 1300),))

    def test_rejects_invalid_detector_parameters(self) -> None:
        with self.assertRaisesRegex(SilenceDetectionError, "seuil"):
            detect_silences("unused.wav", -101.0, 0.3)
        with self.assertRaisesRegex(SilenceDetectionError, "durée"):
            detect_silences("unused.wav", -35.0, 0.0)


if __name__ == "__main__":
    unittest.main()
