import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
import zlib

import numpy as np

from SpeechaRT.visualization import (
    AudioVisualizer,
    Interval,
    SpectrogramSettings,
    TIER_COLORS,
    TextGridTier,
    add_trs_boundary,
    add_trs_turn,
    clear_tier_interval,
    clear_trs_interval,
    estimate_formants,
    merge_tier_intervals,
    move_tier_boundary,
    move_trs_boundary,
    parse_trs,
    parse_textgrid,
    playback_frame_range,
    read_spectrogram_settings,
    replace_tier_interval_range,
    remove_trs_boundary,
    save_textgrid,
    selection_overlay_png,
    selection_zoom_scale,
    spectrogram_ppm,
    write_spectrogram_settings,
    set_tier_interval_text,
    set_trs_interval_text,
    split_tier_interval,
    waveform_peaks,
    waveform_ppm,
)


LONG_TEXTGRID = '''File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 1
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "words"
        xmin = 0
        xmax = 1
        intervals: size = 2
        intervals [1]:
            xmin = 0
            xmax = 0.4
            text = "Bonjour"
        intervals [2]:
            xmin = 0.4
            xmax = 1
            text = "l""été"
    item [2]:
        class = "IntervalTier"
        name = "phones"
        xmin = 0
        xmax = 1
        intervals: size = 1
        intervals [1]:
            xmin = 0
            xmax = 1
            text = "b o n ʒ u ʁ"
'''

TRANSCRIBER_TRS = """<?xml version="1.0" encoding="UTF-8"?>
<Trans scribe="Test" audio_filename="sample.wav">
  <Speakers>
    <Speaker id="spk1" name="Alice"/>
    <Speaker id="spk2" name="Bob"/>
  </Speakers>
  <Episode>
    <Section type="report" startTime="0" endTime="3">
      <Turn startTime="0" endTime="2" speaker="spk1">
        <Sync time="0"/>Bonjour
        <Sync time="1"/>tout va bien
        <Event desc="rire" type="noise" extent="instantaneous"/> !
      </Turn>
      <Turn startTime="1.5" endTime="3" speaker="spk2 spk1">
        <Sync time="1.5"/>Salut
        <Who nb="2"/>à bientôt
      </Turn>
    </Section>
  </Episode>
</Trans>
"""


class VisualizationDataTests(unittest.TestCase):
    def test_video_frame_step_updates_the_red_cursor(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.duration = 4.0
        visualizer.cursor = 0.0
        visualizer._redraw = Mock()

        AudioVisualizer._on_video_frame_step(visualizer, 1.25)
        self.assertEqual(visualizer.cursor, 1.25)
        AudioVisualizer._on_video_frame_step(visualizer, 5.0)

        self.assertEqual(visualizer.cursor, 4.0)
        self.assertEqual(visualizer._redraw.call_count, 2)

    def test_spectrogram_settings_are_saved_and_loaded(self) -> None:
        settings = SpectrogramSettings(
            colour_map="Sunset",
            colour_scale="Phase",
            window_size=512,
            window_hop_level=3,
            bin_display="Peak Bins",
            normalize_columns=True,
            normalize_visible_area=False,
            grayscale=False,
            gain_db=12,
            threshold_db=-50,
            colour_rotation=32,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "spectrogram-settings.json"

            self.assertEqual(read_spectrogram_settings(path), SpectrogramSettings())
            write_spectrogram_settings(path, settings)

            self.assertEqual(read_spectrogram_settings(path), settings)

    def test_spectrogram_settings_migrate_legacy_log_scale(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "spectrogram-settings.json"
            path.write_text(
                '{"version": 1, "settings": {"frequency_scale": "Log"}}',
                encoding="utf-8",
            )

            settings = read_spectrogram_settings(path)

        self.assertEqual(settings.frequency_scale, "Linear")

    def test_spectrogram_settings_reject_invalid_saved_values(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "spectrogram-settings.json"
            path.write_text(
                '{"version": 1, "settings": {"window_hop_level": "invalid"}}',
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "option numérique"):
                read_spectrogram_settings(path)

    def _textgrid_visualizer(
        self, path: Path, source: str
    ) -> AudioVisualizer:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer._annotation_format = "textgrid"
        visualizer.annotation_path = path
        visualizer._textgrid_source = source
        visualizer.tiers = parse_textgrid(path)
        visualizer._linked_tier_indices = set()
        visualizer._undo_stack = []
        visualizer.before_annotation_edit = Mock()
        visualizer.selection = None
        visualizer._status = Mock()
        visualizer._update_tool_buttons = Mock()
        visualizer._redraw = Mock()
        return visualizer

    def test_reads_interval_tiers_and_quoted_text(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.TextGrid"
            path.write_text(LONG_TEXTGRID, encoding="utf-8")

            tiers = parse_textgrid(path)

        self.assertEqual([tier.name for tier in tiers], ["words", "phones"])
        self.assertEqual(tiers[0].intervals[0].text, "Bonjour")
        self.assertEqual(tiers[0].intervals[1].text, 'l"été')
        self.assertAlmostEqual(tiers[0].intervals[1].start, 0.4)

    def test_loads_utf16_big_endian_textgrid_with_bom(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.TextGrid"
            path.write_bytes(b"\xfe\xff" + LONG_TEXTGRID.encode("utf-16-be"))
            visualizer = AudioVisualizer.__new__(AudioVisualizer)
            visualizer._undo_stack = []
            visualizer.tiers = ()
            visualizer._visible_tier_indices = set()
            visualizer._linked_tier_indices = set()
            visualizer._selected_annotation = None
            visualizer._extended_boundary = None
            visualizer._update_tool_buttons = Mock()
            visualizer._status = Mock()
            visualizer._redraw = Mock()

            AudioVisualizer.load_textgrid(visualizer, path)

        self.assertEqual([tier.name for tier in visualizer.tiers], ["words", "phones"])
        self.assertIn("2 tier(s) chargé(s)", visualizer._status.set.call_args.args[0])

    def test_rejects_textgrid_without_interval_tiers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "empty.TextGrid"
            path.write_text('Object class = "TextGrid"\n', encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Aucun tier"):
                parse_textgrid(path)

    def test_reads_trs_sync_intervals_and_speaker_tiers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.trs"
            path.write_text(TRANSCRIBER_TRS, encoding="utf-8")

            tiers = parse_trs(path)

        self.assertEqual([tier.name for tier in tiers], ["Alice", "Bob"])
        self.assertEqual(
            [
                (interval.start, interval.end, interval.text)
                for interval in tiers[0].intervals
            ],
            [
                (0.0, 1.0, "Bonjour"),
                (1.0, 2.0, "tout va bien [rire] !"),
                (1.5, 3.0, "à bientôt"),
            ],
        )
        self.assertEqual(
            [
                (interval.start, interval.end, interval.text)
                for interval in tiers[1].intervals
            ],
            [(1.5, 3.0, "Salut")],
        )

    def test_trs_boundary_move_updates_the_sync_and_adjacent_segments(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.trs"
            path.write_text(TRANSCRIBER_TRS, encoding="utf-8")
            interval = parse_trs(path)[0].intervals[0]

            move_trs_boundary(path, interval, "end", 1.25)
            tiers = parse_trs(path)

        self.assertEqual(
            [
                (item.start, item.end, item.text)
                for item in tiers[0].intervals[:2]
            ],
            [(0.0, 1.25, "Bonjour"), (1.25, 2.0, "tout va bien [rire] !")],
        )
        self.assertEqual(tiers[1].intervals[0].start, 1.5)

    def test_trs_boundary_move_rejects_empty_intervals(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.trs"
            path.write_text(TRANSCRIBER_TRS, encoding="utf-8")
            interval = parse_trs(path)[0].intervals[0]

            with self.assertRaisesRegex(ValueError, "entre les points Sync"):
                move_trs_boundary(path, interval, "start", 1.0)

    def test_trs_boundary_addition_splits_the_selected_sync_segment(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.trs"
            path.write_text(TRANSCRIBER_TRS, encoding="utf-8")
            interval = parse_trs(path)[0].intervals[0]

            add_trs_boundary(path, interval, 0.5)
            updated = parse_trs(path)
            xml = path.read_text(encoding="utf-8")

        self.assertEqual(
            [
                (item.start, item.end, item.text)
                for item in updated[0].intervals[:3]
            ],
            [
                (0.0, 0.5, "Bonjour"),
                (0.5, 1.0, ""),
                (1.0, 2.0, "tout va bien [rire] !"),
            ],
        )
        self.assertIn('<Sync time="0.5"', xml)

    def test_trs_empty_turn_boundary_can_be_added_and_removed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.trs"
            path.write_text(TRANSCRIBER_TRS, encoding="utf-8")

            add_trs_turn(
                path, "spk2", 0.0, 1.0, "", boundary_time=0.5
            )
            tier = parse_trs(path)[1]
            self.assertEqual(
                [(item.start, item.end, item.text) for item in tier.intervals[:2]],
                [(0.0, 0.5, ""), (0.5, 1.0, "")],
            )

            remove_trs_boundary(path, tier.intervals[0], tier.intervals[1])
            merged = parse_trs(path)[1]

        self.assertEqual(
            [(item.start, item.end, item.text) for item in merged.intervals[:1]],
            [(0.0, 1.0, "")],
        )

    def test_trs_turn_edge_move_updates_turn_times_without_adding_syncs(self) -> None:
        trs = """<?xml version="1.0" encoding="UTF-8"?>
<Trans>
  <Speakers><Speaker id="spk1" name="Alice"/></Speakers>
  <Episode>
    <Section type="report" startTime="0" endTime="2">
      <Turn startTime="0" endTime="2" speaker="spk1">Bonjour</Turn>
    </Section>
  </Episode>
</Trans>
"""
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.trs"
            path.write_text(trs, encoding="utf-8")
            interval = parse_trs(path)[0].intervals[0]

            move_trs_boundary(path, interval, "start", 0.25)
            interval = parse_trs(path)[0].intervals[0]
            move_trs_boundary(path, interval, "end", 1.75)
            saved_xml = path.read_text(encoding="utf-8")
            updated = parse_trs(path)[0].intervals[0]

        self.assertEqual((updated.start, updated.end), (0.25, 1.75))
        self.assertIn('startTime="0.25" endTime="1.75"', saved_xml)
        self.assertNotIn("<Sync", saved_xml)

    def test_rejects_trs_with_invalid_sync_times(self) -> None:
        invalid_trs = TRANSCRIBER_TRS.replace('<Sync time="1"/>', '<Sync time="4"/>')
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "invalid.trs"
            path.write_text(invalid_trs, encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Sync"):
                parse_trs(path)

    def test_textgrid_editing_splits_intervals_and_preserves_other_tiers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.TextGrid"
            path.write_text(LONG_TEXTGRID, encoding="utf-8")
            tiers = parse_textgrid(path)
            edited = replace_tier_interval_range(tiers[0], 0.2, 0.7, 'mot "cité"')
            updated_tiers = (edited, tiers[1])

            source = save_textgrid(path, LONG_TEXTGRID, updated_tiers)
            reread = parse_textgrid(path)

        self.assertIn('name = "phones"', source)
        self.assertEqual(
            [
                (interval.start, interval.end, interval.text)
                for interval in reread[0].intervals
            ],
            [
                (0.0, 0.2, "Bonjour"),
                (0.2, 0.4, 'mot "cité"'),
                (0.4, 0.7, 'mot "cité"'),
                (0.7, 1.0, 'l"été'),
            ],
        )
        self.assertEqual(reread[1].intervals, tiers[1].intervals)

    def test_moving_textgrid_boundary_saves_the_updated_intervals(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.TextGrid"
            path.write_text(LONG_TEXTGRID, encoding="utf-8")
            visualizer = AudioVisualizer.__new__(AudioVisualizer)
            visualizer._annotation_format = "textgrid"
            visualizer.annotation_path = path
            visualizer._textgrid_source = LONG_TEXTGRID
            visualizer.tiers = parse_textgrid(path)
            visualizer._undo_stack = []
            visualizer.before_annotation_edit = Mock()
            visualizer.selection = None
            visualizer._status = Mock()
            visualizer._update_tool_buttons = Mock()
            visualizer._redraw = Mock()

            visualizer._move_annotation_boundary(0, 1, 0.6)
            reread = parse_textgrid(path)

        visualizer.before_annotation_edit.assert_called_once_with()
        self.assertEqual(
            [
                (interval.start, interval.end, interval.text)
                for interval in reread[0].intervals
            ],
            [(0.0, 0.6, "Bonjour"), (0.6, 1.0, 'l"été')],
        )

    def test_moving_trs_boundary_saves_and_refreshes_the_intervals(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.trs"
            path.write_text(TRANSCRIBER_TRS, encoding="utf-8")
            visualizer = AudioVisualizer.__new__(AudioVisualizer)
            visualizer._annotation_format = "trs"
            visualizer.annotation_path = path
            visualizer.tiers = parse_trs(path)
            visualizer._undo_stack = []
            visualizer.before_annotation_edit = Mock()
            visualizer.selection = None
            visualizer._status = Mock()
            visualizer._update_tool_buttons = Mock()
            visualizer._redraw = Mock()

            visualizer._move_trs_annotation_boundary(0, 0, "end", 1.25)
            reread = parse_trs(path)
            undo_result = visualizer._undo_last_annotation_edit()
            restored = parse_trs(path)
            restored_bytes = path.read_bytes()

        self.assertEqual(undo_result, "break")
        self.assertEqual(visualizer.before_annotation_edit.call_count, 2)
        self.assertEqual(
            [
                (interval.start, interval.end, interval.text)
                for interval in reread[0].intervals[:2]
            ],
            [(0.0, 1.25, "Bonjour"), (1.25, 2.0, "tout va bien [rire] !")],
        )
        self.assertEqual(restored[0].intervals[0].end, 1.0)
        self.assertEqual(restored_bytes, TRANSCRIBER_TRS.encode("utf-8"))

    def test_command_z_undoes_annotation_edits_in_reverse_order(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.TextGrid"
            path.write_text(LONG_TEXTGRID, encoding="utf-8")
            visualizer = AudioVisualizer.__new__(AudioVisualizer)
            visualizer._annotation_format = "textgrid"
            visualizer.annotation_path = path
            visualizer._textgrid_source = LONG_TEXTGRID
            visualizer.tiers = parse_textgrid(path)
            visualizer._visible_tier_indices = {0, 1}
            visualizer._undo_stack = []
            visualizer.before_annotation_edit = Mock()
            visualizer.selection = None
            visualizer._status = Mock()
            visualizer._update_tool_buttons = Mock()
            visualizer._redraw = Mock()

            visualizer._move_annotation_boundary(0, 1, 0.6)
            visualizer._move_annotation_boundary(0, 1, 0.7)
            first_undo = AudioVisualizer._on_undo_shortcut(
                visualizer, Mock(widget=visualizer)
            )
            after_first_undo = parse_textgrid(path)
            second_undo = AudioVisualizer._on_undo_shortcut(
                visualizer, Mock(widget=visualizer)
            )
            after_second_undo = parse_textgrid(path)
            restored_bytes = path.read_bytes()

        self.assertEqual(first_undo, "break")
        self.assertEqual(second_undo, "break")
        self.assertEqual(after_first_undo[0].intervals[0].end, 0.6)
        self.assertEqual(after_second_undo[0].intervals[0].end, 0.4)
        self.assertEqual(restored_bytes, LONG_TEXTGRID.encode("utf-8"))
        self.assertEqual(visualizer.before_annotation_edit.call_count, 4)

    def test_explicit_textgrid_save_writes_current_tier_state(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.TextGrid"
            path.write_text(LONG_TEXTGRID, encoding="utf-8")
            visualizer = AudioVisualizer.__new__(AudioVisualizer)
            visualizer._annotation_format = "textgrid"
            visualizer.annotation_path = path
            visualizer._textgrid_source = LONG_TEXTGRID
            tiers = list(parse_textgrid(path))
            tiers[0] = set_tier_interval_text(tiers[0], 0, "Saved")
            visualizer.tiers = tuple(tiers)
            visualizer._status = Mock()

            result = visualizer._save_current_annotation("textgrid")
            saved_tiers = parse_textgrid(path)

        self.assertEqual(result, "break")
        self.assertEqual(saved_tiers[0].intervals[0].text, "Saved")
        self.assertIn("enregistré", visualizer._status.set.call_args.args[0])

    def test_explicit_trs_save_validates_and_persists_open_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.trs"
            path.write_text(TRANSCRIBER_TRS, encoding="utf-8")
            visualizer = AudioVisualizer.__new__(AudioVisualizer)
            visualizer._annotation_format = "trs"
            visualizer.annotation_path = path
            visualizer.tiers = parse_trs(path)
            visualizer._status = Mock()

            result = visualizer._save_current_annotation("trs")
            saved_tiers = parse_trs(path)

        self.assertEqual(result, "break")
        self.assertEqual(saved_tiers[0].intervals[0].text, "Bonjour")
        self.assertIn("enregistré", visualizer._status.set.call_args.args[0])

    def test_command_s_saves_only_when_focus_is_in_visualizer(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer._save_current_annotation = Mock(return_value="break")
        child = Mock()
        child.master = visualizer

        result = AudioVisualizer._on_save_shortcut(
            visualizer, Mock(widget=child)
        )
        ignored_result = AudioVisualizer._on_save_shortcut(
            visualizer, Mock(widget=object())
        )

        self.assertEqual(result, "break")
        self.assertIsNone(ignored_result)
        visualizer._save_current_annotation.assert_called_once_with()

    def test_linked_boundary_move_uses_clicked_phone_tier_and_one_undo(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.TextGrid"
            path.write_text(LONG_TEXTGRID, encoding="utf-8")
            tiers = list(parse_textgrid(path))
            tiers[1] = split_tier_interval(tiers[1], 0.6)
            source = save_textgrid(path, LONG_TEXTGRID, tuple(tiers))
            visualizer = self._textgrid_visualizer(path, source)
            visualizer._linked_tier_indices = {0, 1}

            visualizer._move_annotation_boundary(1, 1, 0.7)
            moved = parse_textgrid(path)
            undo_result = visualizer._undo_last_annotation_edit()
            restored_bytes = path.read_bytes()

        self.assertAlmostEqual(moved[0].intervals[0].end, 0.7)
        self.assertAlmostEqual(moved[1].intervals[0].end, 0.7)
        self.assertEqual(undo_result, "break")
        self.assertEqual(restored_bytes, source.encode("utf-8"))
        self.assertEqual(visualizer.before_annotation_edit.call_count, 2)

    def test_linked_boundary_addition_splits_every_selected_tier(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.TextGrid"
            path.write_text(LONG_TEXTGRID, encoding="utf-8")
            visualizer = self._textgrid_visualizer(path, LONG_TEXTGRID)
            visualizer._linked_tier_indices = {0, 1}

            visualizer._add_annotation_boundary(1, 0.3)
            reread = parse_textgrid(path)

        self.assertEqual(len(visualizer._undo_stack), 1)
        self.assertEqual(
            [tier.intervals[0].end for tier in reread],
            [0.3, 0.3],
        )

    def test_linked_boundary_addition_keeps_existing_matching_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.TextGrid"
            path.write_text(LONG_TEXTGRID, encoding="utf-8")
            tiers = list(parse_textgrid(path))
            tiers[1] = split_tier_interval(tiers[1], 0.3)
            source = save_textgrid(path, LONG_TEXTGRID, tuple(tiers))
            visualizer = self._textgrid_visualizer(path, source)
            visualizer._linked_tier_indices = {0, 1}

            visualizer._add_annotation_boundary(0, 0.3)
            reread = parse_textgrid(path)

        self.assertEqual(
            [tier.intervals[0].end for tier in reread],
            [0.3, 0.3],
        )
        self.assertEqual(len(visualizer._undo_stack), 1)

    def test_linked_boundary_deletion_removes_nearest_bar_in_every_tier(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.TextGrid"
            path.write_text(LONG_TEXTGRID, encoding="utf-8")
            tiers = list(parse_textgrid(path))
            tiers[1] = split_tier_interval(tiers[1], 0.6)
            source = save_textgrid(path, LONG_TEXTGRID, tuple(tiers))
            visualizer = self._textgrid_visualizer(path, source)
            visualizer._linked_tier_indices = {0, 1}

            visualizer._delete_annotation_boundary(1, 1)
            reread = parse_textgrid(path)

        self.assertEqual([len(tier.intervals) for tier in reread], [1, 1])
        self.assertEqual(len(visualizer._undo_stack), 1)

    def test_linked_boundary_edit_is_atomic_when_a_tier_has_no_match(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.TextGrid"
            path.write_text(LONG_TEXTGRID, encoding="utf-8")
            visualizer = self._textgrid_visualizer(path, LONG_TEXTGRID)
            visualizer._linked_tier_indices = {0, 1}

            visualizer._move_annotation_boundary(0, 1, 0.6)

            self.assertEqual(path.read_text(encoding="utf-8"), LONG_TEXTGRID)
            self.assertEqual(visualizer._undo_stack, [])
            visualizer.before_annotation_edit.assert_not_called()

    def test_saves_new_interval_tier_to_textgrid(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.TextGrid"
            path.write_text(LONG_TEXTGRID, encoding="utf-8")
            tiers = parse_textgrid(path)
            generated = TextGridTier(
                "CV",
                (Interval(0.0, 0.4, "C"), Interval(0.4, 1.0, "V")),
                source_start=0.0,
                source_end=1.0,
            )

            source = save_textgrid(path, LONG_TEXTGRID, tiers + (generated,))
            reread = parse_textgrid(path)

        self.assertIn("size = 3", source)
        self.assertEqual([tier.name for tier in reread], ["words", "phones", "CV"])
        self.assertEqual(
            [(item.start, item.end, item.text) for item in reread[2].intervals],
            [(0.0, 0.4, "C"), (0.4, 1.0, "V")],
        )

    def test_textgrid_eraser_clears_text_without_removing_interval(self) -> None:
        tier = TextGridTier(
            "words",
            (Interval(0.0, 1.0, "Bonjour"), Interval(1.0, 2.0, "Salut")),
        )

        edited = clear_tier_interval(tier, 0)

        self.assertEqual(
            [(interval.start, interval.end, interval.text) for interval in edited.intervals],
            [(0.0, 1.0, ""), (1.0, 2.0, "Salut")],
        )

    def test_textgrid_edit_changes_only_selected_interval_text(self) -> None:
        tier = TextGridTier(
            "words",
            (Interval(0.0, 1.0, "Bonjour"), Interval(1.0, 2.0, "Salut")),
        )

        edited = set_tier_interval_text(tier, 1, "Au revoir")

        self.assertEqual(
            [(interval.start, interval.end, interval.text) for interval in edited.intervals],
            [(0.0, 1.0, "Bonjour"), (1.0, 2.0, "Au revoir")],
        )

    def test_textgrid_bar_removal_merges_adjacent_intervals(self) -> None:
        tier = TextGridTier(
            "words",
            (
                Interval(0.0, 1.0, "Bonjour"),
                Interval(1.0, 2.0, "le monde"),
                Interval(2.0, 3.0, "Salut"),
            ),
        )

        edited = merge_tier_intervals(tier, 1)

        self.assertEqual(
            [(interval.start, interval.end, interval.text) for interval in edited.intervals],
            [(0.0, 2.0, "Bonjour le monde"), (2.0, 3.0, "Salut")],
        )

    def test_textgrid_bar_removal_rejects_outer_or_noncontiguous_boundaries(self) -> None:
        tier = TextGridTier(
            "words", (Interval(0.0, 1.0, "A"), Interval(1.5, 2.0, "B"))
        )

        with self.assertRaisesRegex(ValueError, "contigus"):
            merge_tier_intervals(tier, 1)
        with self.assertRaisesRegex(ValueError, "barre"):
            merge_tier_intervals(tier, 0)

    def test_textgrid_bar_move_preserves_labels_and_adjacent_intervals(self) -> None:
        tier = TextGridTier(
            "words",
            (
                Interval(0.0, 1.0, "Bonjour"),
                Interval(1.0, 2.0, "le monde"),
                Interval(2.0, 3.0, "Salut"),
            ),
        )

        moved = move_tier_boundary(tier, 1, 1.4)

        self.assertEqual(
            [(interval.start, interval.end, interval.text) for interval in moved.intervals],
            [
                (0.0, 1.4, "Bonjour"),
                (1.4, 2.0, "le monde"),
                (2.0, 3.0, "Salut"),
            ],
        )

    def test_loading_trs_resets_unavailable_boundary_tool(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.trs"
            path.write_text(TRANSCRIBER_TRS, encoding="utf-8")
            visualizer = AudioVisualizer.__new__(AudioVisualizer)
            visualizer._undo_stack = []
            visualizer.tiers = ()
            visualizer._visible_tier_indices = set()
            visualizer._linked_tier_indices = set()
            visualizer._selected_annotation = None
            visualizer._extended_boundary = None
            visualizer.selection = (0.0, 1.0)
            visualizer._edit_mode = "add_boundary"
            visualizer._edit_mode_variable = Mock()
            visualizer._status = Mock()
            visualizer._update_tool_buttons = Mock()
            visualizer._redraw = Mock()

            visualizer.load_trs(path)

        self.assertEqual(visualizer._edit_mode, "select")
        self.assertIsNone(visualizer.selection)
        visualizer._edit_mode_variable.set.assert_called_once_with("select")

    def test_add_boundary_tool_is_enabled_for_trs(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.annotation_path = Path("sample.trs")
        visualizer._annotation_format = "trs"
        visualizer.tiers = (
            TextGridTier(
                "Locuteur 1",
                (Interval(0.0, 1.0, "#", source_turn_index=0, source_speaker_id="spk1"),),
            ),
        )
        visualizer._linked_tier_indices = set()
        visualizer._tool_buttons = {
            mode: Mock()
            for mode in (
                "select",
                "erase",
                "delete_boundary",
                "add_boundary",
                "move_boundary",
                "draw",
            )
        }
        visualizer.link_tiers_button = Mock()
        visualizer.save_trs_button = Mock()
        visualizer.save_textgrid_button = Mock()

        visualizer._update_tool_buttons()

        visualizer._tool_buttons["add_boundary"].configure.assert_called_once_with(
            state="normal"
        )
        visualizer._tool_buttons["delete_boundary"].configure.assert_called_once_with(
            state="disabled"
        )
        visualizer.save_trs_button.configure.assert_called_once_with(state="normal")
        visualizer.save_textgrid_button.configure.assert_called_once_with(
            state="disabled"
        )

    def test_add_boundary_tool_is_enabled_for_empty_trs_tier(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.annotation_path = Path("sample.trs")
        visualizer._annotation_format = "trs"
        visualizer.tiers = (TextGridTier("Locuteur 1", (), source_speaker_id="spk1"),)
        visualizer._linked_tier_indices = set()
        visualizer._tool_buttons = {
            mode: Mock()
            for mode in (
                "select",
                "erase",
                "delete_boundary",
                "add_boundary",
                "move_boundary",
                "draw",
            )
        }
        visualizer.link_tiers_button = Mock()
        visualizer.save_trs_button = Mock()
        visualizer.save_textgrid_button = Mock()

        visualizer._update_tool_buttons()

        visualizer._tool_buttons["add_boundary"].configure.assert_called_once_with(
            state="normal"
        )

    def test_delete_boundary_tool_is_enabled_for_a_trs_sync(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.annotation_path = Path("sample.trs")
        visualizer._annotation_format = "trs"
        visualizer.tiers = (
            TextGridTier(
                "Locuteur 1",
                (
                    Interval(
                        0.0, 0.5, "", source_turn_index=0, source_speaker_id="spk1"
                    ),
                    Interval(
                        0.5, 1.0, "", source_turn_index=0, source_speaker_id="spk1"
                    ),
                ),
            ),
        )
        visualizer._linked_tier_indices = set()
        visualizer._tool_buttons = {
            mode: Mock()
            for mode in (
                "select",
                "erase",
                "delete_boundary",
                "add_boundary",
                "move_boundary",
                "draw",
            )
        }
        visualizer.link_tiers_button = Mock()
        visualizer.save_trs_button = Mock()
        visualizer.save_textgrid_button = Mock()

        visualizer._update_tool_buttons()

        visualizer._tool_buttons["delete_boundary"].configure.assert_called_once_with(
            state="normal"
        )

    def test_delete_boundary_tool_is_enabled_for_a_trs_outer_edge(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.annotation_path = Path("sample.trs")
        visualizer._annotation_format = "trs"
        visualizer.duration = 1.0
        visualizer.tiers = (
            TextGridTier(
                "Locuteur 1",
                (Interval(0.2, 0.5, "#", source_turn_index=0, source_speaker_id="spk1"),),
            ),
        )
        visualizer._linked_tier_indices = set()
        visualizer._tool_buttons = {
            mode: Mock()
            for mode in (
                "select",
                "erase",
                "delete_boundary",
                "add_boundary",
                "move_boundary",
                "draw",
            )
        }
        visualizer.link_tiers_button = Mock()
        visualizer.save_trs_button = Mock()
        visualizer.save_textgrid_button = Mock()

        visualizer._update_tool_buttons()

        visualizer._tool_buttons["delete_boundary"].configure.assert_called_once_with(
            state="normal"
        )

    def test_textgrid_bar_move_rejects_invalid_or_empty_intervals(self) -> None:
        tier = TextGridTier(
            "words", (Interval(0.0, 1.0, "A"), Interval(1.0, 2.0, "B"))
        )

        for boundary_index, target_time in ((0, 0.5), (1, 0.0), (1, 2.0)):
            with self.subTest(boundary_index=boundary_index, target_time=target_time):
                with self.assertRaises(ValueError):
                    move_tier_boundary(tier, boundary_index, target_time)
        with self.assertRaisesRegex(ValueError, "contigus"):
            move_tier_boundary(
                TextGridTier(
                    "words",
                    (Interval(0.0, 0.9, "A"), Interval(1.0, 2.0, "B")),
                ),
                1,
                1.4,
            )

    def test_textgrid_bar_addition_splits_interval_and_keeps_text_on_left(self) -> None:
        tier = TextGridTier(
            "words", (Interval(0.0, 2.0, "Bonjour"),)
        )

        edited = split_tier_interval(tier, 0.75)

        self.assertEqual(
            [(interval.start, interval.end, interval.text) for interval in edited.intervals],
            [(0.0, 0.75, "Bonjour"), (0.75, 2.0, "")],
        )

    def test_textgrid_bar_addition_rejects_existing_or_outer_boundaries(self) -> None:
        tier = TextGridTier(
            "words", (Interval(0.0, 1.0, "A"), Interval(1.0, 2.0, "B"))
        )

        for time in (0.0, 1.0, 2.0):
            with self.subTest(time=time), self.assertRaisesRegex(ValueError, "intérieur"):
                split_tier_interval(tier, time)

    def test_textgrid_pencil_clamps_new_intervals_to_empty_tier_bounds(self) -> None:
        tier = TextGridTier("empty", (), source_start=1.0, source_end=4.0)

        edited = replace_tier_interval_range(tier, 0.0, 5.0, "nouveau")

        self.assertEqual(
            [(interval.start, interval.end, interval.text) for interval in edited.intervals],
            [(1.0, 4.0, "nouveau")],
        )

    def test_trs_eraser_preserves_other_turn_text_and_events(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.trs"
            path.write_text(TRANSCRIBER_TRS, encoding="utf-8")
            interval = parse_trs(path)[0].intervals[0]

            clear_trs_interval(path, interval)
            tiers = parse_trs(path)
            saved_xml = path.read_text(encoding="utf-8")

        self.assertNotIn("Bonjour", saved_xml)
        self.assertIn('<Event desc="rire" type="noise" extent="instantaneous" />', saved_xml)
        self.assertIn("Salut", saved_xml)
        self.assertEqual(
            [(item.start, item.end, item.text) for item in tiers[0].intervals],
            [
                (0.0, 1.0, ""),
                (1.0, 2.0, "tout va bien [rire] !"),
                (1.5, 3.0, "à bientôt"),
            ],
        )

    def test_trs_edit_changes_only_selected_sync_segment(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.trs"
            path.write_text(TRANSCRIBER_TRS, encoding="utf-8")
            interval = parse_trs(path)[0].intervals[0]

            set_trs_interval_text(path, interval, "Salut")
            tiers = parse_trs(path)

        self.assertEqual(
            [(item.start, item.end, item.text) for item in tiers[0].intervals],
            [(0.0, 1.0, "Salut"), (1.0, 2.0, "tout va bien [rire] !"), (1.5, 3.0, "à bientôt")],
        )

    def test_trs_pencil_adds_a_turn_without_replacing_existing_content(self) -> None:
        trs = """<?xml version="1.0" encoding="UTF-8"?>
<Trans>
  <Speakers><Speaker id="spk1" name="Alice"/></Speakers>
  <Episode><Section type="report" startTime="0" endTime="3">
    <Turn startTime="0" endTime="2" speaker="spk1"><Sync time="0"/>Bonjour</Turn>
  </Section></Episode>
</Trans>
"""
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.trs"
            path.write_text(trs, encoding="utf-8")

            add_trs_turn(path, "spk1", 2.0, 2.5, "Salut")
            tiers = parse_trs(path)
            saved_xml = path.read_text(encoding="utf-8")

        self.assertIn("Bonjour", saved_xml)
        self.assertEqual(
            [(interval.start, interval.end, interval.text) for interval in tiers[0].intervals],
            [(0.0, 2.0, "Bonjour"), (2.0, 2.5, "Salut")],
        )

    def test_trs_edit_preserves_declared_legacy_encoding(self) -> None:
        trs = """<?xml version="1.0" encoding="ISO-8859-1"?>
<Trans>
  <Speakers><Speaker id="spk1" name="Alice"/></Speakers>
  <Episode><Section type="report" startTime="0" endTime="3">
    <Turn startTime="0" endTime="1" speaker="spk1"><Sync time="0"/>Bonjour</Turn>
  </Section></Episode>
</Trans>
"""
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.trs"
            path.write_bytes(trs.encode("iso-8859-1"))

            add_trs_turn(path, "spk1", 1.0, 1.5, "café")

            saved_xml = path.read_bytes()
            tiers = parse_trs(path)

        self.assertIn(b'encoding="ISO-8859-1"', saved_xml)
        self.assertIn(b"caf\xe9", saved_xml)
        self.assertEqual(tiers[0].intervals[-1].text, "café")

    def test_waveform_envelope_is_bounded_by_pixel_width(self) -> None:
        samples = np.array([-1, 0, 0.5, 0.2, -0.5, 0.1], dtype=np.float32)

        lows, highs = waveform_peaks(samples, 3)

        np.testing.assert_allclose(lows, [-1, 0.2, -0.5])
        np.testing.assert_allclose(highs, [0, 0.5, 0.1])

    def test_waveform_does_not_cancel_opposite_stereo_channels(self) -> None:
        left = np.array([-1, 0, 0.5, 0.2], dtype=np.float32)
        samples = np.column_stack((left, -left))

        lows, highs = waveform_peaks(samples, 2)

        np.testing.assert_allclose(lows, [-1, -0.5])
        np.testing.assert_allclose(highs, [1, 0.5])

    def test_waveform_ppm_renders_a_bounded_envelope(self) -> None:
        image = waveform_ppm(np.array([-1.0, 0.0, 1.0]), width=3, height=11)

        self.assertTrue(image.startswith(b"P6\n3 11\n255\n"))
        pixels = np.frombuffer(image.split(b"\n", 3)[3], dtype=np.uint8).reshape(
            11, 3, 3
        )
        self.assertTrue(np.any(np.all(pixels == (52, 58, 104), axis=2)))
        np.testing.assert_array_equal(pixels[5, 0], (170, 177, 187))

    def test_waveform_amplitude_scale_shows_plus_and_minus_one(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()

        AudioVisualizer._draw_waveform_amplitude_scale(
            visualizer, top=AudioVisualizer.AXIS_HEIGHT
        )

        labels = [
            call.kwargs["text"]
            for call in visualizer.canvas.create_text.call_args_list
        ]
        positions = [
            call.args[1]
            for call in visualizer.canvas.create_text.call_args_list
        ]
        self.assertEqual(labels, ["1", "0", "-1"])
        np.testing.assert_allclose(
            positions,
            [39.2, 98.0, 156.8],
        )

    def test_estimate_formants_returns_f1_f2_and_f3_tracks(self) -> None:
        sample_rate = 16000
        time = np.arange(sample_rate // 2, dtype=np.float64) / sample_rate
        samples = (
            0.4 * np.sin(2 * np.pi * 500 * time)
            + 0.3 * np.sin(2 * np.pi * 1500 * time)
            + 0.2 * np.sin(2 * np.pi * 2500 * time)
        )

        times, tracks = estimate_formants(samples, sample_rate)

        self.assertEqual(len(tracks), 3)
        self.assertGreater(len(times), 0)
        self.assertTrue(all(track.shape == times.shape for track in tracks))
        self.assertTrue(all(np.any(np.isfinite(track)) for track in tracks))

    def test_draw_formants_overlays_tracks_at_frequency_positions(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.samples = np.zeros(3, dtype=np.float32)
        visualizer.sample_rate = 100
        visualizer._formants_visible = Mock()
        visualizer._formants_visible.get.return_value = True
        visualizer._formant_key = (id(visualizer.samples), 100)
        visualizer._formant_data = (
            np.array([0.0, 0.01, 0.02]),
            (
                np.array([500.0, 500.0, 500.0]),
                np.array([1500.0, 1500.0, 1500.0]),
                np.array([2500.0, 2500.0, 2500.0]),
            ),
        )
        visualizer._visible_track_range = Mock(return_value=(0, 2))
        visualizer.scale = 100.0

        AudioVisualizer._draw_formants(
            visualizer, track_width=100, top=300
        )

        self.assertEqual(visualizer.canvas.create_line.call_count, 3)
        first_track = visualizer.canvas.create_line.call_args_list[0]
        self.assertEqual(
            first_track.args[:6],
            (116.0, 515.625, 117.0, 515.625, 118.0, 515.625),
        )
        self.assertEqual(first_track.kwargs["tags"], ("formants", "formant-F1"))

    def test_waveform_render_only_processes_the_visible_samples(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.winfo_width.return_value = 100
        visualizer.canvas.canvasx.side_effect = lambda value: value + 400
        visualizer.samples = np.arange(1000, dtype=np.float32)
        visualizer._waveform_key = None
        visualizer._waveform_image = None
        visualizer._waveform_peak = None
        visualizer._status = Mock()

        with (
            patch("SpeechaRT.visualization.waveform_ppm", return_value=b"ppm") as render,
            patch("SpeechaRT.visualization.tk.PhotoImage"),
        ):
            AudioVisualizer._draw_waveform(visualizer, track_width=1000)

        np.testing.assert_array_equal(
            render.call_args.args[0], visualizer.samples[284:384]
        )
        self.assertEqual(render.call_args.args[1:3], (100, AudioVisualizer.WAVEFORM_HEIGHT))
        self.assertEqual(render.call_args.kwargs["normalization_peak"], 999.0)

    def test_spectrogram_render_requests_only_the_visible_samples(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.winfo_width.return_value = 100
        visualizer.canvas.canvasx.side_effect = lambda value: value + 400
        visualizer.samples = np.zeros(1000, dtype=np.float32)
        visualizer.sample_rate = 100
        visualizer.spectrogram_settings = SpectrogramSettings()
        visualizer._spectrogram_key = None
        visualizer._spectrogram_image = None
        visualizer._spectrogram_requested_key = None
        visualizer._spectrogram_pending_key = None
        visualizer._autoscale_visible_area = None
        visualizer._events = Mock()

        class ImmediateThread:
            def __init__(self, target, daemon):
                self.target = target

            def start(self):
                self.target()

        with (
            patch("SpeechaRT.visualization.spectrogram_ppm", return_value=b"ppm") as render,
            patch("SpeechaRT.visualization.threading.Thread", ImmediateThread),
        ):
            AudioVisualizer._draw_spectrogram(
                visualizer, track_width=1000, top=300
            )

        self.assertEqual(render.call_args.args[:4], (
            visualizer.samples, 100, 100, AudioVisualizer.SPECTROGRAM_HEIGHT
        ))
        self.assertEqual(render.call_args.args[4], visualizer.spectrogram_settings)
        self.assertEqual(render.call_args.args[5:], ((0, 100), (284, 384)))

    def test_spectrogram_cache_refreshes_when_zoom_changes_track_width(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.winfo_width.return_value = 1116
        visualizer.canvas.canvasx.side_effect = lambda value: value
        visualizer.samples = np.zeros(10000, dtype=np.float32)
        visualizer.sample_rate = 16000
        visualizer.spectrogram_settings = SpectrogramSettings()
        visualizer._spectrogram_key = None
        visualizer._spectrogram_image = None
        visualizer._spectrogram_requested_key = None
        visualizer._spectrogram_pending_key = None
        visualizer._autoscale_visible_area = None
        visualizer._events = Mock()

        class ImmediateThread:
            def __init__(self, target, daemon):
                self.target = target

            def start(self):
                self.target()

        with (
            patch(
                "SpeechaRT.visualization.spectrogram_ppm",
                return_value=b"ppm",
            ) as render,
            patch("SpeechaRT.visualization.threading.Thread", ImmediateThread),
        ):
            AudioVisualizer._draw_spectrogram(
                visualizer, track_width=1000, top=300
            )
            visualizer._spectrogram_key = visualizer._spectrogram_requested_key
            visualizer._spectrogram_image = Mock()
            visualizer._spectrogram_pending_key = None
            AudioVisualizer._draw_spectrogram(
                visualizer, track_width=1250, top=300
            )

        self.assertEqual(render.call_count, 2)
        self.assertEqual(render.call_args_list[0].args[6], (0, 10000))
        self.assertEqual(render.call_args_list[1].args[6], (0, 8000))

    def test_spectrogram_displays_a_fixed_frequency_scale_from_zero_to_8000_hz(
        self,
    ) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.samples = None
        visualizer.sample_rate = 16000
        visualizer.spectrogram_settings = SpectrogramSettings()

        AudioVisualizer._draw_spectrogram(
            visualizer, track_width=1000, top=300
        )

        text_labels = [
            call.kwargs["text"]
            for call in visualizer.canvas.create_text.call_args_list
        ]
        frequency_labels = [
            label for label in text_labels if label.endswith(" Hz")
        ]
        self.assertEqual(len(frequency_labels), 5)
        self.assertEqual(text_labels, ["Spectrogramme", *frequency_labels])
        self.assertEqual(
            frequency_labels,
            ["8000 Hz", "6000 Hz", "4000 Hz", "2000 Hz", "0 Hz"],
        )
        y_positions = [
            call.args[1]
            for call in visualizer.canvas.create_text.call_args_list
            if call.kwargs.get("text", "").endswith(" Hz")
        ]
        self.assertEqual(y_positions[0], 300)
        self.assertEqual(
            y_positions[2],
            300 + AudioVisualizer.SPECTROGRAM_HEIGHT / 2,
        )
        self.assertEqual(
            y_positions[-1], 300 + AudioVisualizer.SPECTROGRAM_HEIGHT
        )

    def test_zoom_button_allows_up_to_one_hundred_times_fit_scale(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.duration = 10.0
        visualizer.fit_scale = 10.0
        visualizer.scale = 120.0
        visualizer._redraw = Mock()

        AudioVisualizer.zoom(visualizer, 1.25)
        self.assertEqual(visualizer.scale, 150.0)

        visualizer.scale = 990.0
        AudioVisualizer.zoom(visualizer, 1.25)
        self.assertEqual(visualizer.scale, 1000.0)

    def test_selection_zoom_scale_fits_the_selected_time_range(self) -> None:
        scale = selection_zoom_scale((2.0, 4.0), usable_width=800, fit_scale=20)

        self.assertEqual(scale, 400)

    def test_selection_zoom_scale_does_not_zoom_out_past_fit(self) -> None:
        scale = selection_zoom_scale((0.0, 10.0), usable_width=800, fit_scale=100)

        self.assertEqual(scale, 100)

    def test_selection_zoom_scale_rejects_empty_range(self) -> None:
        with self.assertRaisesRegex(ValueError, "durée"):
            selection_zoom_scale((1.0, 1.0), usable_width=800, fit_scale=20)

    def test_playback_frame_range_uses_selected_time_bounds(self) -> None:
        self.assertEqual(playback_frame_range(10000, 1000, 1.25, 2.5), (1250, 2500))

    def test_playback_frame_range_clamps_to_audio_duration(self) -> None:
        self.assertEqual(playback_frame_range(1000, 1000, 0.8, 2.0), (800, 1000))

    def test_playback_frame_range_rejects_empty_range(self) -> None:
        with self.assertRaisesRegex(ValueError, "vide"):
            playback_frame_range(1000, 1000, 2.0, 3.0)

    def test_space_shortcut_toggles_playback(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer._toggle_playback = Mock()

        result = AudioVisualizer._on_playback_shortcut(visualizer, Mock())

        self.assertEqual(result, "break")
        visualizer._toggle_playback.assert_called_once_with()

    def test_shift_left_and_right_navigate_within_selected_tier(self) -> None:
        visualizer = self._annotation_navigation_visualizer()

        previous_result = AudioVisualizer._on_annotation_navigation(
            visualizer, Mock(keysym="Left")
        )
        next_result = AudioVisualizer._on_annotation_navigation(
            visualizer, Mock(keysym="Right")
        )

        self.assertEqual(previous_result, "break")
        self.assertEqual(next_result, "break")
        self.assertEqual(
            visualizer._select_annotation.call_args_list,
            [((0, 0), {"reveal": True}), ((0, 2), {"reveal": True})],
        )

    def test_shift_up_and_down_navigate_to_nearest_visible_tier_annotation(self) -> None:
        visualizer = self._annotation_navigation_visualizer()

        down_result = AudioVisualizer._on_annotation_navigation(
            visualizer, Mock(keysym="Down")
        )
        visualizer._selected_annotation = (1, 1)
        visualizer.selection = (1.4, 2.0)
        up_result = AudioVisualizer._on_annotation_navigation(
            visualizer, Mock(keysym="Up")
        )

        self.assertEqual(down_result, "break")
        self.assertEqual(up_result, "break")
        self.assertEqual(
            visualizer._select_annotation.call_args_list,
            [((1, 1), {"reveal": True}), ((0, 1), {"reveal": True})],
        )

    def test_annotation_navigation_does_not_wrap_at_tier_boundaries(self) -> None:
        visualizer = self._annotation_navigation_visualizer()
        visualizer._selected_annotation = (0, 0)
        visualizer.selection = (0.0, 1.0)

        previous_result = AudioVisualizer._on_annotation_navigation(
            visualizer, Mock(keysym="Left")
        )
        upper_tier_result = AudioVisualizer._on_annotation_navigation(
            visualizer, Mock(keysym="Up")
        )

        self.assertEqual(previous_result, "break")
        self.assertEqual(upper_tier_result, "break")
        visualizer._select_annotation.assert_not_called()
        self.assertEqual(visualizer._status.set.call_count, 2)

    @staticmethod
    def _annotation_navigation_visualizer() -> AudioVisualizer:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.tiers = (
            TextGridTier(
                "words",
                (
                    Interval(0.0, 1.0, "one"),
                    Interval(1.0, 2.0, "two"),
                    Interval(2.0, 3.0, "three"),
                ),
            ),
            TextGridTier(
                "phones",
                (
                    Interval(0.0, 1.4, "a"),
                    Interval(1.4, 2.0, "b"),
                    Interval(2.0, 3.0, "c"),
                ),
            ),
        )
        visualizer._visible_tier_indices = {0, 1}
        visualizer._edit_mode = "select"
        visualizer._selected_annotation = (0, 1)
        visualizer.selection = (1.0, 2.0)
        visualizer._select_annotation = Mock()
        visualizer._status = Mock()
        return visualizer

    def test_playback_stores_output_stream_clock_and_latency(self) -> None:
        stream = Mock(time=50.0, latency=0.1)
        sounddevice = Mock()
        sounddevice.PortAudioError = OSError
        sounddevice.get_stream.return_value = stream
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.samples = np.zeros((10000, 1), dtype=np.float32)
        visualizer.sample_rate = 1000
        visualizer.selection = (1.25, 2.5)
        visualizer._playback_active = False
        visualizer._status = Mock()
        visualizer.play_button = Mock()
        visualizer._video_player = Mock()
        visualizer._poll_playback = Mock()

        with patch.dict("sys.modules", {"sounddevice": sounddevice}):
            visualizer._toggle_playback()

        self.assertEqual(sounddevice.play.call_count, 1)
        play_args, play_kwargs = sounddevice.play.call_args
        np.testing.assert_array_equal(play_args[0], visualizer.samples[1250:2500])
        self.assertEqual(play_args[1], 1000)
        self.assertEqual(play_kwargs, {"blocking": False})
        self.assertEqual(visualizer._playback_stream_started_at, 50.0)
        self.assertEqual(visualizer._playback_output_latency, 0.1)
        self.assertEqual(visualizer._playback_start_time, 1.25)
        self.assertEqual(visualizer._playback_end_time, 2.5)
        visualizer._poll_playback.assert_called_once_with()

    def test_playback_cursor_tracks_output_stream_clock_and_latency(self) -> None:
        stream = Mock(active=True, time=12.25, latency=0.25)
        sounddevice = Mock()
        sounddevice.PortAudioError = OSError
        sounddevice.get_stream.return_value = stream
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer._playback_active = True
        visualizer._playback_stream_started_at = 10.0
        visualizer._playback_output_latency = 0.25
        visualizer._playback_start_time = 4.0
        visualizer._playback_end_time = 9.0
        visualizer._playback_poll_id = None
        visualizer._video_player = Mock()
        visualizer.canvas = Mock()
        visualizer.canvas.bbox.return_value = (0, 0, 500, 300)
        visualizer._x_for_time = Mock(return_value=180)
        visualizer.after = Mock(return_value="after#1")

        with patch.dict("sys.modules", {"sounddevice": sounddevice}):
            visualizer._poll_playback()

        self.assertEqual(visualizer.cursor, 6.0)
        visualizer._x_for_time.assert_called_once_with(6.0)
        visualizer.canvas.coords.assert_called_once_with(
            "playback-cursor", 180, 0, 180, 300
        )
        visualizer.after.assert_called_once_with(50, visualizer._poll_playback)

    def test_time_grid_stops_before_annotation_tiers(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.duration = 2.0
        visualizer.scale = 100
        visualizer.canvas = Mock()

        AudioVisualizer._draw_grid(visualizer, track_width=200)

        calls = visualizer.canvas.create_line.call_args_list
        self.assertTrue(calls)
        self.assertTrue(
            all(
                call.args[1] == AudioVisualizer.AXIS_HEIGHT
                and call.args[3]
                == AudioVisualizer.AXIS_HEIGHT + AudioVisualizer.WAVEFORM_HEIGHT
                for call in calls
            )
        )

    def test_tier_checkbox_toggles_visibility_without_starting_selection(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.canvasx.side_effect = lambda value: value
        visualizer.canvas.canvasy.side_effect = lambda value: value
        visualizer.tiers = (TextGridTier("words", ()),)
        visualizer._visible_tier_indices = {0}
        visualizer._status = Mock()
        visualizer._redraw = Mock()
        visualizer._begin_selection = Mock()
        event = Mock(x=12, y=AudioVisualizer.AXIS_HEIGHT + AudioVisualizer.WAVEFORM_HEIGHT + 20)

        result = AudioVisualizer._on_canvas_click(visualizer, event)

        self.assertEqual(result, "break")
        self.assertEqual(visualizer._visible_tier_indices, set())
        visualizer._redraw.assert_called_once_with()
        visualizer._begin_selection.assert_not_called()

    def test_delete_boundary_tool_targets_the_clicked_textgrid_bar(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.canvasx.side_effect = lambda value: value
        visualizer.canvas.canvasy.side_effect = lambda value: value
        visualizer.tiers = (
            TextGridTier(
                "words",
                (Interval(0.0, 1.0, "Bonjour"), Interval(1.0, 2.0, "Salut")),
            ),
        )
        visualizer._visible_tier_indices = {0}
        visualizer._edit_mode = "delete_boundary"
        visualizer._annotation_format = "textgrid"
        visualizer.scale = 100.0
        visualizer.duration = 2.0
        visualizer._delete_annotation_boundary = Mock()
        y = AudioVisualizer.AXIS_HEIGHT + AudioVisualizer.WAVEFORM_HEIGHT + 20
        event = Mock(x=AudioVisualizer.LEFT_MARGIN + 100, y=y)

        result = AudioVisualizer._on_canvas_click(visualizer, event)

        self.assertEqual(result, "break")
        visualizer._delete_annotation_boundary.assert_called_once_with(0, 1)

    def test_add_boundary_tool_splits_at_the_clicked_time(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.canvasx.side_effect = lambda value: value
        visualizer.canvas.canvasy.side_effect = lambda value: value
        visualizer.tiers = (
            TextGridTier("words", (Interval(0.0, 2.0, "Bonjour"),)),
        )
        visualizer._visible_tier_indices = {0}
        visualizer._annotation_format = "textgrid"
        visualizer._edit_mode = "add_boundary"
        visualizer.scale = 100.0
        visualizer.duration = 2.0
        visualizer._add_annotation_boundary = Mock()
        y = AudioVisualizer.AXIS_HEIGHT + AudioVisualizer.WAVEFORM_HEIGHT + 20
        event = Mock(x=AudioVisualizer.LEFT_MARGIN + 75, y=y)

        result = AudioVisualizer._on_canvas_click(visualizer, event)

        self.assertEqual(result, "break")
        visualizer._add_annotation_boundary.assert_called_once_with(0, 0.75)

    def test_add_boundary_tool_targets_trs_annotation(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.canvasx.side_effect = lambda value: value
        visualizer.canvas.canvasy.side_effect = lambda value: value
        visualizer.tiers = (
            TextGridTier(
                "Locuteur 1",
                (
                    Interval(
                        0.0,
                        2.0,
                        "pause",
                        source_turn_index=0,
                        source_speaker_id="spk1",
                    ),
                ),
            ),
        )
        visualizer._visible_tier_indices = {0}
        visualizer._annotation_format = "trs"
        visualizer._edit_mode = "add_boundary"
        visualizer.scale = 100.0
        visualizer.duration = 2.0
        visualizer._add_trs_annotation_boundary = Mock()
        y = AudioVisualizer.AXIS_HEIGHT + AudioVisualizer.WAVEFORM_HEIGHT + 20
        event = Mock(x=AudioVisualizer.LEFT_MARGIN + 75, y=y)

        result = AudioVisualizer._on_canvas_click(visualizer, event)

        self.assertEqual(result, "break")
        visualizer._add_trs_annotation_boundary.assert_called_once_with(0, 0.75)

    def test_add_boundary_tool_targets_an_empty_trs_gap(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.canvasx.side_effect = lambda value: value
        visualizer.canvas.canvasy.side_effect = lambda value: value
        visualizer.tiers = (
            TextGridTier(
                "Locuteur 1",
                (Interval(0.2, 0.5, "#", source_turn_index=0, source_speaker_id="spk1"),),
            ),
        )
        visualizer._visible_tier_indices = {0}
        visualizer._annotation_format = "trs"
        visualizer._edit_mode = "add_boundary"
        visualizer.scale = 100.0
        visualizer.duration = 1.0
        visualizer._add_trs_annotation_boundary = Mock()
        y = AudioVisualizer.AXIS_HEIGHT + AudioVisualizer.WAVEFORM_HEIGHT + 20
        event = Mock(x=AudioVisualizer.LEFT_MARGIN + 75, y=y)

        result = AudioVisualizer._on_canvas_click(visualizer, event)

        self.assertEqual(result, "break")
        visualizer._add_trs_annotation_boundary.assert_called_once_with(0, 0.75)

    def test_delete_boundary_tool_targets_an_internal_trs_sync(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.canvasx.side_effect = lambda value: value
        visualizer.canvas.canvasy.side_effect = lambda value: value
        visualizer.tiers = (
            TextGridTier(
                "Locuteur 1",
                (
                    Interval(
                        0.0, 0.5, "", source_turn_index=0, source_speaker_id="spk1"
                    ),
                    Interval(
                        0.5, 1.0, "", source_turn_index=0, source_speaker_id="spk1"
                    ),
                ),
            ),
        )
        visualizer._visible_tier_indices = {0}
        visualizer._annotation_format = "trs"
        visualizer._edit_mode = "delete_boundary"
        visualizer.scale = 100.0
        visualizer.duration = 1.0
        visualizer._status = Mock()
        visualizer._delete_annotation_boundary = Mock()
        y = AudioVisualizer.AXIS_HEIGHT + AudioVisualizer.WAVEFORM_HEIGHT + 20
        event = Mock(x=AudioVisualizer.LEFT_MARGIN + 50, y=y)

        result = AudioVisualizer._on_canvas_click(visualizer, event)

        self.assertEqual(result, "break")
        visualizer._delete_annotation_boundary.assert_called_once_with(0, 1)

    def test_delete_boundary_tool_extends_silence_turn_into_adjacent_gap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.trs"
            path.write_text(
                """<Trans>
<Speakers><Speaker id="spk1" name="Locuteur 1"/></Speakers>
<Episode><Section type="report" startTime="0" endTime="1">
<Turn startTime="0.2" endTime="0.5" speaker="spk1">#</Turn>
</Section></Episode></Trans>
""",
                encoding="utf-8",
            )
            visualizer = AudioVisualizer.__new__(AudioVisualizer)
            visualizer.canvas = Mock()
            visualizer.canvas.canvasx.side_effect = lambda value: value
            visualizer.canvas.canvasy.side_effect = lambda value: value
            visualizer.tiers = parse_trs(path)
            visualizer._visible_tier_indices = {0}
            visualizer._annotation_format = "trs"
            visualizer._edit_mode = "delete_boundary"
            visualizer.annotation_path = path
            visualizer.duration = 1.0
            visualizer.scale = 100.0
            visualizer._undo_stack = []
            visualizer.before_annotation_edit = None
            visualizer._capture_annotation_edit = Mock(
                return_value=(path, path.read_bytes())
            )
            visualizer._commit_annotation_edit = Mock()
            visualizer._status = Mock()
            visualizer._update_tool_buttons = Mock()
            visualizer._redraw = Mock()
            visualizer._extended_boundary = None
            y = AudioVisualizer.AXIS_HEIGHT + AudioVisualizer.WAVEFORM_HEIGHT + 20
            event = Mock(x=AudioVisualizer.LEFT_MARGIN + 20, y=y)

            result = AudioVisualizer._on_canvas_click(visualizer, event)
            intervals = parse_trs(path)[0].intervals

        self.assertEqual(result, "break")
        self.assertEqual(
            [(interval.start, interval.end, interval.text) for interval in intervals],
            [(0.0, 0.5, "#")],
        )
        self.assertEqual(
            visualizer._status.set.call_args.args[0],
            "Plage vide fusionnée avec l’annotation TRS et enregistrée.",
        )

    def test_extended_boundary_spans_signal_annotations_and_spectrogram(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.scale = 100.0
        visualizer._boundary_drag_start = None
        visualizer._boundary_drag_preview = None
        visualizer._extended_boundary = (1, 0.75)

        AudioVisualizer._draw_extended_boundary(visualizer, spectrogram_top=272)

        visualizer.canvas.create_line.assert_called_once_with(
            AudioVisualizer.LEFT_MARGIN + 75.0,
            AudioVisualizer.AXIS_HEIGHT,
            AudioVisualizer.LEFT_MARGIN + 75.0,
            272 + AudioVisualizer.SPECTROGRAM_HEIGHT,
            fill=TIER_COLORS[1][0],
            width=2,
            dash=(5, 3),
            tags=("extended-boundary",),
        )

    def test_boundary_drag_preview_spans_signal_annotations_and_spectrogram(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.scale = 100.0
        visualizer._boundary_drag_start = Mock(tier_index=0)
        visualizer._boundary_drag_preview = 1.25
        visualizer._extended_boundary = None

        AudioVisualizer._draw_extended_boundary(visualizer, spectrogram_top=272)

        visualizer.canvas.create_line.assert_called_once_with(
            AudioVisualizer.LEFT_MARGIN + 125.0,
            AudioVisualizer.AXIS_HEIGHT,
            AudioVisualizer.LEFT_MARGIN + 125.0,
            272 + AudioVisualizer.SPECTROGRAM_HEIGHT,
            fill="#2563eb",
            width=2,
            dash=(4, 2),
            tags=("boundary-drag-preview",),
        )

    def test_annotate_drag_selection_is_confined_to_its_tier(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.scale = 100.0
        visualizer.selection = (0.4, 1.2)
        visualizer._edit_drag_start = (1, 0.4)
        visualizer.tiers = (
            TextGridTier("words", ()),
            TextGridTier("phones", ()),
        )
        visualizer._visible_tier_indices = {0, 1}
        visualizer._selection_overlay_key = None
        visualizer._selection_overlay = None
        _row_top, row_height = AudioVisualizer._tier_row_layout(visualizer)[1]
        tier_top = AudioVisualizer.AXIS_HEIGHT + AudioVisualizer.WAVEFORM_HEIGHT
        overlay_top = tier_top + _row_top
        overlay_height = round(row_height)

        with patch("SpeechaRT.visualization.tk.PhotoImage") as photo_image:
            AudioVisualizer._draw_selection(
                visualizer,
                content_height=500,
                track_width=200,
            )

        visualizer.canvas.create_image.assert_called_once_with(
            AudioVisualizer.LEFT_MARGIN + 40.0,
            overlay_top,
            anchor="nw",
            image=photo_image.return_value,
        )
        visualizer.canvas.create_rectangle.assert_called_once_with(
            AudioVisualizer.LEFT_MARGIN + 40.0,
            overlay_top,
            AudioVisualizer.LEFT_MARGIN + 120.0,
            overlay_top + overlay_height,
            fill="",
            outline="#738be0",
        )

    def test_right_drag_pans_in_both_directions(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.canvasx.return_value = 200.0
        visualizer.canvas.winfo_width.return_value = 300
        visualizer.duration = 10.0
        visualizer.scale = 100.0

        self.assertEqual(
            AudioVisualizer._begin_pan(visualizer, Mock(x=100)),
            "break",
        )
        self.assertEqual(
            AudioVisualizer._pan_canvas(visualizer, Mock(x=80)),
            "break",
        )
        visualizer.canvas.xview_moveto.assert_called_once_with(220 / 1128)

        visualizer.canvas.xview_moveto.reset_mock()
        AudioVisualizer._begin_pan(visualizer, Mock(x=100))
        AudioVisualizer._pan_canvas(visualizer, Mock(x=120))
        visualizer.canvas.xview_moveto.assert_called_once_with(180 / 1128)

    def test_horizontal_trackpad_scroll_moves_the_view_smoothly(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.canvasx.return_value = 200.0
        visualizer.canvas.winfo_width.return_value = 300
        visualizer.duration = 10.0
        visualizer.scale = 100.0
        visualizer.tk = Mock()
        visualizer.tk.call.return_value = "aqua"

        result = AudioVisualizer._on_horizontal_mousewheel(
            visualizer, Mock(delta=2)
        )

        self.assertEqual(result, "break")
        visualizer.canvas.xview_moveto.assert_called_once_with(184 / 1128)

    def test_touchpad_scroll_uses_its_horizontal_delta_and_clamps(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.canvasx.return_value = 0.0
        visualizer.canvas.winfo_width.return_value = 300
        visualizer.duration = 10.0
        visualizer.scale = 100.0
        visualizer.tk = Mock()
        visualizer.tk.call.return_value = (5, 0)

        result = AudioVisualizer._on_touchpad_scroll(
            visualizer, Mock(delta=12345)
        )

        self.assertEqual(result, "break")
        visualizer.tk.call.assert_called_once_with(
            "tk::PreciseScrollDeltas", 12345
        )
        visualizer.canvas.xview_moveto.assert_called_once_with(0.0)

    def test_right_drag_pan_stays_within_scroll_limits(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.canvasx.return_value = 0.0
        visualizer.canvas.winfo_width.return_value = 300
        visualizer.duration = 10.0
        visualizer.scale = 100.0

        AudioVisualizer._begin_pan(visualizer, Mock(x=100))
        AudioVisualizer._pan_canvas(visualizer, Mock(x=200))
        visualizer.canvas.xview_moveto.assert_called_once_with(0.0)

        visualizer.canvas.xview_moveto.reset_mock()
        visualizer.canvas.canvasx.return_value = 828.0
        AudioVisualizer._begin_pan(visualizer, Mock(x=100))
        AudioVisualizer._pan_canvas(visualizer, Mock(x=0))
        visualizer.canvas.xview_moveto.assert_called_once_with(828 / 1128)

    def test_ending_right_drag_resets_pan_state_and_cursor(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer._pan_drag_start = (100.0, 200.0)

        result = AudioVisualizer._end_pan(visualizer, Mock())

        self.assertEqual(result, "break")
        self.assertIsNone(visualizer._pan_drag_start)
        visualizer.canvas.configure.assert_called_once_with(cursor="")

    def test_annotate_tool_click_replaces_the_clicked_interval(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.canvasx.side_effect = lambda value: value
        visualizer.canvas.canvasy.side_effect = lambda value: value
        visualizer.tiers = (
            TextGridTier("words", (Interval(0.0, 1.5, "Bonjour"),)),
        )
        visualizer._visible_tier_indices = {0}
        visualizer._annotation_format = "textgrid"
        visualizer._edit_mode = "draw"
        visualizer._edit_drag_start = None
        visualizer._boundary_drag_start = None
        visualizer._boundary_drag_preview = None
        visualizer._selection_start = None
        visualizer.scale = 100.0
        visualizer.duration = 2.0
        visualizer.selection = None
        visualizer._status = Mock()
        visualizer._redraw = Mock()
        visualizer._add_annotation = Mock()
        y = AudioVisualizer.AXIS_HEIGHT + AudioVisualizer.WAVEFORM_HEIGHT + 20
        click = Mock(x=AudioVisualizer.LEFT_MARGIN + 40, y=y)

        result = AudioVisualizer._on_canvas_click(visualizer, click)
        AudioVisualizer._end_selection(visualizer, click)

        self.assertEqual(result, "break")
        visualizer._add_annotation.assert_called_once_with(0, 0.0, 1.5)

    def test_annotate_tool_drag_replaces_the_selected_range(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.canvasx.side_effect = lambda value: value
        visualizer.canvas.canvasy.side_effect = lambda value: value
        visualizer.tiers = (TextGridTier("words", ()),)
        visualizer._visible_tier_indices = {0}
        visualizer._annotation_format = "textgrid"
        visualizer._edit_mode = "draw"
        visualizer._edit_drag_start = None
        visualizer._boundary_drag_start = None
        visualizer._boundary_drag_preview = None
        visualizer._selection_start = None
        visualizer.scale = 100.0
        visualizer.duration = 2.0
        visualizer.selection = None
        visualizer._status = Mock()
        visualizer._redraw = Mock()
        visualizer._add_annotation = Mock()
        y = AudioVisualizer.AXIS_HEIGHT + AudioVisualizer.WAVEFORM_HEIGHT + 20
        start = Mock(x=AudioVisualizer.LEFT_MARGIN + 40, y=y)
        end = Mock(x=AudioVisualizer.LEFT_MARGIN + 120, y=y)

        result = AudioVisualizer._on_canvas_click(visualizer, start)
        AudioVisualizer._drag_selection(visualizer, end)
        AudioVisualizer._end_selection(visualizer, end)

        self.assertEqual(result, "break")
        visualizer._add_annotation.assert_called_once_with(0, 0.4, 1.2)

    def test_annotate_dialog_is_prefilled_with_existing_interval_text(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.tiers = (
            TextGridTier(
                "words",
                (
                    Interval(0.0, 0.5, ""),
                    Interval(0.5, 1.0, "bonjour"),
                    Interval(1.0, 1.5, "salut"),
                ),
            ),
        )
        visualizer.winfo_toplevel = Mock()
        visualizer._status = Mock()

        with patch(
            "SpeechaRT.visualization.simpledialog.askstring", return_value=None
        ) as askstring:
            visualizer._add_annotation(0, 0.6, 0.9)

        self.assertEqual(askstring.call_args.kwargs["initialvalue"], "bonjour")

    def test_move_boundary_tool_drags_the_selected_textgrid_bar(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.canvasx.side_effect = lambda value: value
        visualizer.canvas.canvasy.side_effect = lambda value: value
        visualizer.canvas.focus_set = Mock()
        visualizer.tiers = (
            TextGridTier(
                "words",
                (Interval(0.0, 1.0, "Bonjour"), Interval(1.0, 2.0, "Salut")),
            ),
        )
        visualizer._visible_tier_indices = {0}
        visualizer._annotation_format = "textgrid"
        visualizer._edit_mode = "move_boundary"
        visualizer._boundary_drag_start = None
        visualizer._boundary_drag_preview = None
        visualizer.scale = 100.0
        visualizer.duration = 2.0
        visualizer._status = Mock()
        visualizer._redraw = Mock()
        visualizer._move_annotation_boundary = Mock()
        visualizer._add_annotation_boundary = Mock()
        y = AudioVisualizer.AXIS_HEIGHT + AudioVisualizer.WAVEFORM_HEIGHT + 20
        click = Mock(x=AudioVisualizer.LEFT_MARGIN + 100, y=y)
        drag = Mock(x=AudioVisualizer.LEFT_MARGIN + 140, y=y)

        result = AudioVisualizer._on_canvas_click(visualizer, click)
        AudioVisualizer._drag_selection(visualizer, drag)
        AudioVisualizer._end_selection(visualizer, drag)

        self.assertEqual(result, "break")
        self.assertIsNone(visualizer._boundary_drag_start)
        self.assertIsNone(visualizer._boundary_drag_preview)
        visualizer._move_annotation_boundary.assert_called_once_with(0, 1, 1.4)
        visualizer._add_annotation_boundary.assert_not_called()

    def test_move_boundary_tool_drags_a_trs_interval_edge(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.canvasx.side_effect = lambda value: value
        visualizer.canvas.canvasy.side_effect = lambda value: value
        visualizer.canvas.focus_set = Mock()
        visualizer.tiers = (
            TextGridTier(
                "Alice",
                (
                    Interval(
                        0.0,
                        1.0,
                        "Bonjour",
                        source_turn_index=0,
                        source_speaker_id="spk1",
                    ),
                ),
            ),
        )
        visualizer._visible_tier_indices = {0}
        visualizer._annotation_format = "trs"
        visualizer._edit_mode = "move_boundary"
        visualizer._boundary_drag_start = None
        visualizer._boundary_drag_preview = None
        visualizer.scale = 100.0
        visualizer.duration = 2.0
        visualizer._status = Mock()
        visualizer._redraw = Mock()
        visualizer._move_trs_annotation_boundary = Mock()
        y = AudioVisualizer.AXIS_HEIGHT + AudioVisualizer.WAVEFORM_HEIGHT + 20
        click = Mock(x=AudioVisualizer.LEFT_MARGIN + 100, y=y)
        drag = Mock(x=AudioVisualizer.LEFT_MARGIN + 140, y=y)

        result = AudioVisualizer._on_canvas_click(visualizer, click)
        AudioVisualizer._drag_selection(visualizer, drag)
        AudioVisualizer._end_selection(visualizer, drag)

        self.assertEqual(result, "break")
        self.assertIsNone(visualizer._boundary_drag_start)
        self.assertIsNone(visualizer._boundary_drag_preview)
        visualizer._move_trs_annotation_boundary.assert_called_once_with(
            0, 0, "end", 1.4
        )

    def test_annotate_tool_can_drag_a_trs_boundary(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.canvasx.side_effect = lambda value: value
        visualizer.canvas.canvasy.side_effect = lambda value: value
        visualizer.canvas.focus_set = Mock()
        visualizer.tiers = (
            TextGridTier(
                "Locuteur 1",
                (Interval(0.2, 0.5, "#", source_turn_index=0, source_speaker_id="spk1"),),
            ),
        )
        visualizer._visible_tier_indices = {0}
        visualizer._annotation_format = "trs"
        visualizer._edit_mode = "draw"
        visualizer._edit_drag_start = None
        visualizer._boundary_drag_start = None
        visualizer._boundary_drag_preview = None
        visualizer.scale = 100.0
        visualizer.duration = 1.0
        visualizer.selection = None
        visualizer._status = Mock()
        visualizer._redraw = Mock()
        visualizer._move_trs_annotation_boundary = Mock()
        y = AudioVisualizer.AXIS_HEIGHT + AudioVisualizer.WAVEFORM_HEIGHT + 20
        click = Mock(x=AudioVisualizer.LEFT_MARGIN + 20, y=y)
        drag = Mock(x=AudioVisualizer.LEFT_MARGIN + 15, y=y)

        result = AudioVisualizer._on_canvas_click(visualizer, click)
        AudioVisualizer._drag_selection(visualizer, drag)
        AudioVisualizer._end_selection(visualizer, drag)

        self.assertEqual(result, "break")
        visualizer._move_trs_annotation_boundary.assert_called_once_with(
            0, 0, "start", 0.15
        )

    def test_annotate_tool_click_on_trs_boundary_selects_annotation(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.canvasx.side_effect = lambda value: value
        visualizer.canvas.canvasy.side_effect = lambda value: value
        visualizer.canvas.focus_set = Mock()
        visualizer.tiers = (
            TextGridTier(
                "Locuteur 1",
                (Interval(0.2, 0.5, "#", source_turn_index=0, source_speaker_id="spk1"),),
            ),
        )
        visualizer._visible_tier_indices = {0}
        visualizer._annotation_format = "trs"
        visualizer._edit_mode = "draw"
        visualizer._edit_drag_start = None
        visualizer._boundary_drag_start = None
        visualizer._boundary_drag_preview = None
        visualizer.scale = 100.0
        visualizer.duration = 1.0
        visualizer.selection = None
        visualizer._status = Mock()
        visualizer._redraw = Mock()
        visualizer._select_annotation = Mock()
        y = AudioVisualizer.AXIS_HEIGHT + AudioVisualizer.WAVEFORM_HEIGHT + 20
        click = Mock(x=AudioVisualizer.LEFT_MARGIN + 50, y=y)

        result = AudioVisualizer._on_canvas_click(visualizer, click)
        AudioVisualizer._end_selection(visualizer, click)

        self.assertEqual(result, "break")
        visualizer._select_annotation.assert_called_once_with(0, 0)

    def test_trs_drawing_shows_both_edges_of_each_interval(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.duration = 2.0
        visualizer.scale = 100.0
        visualizer.tiers = (
            TextGridTier("Alice", (Interval(0.5, 1.5, "Bonjour"),)),
        )
        visualizer._visible_tier_indices = {0}
        visualizer._annotation_format = "trs"

        AudioVisualizer._draw_tiers(visualizer, track_width=200, tier_top=260)

        annotation_lines = [
            call.args
            for call in visualizer.canvas.create_line.call_args_list
            if call.kwargs.get("width") == 2
            and call.args[0] >= AudioVisualizer.LEFT_MARGIN
        ]
        tier_bottom = 260 + AudioVisualizer._tier_row_layout(visualizer)[0][1]
        self.assertEqual(
            annotation_lines,
            [
                (
                    AudioVisualizer.LEFT_MARGIN + 50.0,
                    260,
                    AudioVisualizer.LEFT_MARGIN + 50.0,
                    tier_bottom,
                ),
                (
                    AudioVisualizer.LEFT_MARGIN + 150.0,
                    260,
                    AudioVisualizer.LEFT_MARGIN + 150.0,
                    tier_bottom,
                ),
            ],
        )

    def test_double_click_in_annotation_requests_text_edit(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.canvasx.side_effect = lambda value: value
        visualizer.canvas.canvasy.side_effect = lambda value: value
        visualizer.tiers = (
            TextGridTier("words", (Interval(0.0, 2.0, "Bonjour"),)),
        )
        visualizer._visible_tier_indices = {0}
        visualizer._edit_mode = "select"
        visualizer.scale = 100.0
        visualizer.duration = 2.0
        visualizer._edit_annotation_text = Mock()
        y = AudioVisualizer.AXIS_HEIGHT + AudioVisualizer.WAVEFORM_HEIGHT + 20
        event = Mock(x=AudioVisualizer.LEFT_MARGIN + 75, y=y)

        result = AudioVisualizer._on_annotation_double_click(visualizer, event)

        self.assertEqual(result, "break")
        visualizer._edit_annotation_text.assert_called_once_with(0, 0)

    def test_double_click_on_trs_boundary_requests_text_edit(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.canvasx.side_effect = lambda value: value
        visualizer.canvas.canvasy.side_effect = lambda value: value
        visualizer.tiers = (
            TextGridTier(
                "Locuteur 1",
                (
                    Interval(0.2, 0.5, "#", source_turn_index=0, source_speaker_id="spk1"),
                    Interval(0.8, 0.9, "#", source_turn_index=1, source_speaker_id="spk1"),
                ),
            ),
        )
        visualizer._visible_tier_indices = {0}
        visualizer._edit_mode = "draw"
        visualizer._annotation_format = "trs"
        visualizer.scale = 100.0
        visualizer.duration = 1.0
        visualizer._edit_annotation_text = Mock()
        y = AudioVisualizer.AXIS_HEIGHT + AudioVisualizer.WAVEFORM_HEIGHT + 20
        event = Mock(x=AudioVisualizer.LEFT_MARGIN + 50, y=y)

        result = AudioVisualizer._on_annotation_double_click(visualizer, event)

        self.assertEqual(result, "break")
        visualizer._edit_annotation_text.assert_called_once_with(0, 0)

    def test_clicking_trs_boundary_selects_adjacent_annotation(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.canvasx.side_effect = lambda value: value
        visualizer.canvas.canvasy.side_effect = lambda value: value
        visualizer.canvas.focus_set = Mock()
        visualizer.tiers = (
            TextGridTier(
                "Locuteur 1",
                (
                    Interval(0.2, 0.5, "#", source_turn_index=0, source_speaker_id="spk1"),
                    Interval(0.8, 0.9, "#", source_turn_index=1, source_speaker_id="spk1"),
                ),
            ),
        )
        visualizer._visible_tier_indices = {0}
        visualizer._edit_mode = "select"
        visualizer.scale = 100.0
        visualizer.duration = 1.0
        visualizer._status = Mock()
        visualizer._select_annotation = Mock()
        y = AudioVisualizer.AXIS_HEIGHT + AudioVisualizer.WAVEFORM_HEIGHT + 20
        event = Mock(x=AudioVisualizer.LEFT_MARGIN + 50, y=y)

        result = AudioVisualizer._on_canvas_click(visualizer, event)

        self.assertEqual(result, "break")
        visualizer._select_annotation.assert_called_once_with(0, 0)

    def test_selecting_empty_trs_gap_selects_and_zooms_the_whole_gap(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.canvasx.side_effect = lambda value: value
        visualizer.canvas.canvasy.side_effect = lambda value: value
        visualizer.tiers = (
            TextGridTier(
                "Locuteur 1",
                (
                    Interval(0.2, 0.5, "#", source_turn_index=0, source_speaker_id="spk1"),
                    Interval(0.8, 0.9, "#", source_turn_index=1, source_speaker_id="spk1"),
                ),
            ),
        )
        visualizer._visible_tier_indices = {0}
        visualizer._annotation_format = "trs"
        visualizer._edit_mode = "select"
        visualizer.scale = 100.0
        visualizer.duration = 1.0
        visualizer.fit_scale = 100.0
        visualizer._selected_annotation = (0, 0)
        visualizer._selection_start = None
        visualizer.selection = None
        visualizer.cursor = 0.0
        visualizer._video_player = Mock()
        visualizer._status = Mock()
        visualizer._redraw = Mock()
        y = AudioVisualizer.AXIS_HEIGHT + AudioVisualizer.WAVEFORM_HEIGHT + 20
        event = Mock(x=AudioVisualizer.LEFT_MARGIN + 65, y=y)

        result = AudioVisualizer._on_canvas_click(visualizer, event)

        self.assertEqual(result, "break")
        self.assertEqual(visualizer.selection, (0.5, 0.8))
        self.assertIsNone(visualizer._selected_annotation)
        visualizer.canvas.focus_set.assert_called_once_with()
        visualizer._video_player.set_timeline_position.assert_called_once_with(
            0.5, force=True
        )

        visualizer.canvas.winfo_width.return_value = 900
        zoom_result = AudioVisualizer._zoom_to_selection(visualizer)

        self.assertEqual(zoom_result, "break")
        self.assertGreater(visualizer.scale, 100.0)
        visualizer.canvas.xview_moveto.assert_called_once()

    def test_annotate_uses_a_gap_selected_before_switching_tools(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.canvasx.side_effect = lambda value: value
        visualizer.canvas.canvasy.side_effect = lambda value: value
        visualizer.tiers = (
            TextGridTier(
                "Locuteur 1",
                (
                    Interval(0.2, 0.5, "#", source_turn_index=0, source_speaker_id="spk1"),
                    Interval(0.8, 0.9, "#", source_turn_index=1, source_speaker_id="spk1"),
                ),
            ),
        )
        visualizer._visible_tier_indices = {0}
        visualizer._annotation_format = "trs"
        visualizer._edit_mode = "select"
        visualizer.scale = 100.0
        visualizer.duration = 1.0
        visualizer.selection = None
        visualizer._selected_annotation = None
        visualizer._selection_start = None
        visualizer._edit_drag_start = None
        visualizer._boundary_drag_start = None
        visualizer._boundary_drag_preview = None
        visualizer._edit_mode_variable = Mock()
        visualizer._video_player = Mock()
        visualizer._status = Mock()
        visualizer._redraw = Mock()
        visualizer._add_annotation = Mock()
        y = AudioVisualizer.AXIS_HEIGHT + AudioVisualizer.WAVEFORM_HEIGHT + 20
        event = Mock(x=AudioVisualizer.LEFT_MARGIN + 65, y=y)

        select_result = AudioVisualizer._on_canvas_click(visualizer, event)
        AudioVisualizer._set_edit_mode(visualizer, "draw")
        annotate_result = AudioVisualizer._on_canvas_click(visualizer, event)

        self.assertEqual(select_result, "break")
        self.assertEqual(annotate_result, "break")
        self.assertEqual(visualizer.selection, (0.5, 0.8))
        visualizer._add_annotation.assert_called_once_with(0, 0.5, 0.8)

    def test_selecting_an_annotation_focuses_canvas_for_enter_zoom(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.canvas.canvasx.side_effect = lambda value: value
        visualizer.canvas.canvasy.side_effect = lambda value: value
        visualizer.tiers = (
            TextGridTier("words", (Interval(1.0, 2.0, "Bonjour"),)),
        )
        visualizer._visible_tier_indices = {0}
        visualizer._edit_mode = "select"
        visualizer.duration = 3.0
        visualizer.scale = 100.0
        visualizer.fit_scale = 10.0
        visualizer.selection = None
        visualizer.cursor = 0.0
        visualizer._video_player = Mock()
        visualizer._status = Mock()
        visualizer._redraw = Mock()
        y = AudioVisualizer.AXIS_HEIGHT + AudioVisualizer.WAVEFORM_HEIGHT + 20
        event = Mock(x=AudioVisualizer.LEFT_MARGIN + 150, y=y)

        result = AudioVisualizer._on_canvas_click(visualizer, event)

        self.assertEqual(result, "break")
        self.assertEqual(visualizer.selection, (1.0, 2.0))
        visualizer.canvas.focus_set.assert_called_once_with()
        visualizer.canvas.winfo_width.return_value = 900

        zoom_result = AudioVisualizer._zoom_to_selection(visualizer)

        self.assertEqual(zoom_result, "break")
        self.assertEqual(visualizer.scale, 772.0)
        visualizer.canvas.xview_moveto.assert_called_once()

    def test_hidden_tier_keeps_its_label_but_does_not_draw_annotation_text(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.duration = 1.0
        visualizer.scale = 100
        visualizer.tiers = (
            TextGridTier("words", (Interval(0.0, 0.5, "Bonjour"),)),
            TextGridTier("phones", (Interval(0.0, 0.5, "b o n"),)),
        )
        visualizer._visible_tier_indices = {1}
        visualizer._annotation_format = "textgrid"

        AudioVisualizer._draw_tiers(visualizer, track_width=100, tier_top=260)

        drawn_text = {
            call.kwargs.get("text")
            for call in visualizer.canvas.create_text.call_args_list
        }
        self.assertIn("words", drawn_text)
        self.assertIn("phones", drawn_text)
        self.assertNotIn("Bonjour", drawn_text)
        self.assertIn("b o n", drawn_text)
        phone_label = next(
            call
            for call in visualizer.canvas.create_text.call_args_list
            if call.kwargs.get("text") == "b o n"
        )
        self.assertEqual(phone_label.kwargs["font"], ("", 13))

    def test_hidden_tier_compacts_while_visible_tiers_expand(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.tiers = (
            TextGridTier("words", ()),
            TextGridTier("phones", ()),
            TextGridTier("tokens", ()),
        )
        visualizer._visible_tier_indices = {0, 2}

        rows = AudioVisualizer._tier_row_layout(visualizer)

        self.assertEqual([height for _top, height in rows], [64, 28, 64])
        self.assertEqual(
            sum(height for _top, height in rows),
            3 * AudioVisualizer.TIER_HEIGHT,
        )

    def test_each_tier_uses_its_own_label_and_interval_color(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.canvas = Mock()
        visualizer.duration = 1.0
        visualizer.scale = 100
        visualizer.tiers = (
            TextGridTier("words", (Interval(0.0, 0.5, "Bonjour"),)),
            TextGridTier("phones", (Interval(0.0, 0.5, "b o n"),)),
        )
        visualizer._visible_tier_indices = {0, 1}
        visualizer._annotation_format = "textgrid"

        AudioVisualizer._draw_tiers(visualizer, track_width=100, tier_top=260)

        tier_label_colors = {
            call.kwargs["text"]: call.kwargs["fill"]
            for call in visualizer.canvas.create_text.call_args_list
            if call.kwargs.get("text") in {"words", "phones"}
        }
        interval_colors = {
            call.kwargs.get("fill")
            for call in visualizer.canvas.create_line.call_args_list
        }
        self.assertEqual(tier_label_colors["words"], TIER_COLORS[0][0])
        self.assertEqual(tier_label_colors["phones"], TIER_COLORS[1][0])
        self.assertIn(TIER_COLORS[0][0], interval_colors)
        self.assertIn(TIER_COLORS[1][0], interval_colors)

    def test_selection_overlay_png_has_a_semitransparent_rgba_fill(self) -> None:
        image = selection_overlay_png(3, 2, alpha=64)

        self.assertTrue(image.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(struct.unpack(">2I5B", image[16:29]), (3, 2, 8, 6, 0, 0, 0))
        chunks = []
        offset = 8
        while offset < len(image):
            length = struct.unpack(">I", image[offset:offset + 4])[0]
            name = image[offset + 4:offset + 8]
            chunks.append((name, image[offset + 8:offset + 8 + length]))
            offset += length + 12

        compressed_data = b"".join(data for name, data in chunks if name == b"IDAT")
        scanlines = zlib.decompress(compressed_data)
        expected_row = b"\x00" + bytes((95, 125, 235, 64)) * 3
        self.assertEqual(scanlines, expected_row * 2)

    def test_spectrogram_uses_praaline_grayscale_and_fixed_frequency_range(self) -> None:
        sample_rate = 8000
        time = np.arange(sample_rate, dtype=np.float32) / sample_rate
        samples = np.sin(2 * np.pi * 440 * time)

        image = spectrogram_ppm(samples, sample_rate, 32, 24)

        self.assertTrue(image.startswith(b"P6\n32 24\n255\n"))
        pixels = np.frombuffer(image.split(b"\n", 3)[3], dtype=np.uint8).reshape(
            24, 32, 3
        )
        self.assertEqual(pixels.shape, (24, 32, 3))
        np.testing.assert_array_equal(pixels[:, :, 0], pixels[:, :, 1])
        np.testing.assert_array_equal(pixels[:, :, 1], pixels[:, :, 2])
        self.assertLess(int(pixels.min()), 40)
        self.assertGreater(int(pixels.max()), 200)
        darkest_row = int(np.argmin(np.mean(pixels[:, :, 0], axis=1)))
        self.assertGreaterEqual(darkest_row, 18)

    def test_spectrogram_preserves_short_transients_at_pixel_resolution(self) -> None:
        sample_rate = 8000
        time = np.arange(sample_rate, dtype=np.float32) / sample_rate
        samples = 0.1 * np.sin(2 * np.pi * 440 * time)
        burst_time = np.arange(80, dtype=np.float32) / sample_rate
        samples[4000:4080] += np.sin(2 * np.pi * 1200 * burst_time)

        image = spectrogram_ppm(samples, sample_rate, 32, 128)

        pixels = np.frombuffer(image.split(b"\n", 3)[3], dtype=np.uint8).reshape(
            128, 32, 3
        )
        transient_row = round((1 - 1200 / 8000) * 127)
        transient_band = pixels[transient_row - 2:transient_row + 3, :, 0]
        self.assertLess(float(np.mean(transient_band[:, 16])), float(np.mean(transient_band[:, 8])))

    def test_spectrogram_preserves_content_near_8000_hz(self) -> None:
        sample_rate = 16000
        time = np.arange(sample_rate, dtype=np.float32) / sample_rate
        samples = np.sin(2 * np.pi * 6000 * time)

        image = spectrogram_ppm(samples, sample_rate, 32, 64)

        pixels = np.frombuffer(image.split(b"\n", 3)[3], dtype=np.uint8).reshape(
            64, 32, 3
        )
        darkest_row = int(np.argmin(np.mean(pixels[:, :, 0], axis=1)))
        self.assertIn(darkest_row, (15, 16))

    def test_spectrogram_keeps_transients_between_frames_in_long_recordings(self) -> None:
        sample_rate = 16000
        samples = np.zeros(sample_rate * 30, dtype=np.float32)
        samples[136] = 1.0
        silence = np.zeros_like(samples)

        transient_image = spectrogram_ppm(samples, sample_rate, 32, 64)
        silence_image = spectrogram_ppm(silence, sample_rate, 32, 64)

        self.assertNotEqual(transient_image, silence_image)

    def test_spectrogram_only_transforms_frames_near_the_visible_range(self) -> None:
        sample_rate = 8000
        samples = np.zeros(sample_rate * 10, dtype=np.float32)

        with patch("SpeechaRT.visualization.np.fft.rfft", wraps=np.fft.rfft) as rfft:
            image = spectrogram_ppm(
                samples,
                sample_rate,
                64,
                32,
                sample_range=(40000, 41000),
            )

        self.assertTrue(image.startswith(b"P6\n64 32\n255\n"))
        transformed_frames = sum(call.args[0].shape[0] for call in rfft.call_args_list)
        self.assertLess(transformed_frames, 1000)

    def test_spectrogram_default_uses_praaline_visible_area_contrast(self) -> None:
        sample_rate = 16000
        time = np.arange(sample_rate, dtype=np.float32) / sample_rate
        samples = (
            0.2 * np.sin(2 * np.pi * 440 * time)
            + 0.01 * np.sin(2 * np.pi * 1200 * time)
        )

        default = spectrogram_ppm(samples, sample_rate, 64, 80)
        lower_input_level = spectrogram_ppm(
            samples * 0.01, sample_rate, 64, 80
        )
        fixed_scale = spectrogram_ppm(
            samples,
            sample_rate,
            64,
            80,
            SpectrogramSettings(normalize_visible_area=False),
        )

        self.assertEqual(default, lower_input_level)
        self.assertNotEqual(default, fixed_scale)

    def test_spectrogram_autoscaling_uses_the_visible_time_range(self) -> None:
        sample_rate = 8000
        time = np.arange(sample_rate, dtype=np.float32) / sample_rate
        samples = np.concatenate(
            (
                0.01 * np.sin(2 * np.pi * 440 * time),
                0.5 * np.sin(2 * np.pi * 440 * time),
            )
        )
        settings = SpectrogramSettings(normalize_visible_area=True)

        quiet_range = spectrogram_ppm(
            samples, sample_rate, 64, 80, settings, visible_area=(0, 32)
        )
        loud_range = spectrogram_ppm(
            samples, sample_rate, 64, 80, settings, visible_area=(32, 64)
        )
        full_range = spectrogram_ppm(samples, sample_rate, 64, 80, settings)

        self.assertNotEqual(quiet_range, loud_range)
        self.assertNotEqual(quiet_range, full_range)
        with self.assertRaisesRegex(ValueError, "zone visible"):
            spectrogram_ppm(
                samples, sample_rate, 64, 80, settings, visible_area=(32, 32)
            )

    def test_horizontal_scroll_schedules_autoscale_redraw(self) -> None:
        visualizer = AudioVisualizer.__new__(AudioVisualizer)
        visualizer.horizontal_scroll = Mock()
        visualizer.spectrogram_settings = SpectrogramSettings(
            normalize_visible_area=True
        )
        visualizer.canvas = Mock()
        visualizer.canvas.winfo_width.return_value = 100
        visualizer.canvas.canvasx.side_effect = lambda value: value + 200
        visualizer.duration = 10.0
        visualizer.scale = 100.0
        visualizer._autoscale_visible_area = (0, 100)
        visualizer._visible_render_area = None
        visualizer._visible_redraw_pending = False
        visualizer.after_idle = Mock()

        AudioVisualizer._on_horizontal_view_changed(visualizer, "0.2", "0.3")

        visualizer.horizontal_scroll.set.assert_called_once_with("0.2", "0.3")
        self.assertEqual(visualizer._autoscale_visible_area, (84, 184))
        visualizer.after_idle.assert_called_once_with(
            visualizer._redraw_visible_content
        )
        self.assertTrue(visualizer._visible_redraw_pending)

    def test_spectrogram_options_change_palette_window_and_colour_scale(self) -> None:
        sample_rate = 16000
        time = np.arange(sample_rate, dtype=np.float32) / sample_rate
        samples = (
            0.6 * np.sin(2 * np.pi * 440 * time)
            + 0.3 * np.sin(2 * np.pi * 1800 * time)
            + 0.1 * np.sin(2 * np.pi * 3900 * time)
        )
        defaults = SpectrogramSettings()
        baseline = spectrogram_ppm(samples, sample_rate, 48, 64, defaults)

        colour = spectrogram_ppm(
            samples,
            sample_rate,
            48,
            64,
            SpectrogramSettings(colour_map="Sunset"),
        )
        larger_window = spectrogram_ppm(
            samples,
            sample_rate,
            48,
            64,
            SpectrogramSettings(window_size=512),
        )
        phase = spectrogram_ppm(
            samples,
            sample_rate,
            48,
            64,
            SpectrogramSettings(colour_scale="Phase"),
        )

        self.assertNotEqual(baseline, colour)
        self.assertNotEqual(baseline, larger_window)
        self.assertNotEqual(baseline, phase)

    def test_spectrogram_grayscale_option_converts_colour_palettes(self) -> None:
        sample_rate = 8000
        time = np.arange(sample_rate, dtype=np.float32) / sample_rate
        samples = np.sin(2 * np.pi * 440 * time)

        grayscale_image = spectrogram_ppm(
            samples,
            sample_rate,
            32,
            24,
            SpectrogramSettings(colour_map="Sunset", grayscale=True),
        )
        colour_image = spectrogram_ppm(
            samples,
            sample_rate,
            32,
            24,
            SpectrogramSettings(colour_map="Sunset", grayscale=False),
        )
        grayscale_pixels = np.frombuffer(
            grayscale_image.split(b"\n", 3)[3], dtype=np.uint8
        ).reshape(24, 32, 3)
        colour_pixels = np.frombuffer(
            colour_image.split(b"\n", 3)[3], dtype=np.uint8
        ).reshape(24, 32, 3)

        np.testing.assert_array_equal(
            grayscale_pixels[:, :, 0], grayscale_pixels[:, :, 1]
        )
        np.testing.assert_array_equal(
            grayscale_pixels[:, :, 1], grayscale_pixels[:, :, 2]
        )
        self.assertTrue(
            np.any(colour_pixels[:, :, 0] != colour_pixels[:, :, 1])
        )


if __name__ == "__main__":
    unittest.main()
