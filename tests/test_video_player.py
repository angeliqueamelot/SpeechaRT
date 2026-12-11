import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from SpeechaRT.video_player import (
    VideoPlayer,
    read_video_associations,
    write_video_associations,
)


class VideoAssociationTests(unittest.TestCase):
    def test_video_associations_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "settings" / "video-associations.json"
            associations = {
                "/corpus/session.wav": "/videos/session.mov",
                "/corpus/interview.wav": "/external/interview.mp4",
            }

            write_video_associations(path, associations)
            restored = read_video_associations(path)

        self.assertEqual(restored, associations)

    def test_rejects_malformed_video_associations(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "video-associations.json"
            path.write_text('{"version": 1, "videos": {"audio.wav": 7}}')

            with self.assertRaisesRegex(ValueError, "format invalide"):
                read_video_associations(path)

    def test_formats_video_position_with_hours_when_needed(self) -> None:
        self.assertEqual(VideoPlayer._format_time(65.9), "01:05:900")
        self.assertEqual(VideoPlayer._format_time(3661.9), "01:01:01:900")

    def test_video_time_format_rounds_milliseconds_at_second_boundary(self) -> None:
        self.assertEqual(VideoPlayer._format_time(59.9996), "01:00:000")

    def test_steps_to_the_adjacent_video_frame(self) -> None:
        player = VideoPlayer.__new__(VideoPlayer)
        player._video_path = Path("video.mp4")
        player._audio_playing = False
        player._frame_rate = 25.0
        player._frame_count = 100
        player._current_frame_index = 9
        player._requested_frame_index = None
        player._position = 0.36
        player._manual_playing = True
        player._update_position_controls = Mock()
        player._request_frame = Mock()
        player._on_frame_step = Mock()

        player.step_frame(1)

        self.assertEqual(player._position, 0.4)
        self.assertFalse(player._manual_playing)
        player._request_frame.assert_called_once_with(0.4, frame_index=10)
        player._on_frame_step.assert_called_once_with(0.4)

    def test_frame_stepping_stops_at_video_boundaries(self) -> None:
        player = VideoPlayer.__new__(VideoPlayer)
        player._video_path = Path("video.mp4")
        player._audio_playing = False
        player._frame_rate = 25.0
        player._frame_count = 100
        player._requested_frame_index = None
        player._position = 0.0
        player._manual_playing = False
        player._update_position_controls = Mock()
        player._request_frame = Mock()

        player._current_frame_index = 0
        player.step_frame(-1)
        player._current_frame_index = 99
        player.step_frame(1)

        player._request_frame.assert_not_called()

    def test_rapid_frame_steps_build_on_the_pending_frame(self) -> None:
        player = VideoPlayer.__new__(VideoPlayer)
        player._video_path = Path("video.mp4")
        player._audio_playing = False
        player._frame_rate = 25.0
        player._frame_count = 100
        player._current_frame_index = 9
        player._requested_frame_index = None
        player._position = 0.36
        player._manual_playing = False
        player._update_position_controls = Mock()
        player._on_frame_step = Mock()

        def request_frame(
            position: float, *, frame_index: int | None = None
        ) -> None:
            player._position = position
            player._requested_frame_index = frame_index

        player._request_frame = Mock(side_effect=request_frame)
        player.step_frame(1)
        player.step_frame(1)

        self.assertEqual(player._requested_frame_index, 11)
        self.assertEqual(player._position, 0.44)
        self.assertEqual(player._request_frame.call_count, 2)

    def test_frame_stepping_is_ignored_while_audio_plays(self) -> None:
        player = VideoPlayer.__new__(VideoPlayer)
        player._video_path = Path("video.mp4")
        player._audio_playing = True
        player._frame_rate = 25.0
        player._frame_count = 100
        player._current_frame_index = 9
        player._requested_frame_index = None
        player._position = 0.36
        player._manual_playing = False
        player._update_position_controls = Mock()
        player._request_frame = Mock()

        player.step_frame(1)

        self.assertEqual(player._position, 0.36)
        player._request_frame.assert_not_called()

    def test_frame_step_rejects_invalid_direction(self) -> None:
        player = VideoPlayer.__new__(VideoPlayer)

        with self.assertRaisesRegex(ValueError, "sens du déplacement"):
            player.step_frame(0)

    def test_video_controls_wrap_when_the_panel_is_narrow(self) -> None:
        player = VideoPlayer.__new__(VideoPlayer)
        player._compact_controls = False
        player.open_button = Mock()
        player.play_button = Mock()
        player.previous_frame_button = Mock()
        player.next_frame_button = Mock()
        player.stop_button = Mock()
        player.time_label = Mock()
        for button in (
            player.open_button,
            player.play_button,
            player.previous_frame_button,
            player.next_frame_button,
            player.stop_button,
            player.time_label,
        ):
            button.winfo_reqwidth.return_value = 50

        player._layout_controls(SimpleNamespace(width=200))

        self.assertTrue(player._compact_controls)
        player.previous_frame_button.grid_configure.assert_called_once_with(
            row=1, column=0, padx=0, pady=(3, 0)
        )
        player.next_frame_button.grid_configure.assert_called_once_with(
            row=1, column=1, padx=(5, 0), pady=(3, 0)
        )


if __name__ == "__main__":
    unittest.main()
