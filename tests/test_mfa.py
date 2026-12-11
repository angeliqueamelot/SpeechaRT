import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from SpeechaRT.mfa import (
    AlignmentError,
    add_transcript_words_to_dictionary,
    align_audio,
)


class AlignAudioTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.audio = self.root / "sample.wav"
        self.audio.write_bytes(b"audio")
        self.transcript = self.root / "sample.txt"
        self.transcript.write_text("Bonjour le monde.", encoding="utf-8")
        self.executable = self.root / "mfa"
        self.executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        self.executable.chmod(0o755)
        self.output = self.root / "output"

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_runs_mfa_and_copies_matching_textgrid(self) -> None:
        calls: list[tuple[list[str], dict[str, str]]] = []

        def fake_run(command: list[str], **kwargs):
            environment = kwargs["env"]
            calls.append((command, environment))
            if command[-1] == "version":
                return subprocess.CompletedProcess(
                    command, 0, stdout="Montreal Forced Aligner 4.1.0", stderr=""
                )
            corpus = Path(command[command.index("--temporary_directory") + 2])
            self.assertEqual(
                (corpus / "speaker_1" / "sample.lab").read_text(encoding="utf-8"),
                "Bonjour le monde.\n",
            )
            results = Path(command[-1])
            (results / "speaker_1").mkdir()
            (results / "speaker_1" / "sample.TextGrid").write_text(
                "TextGrid", encoding="utf-8"
            )
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        with patch("SpeechaRT.mfa.subprocess.run", side_effect=fake_run):
            result = align_audio(
                self.audio,
                self.transcript,
                str(self.executable),
                "french_mfa",
                "french_mfa",
                self.output,
            )

        self.assertEqual(result.read_text(encoding="utf-8"), "TextGrid")
        self.assertEqual(calls[1][0][1], "align_legacy")
        self.assertIn(
            str(self.executable.resolve().parent),
            calls[0][1]["PATH"].split(os.pathsep),
        )
        self.assertFalse((self.root / "corpus").exists())

    def test_uses_align_for_mfa_three(self) -> None:
        calls: list[list[str]] = []

        def fake_run(command: list[str], **kwargs):
            calls.append(command)
            if command[-1] == "version":
                return subprocess.CompletedProcess(command, 0, stdout="3.4.2", stderr="")
            results = Path(command[-1])
            (results / "sample.TextGrid").write_text("TextGrid", encoding="utf-8")
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        with patch("SpeechaRT.mfa.subprocess.run", side_effect=fake_run):
            align_audio(
                self.audio,
                self.transcript,
                str(self.executable),
                "french_mfa",
                "french_mfa",
                self.output,
            )

        self.assertEqual(calls[1][1], "align")

    def test_extracts_trs_turn_text_for_mfa(self) -> None:
        transcript = self.root / "sample.trs"
        transcript.write_text(
            """<?xml version="1.0" encoding="UTF-8"?>
<Trans>
  <Speakers><Speaker id="spk1" name="Alice"/></Speakers>
  <Episode><Section type="report" startTime="0" endTime="3">
    <Turn startTime="0" endTime="2" speaker="spk1">
      <Sync time="0"/>Bonjour <Sync time="1"/>tout va bien
      <Event desc="rire" type="noise" extent="instantaneous"/> !
    </Turn>
    <Turn startTime="2" endTime="3" speaker="spk1">
      <Sync time="2"/>Au revoir
    </Turn>
  </Section></Episode>
</Trans>
""",
            encoding="utf-8",
        )

        def fake_run(command: list[str], **kwargs):
            if command[-1] == "version":
                return subprocess.CompletedProcess(
                    command, 0, stdout="Montreal Forced Aligner 4.1.0", stderr=""
                )
            corpus = Path(command[command.index("--temporary_directory") + 2])
            self.assertEqual(
                (corpus / "speaker_1" / "sample.lab").read_text(encoding="utf-8"),
                "Bonjour tout va bien !\nAu revoir\n",
            )
            results = Path(command[-1])
            (results / "sample.TextGrid").write_text("TextGrid", encoding="utf-8")
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        with patch("SpeechaRT.mfa.subprocess.run", side_effect=fake_run):
            result = align_audio(
                self.audio,
                transcript,
                str(self.executable),
                "french_mfa",
                "french_mfa",
                self.output,
            )

        self.assertEqual(result.read_text(encoding="utf-8"), "TextGrid")

    def test_alignment_failure_reports_both_output_streams(self) -> None:
        def fake_run(command: list[str], **kwargs):
            if command[-1] == "version":
                return subprocess.CompletedProcess(
                    command, 0, stdout="Montreal Forced Aligner 4.1.0", stderr=""
                )
            temporary_directory = Path(
                command[command.index("--temporary_directory") + 1]
            )
            log_directory = temporary_directory / "corpus_pretrained_aligner"
            log_directory.mkdir()
            (log_directory / "pretrained_aligner.log").write_text(
                "Traceback: detailed alignment error", encoding="utf-8"
            )
            referenced_log = (
                log_directory / "pretrained_aligner" / "log" / "get_phone_ctm.0.log"
            )
            referenced_log.parent.mkdir(parents=True)
            referenced_log.write_text("Kaldi phone extraction failure", encoding="utf-8")
            return subprocess.CompletedProcess(
                command,
                1,
                stdout="Aucun mot reconnu dans la transcription.",
                stderr=(
                    "Avertissement Biopython. See log "
                    f"{referenced_log}"
                ),
            )

        with patch("SpeechaRT.mfa.subprocess.run", side_effect=fake_run):
            with self.assertRaises(AlignmentError) as error:
                align_audio(
                    self.audio,
                    self.transcript,
                    str(self.executable),
                    "french_mfa",
                    "french_mfa",
                    self.output,
                )

        self.assertIn("Journal détaillé enregistré", str(error.exception))
        logs = list(self.output.glob("sample.mfa-error-*.log"))
        self.assertEqual(len(logs), 1)
        log_contents = logs[0].read_text(encoding="utf-8")
        self.assertIn("Aucun mot reconnu", log_contents)
        self.assertIn("Avertissement Biopython", log_contents)
        self.assertIn("detailed alignment error", log_contents)
        self.assertIn("Kaldi phone extraction failure", log_contents)

    def test_saves_command_output_when_mfa_has_no_log_file(self) -> None:
        def fake_run(command: list[str], **kwargs):
            if command[-1] == "version":
                return subprocess.CompletedProcess(
                    command, 0, stdout="Montreal Forced Aligner 4.1.0", stderr=""
                )
            return subprocess.CompletedProcess(
                command, 1, stdout="MFA failed", stderr=""
            )

        with patch("SpeechaRT.mfa.subprocess.run", side_effect=fake_run):
            with self.assertRaisesRegex(
                AlignmentError, "Journal détaillé enregistré"
            ):
                align_audio(
                    self.audio,
                    self.transcript,
                    str(self.executable),
                    "french_mfa",
                    "french_mfa",
                    self.output,
                )

        logs = list(self.output.glob("sample.mfa-error-*.log"))
        self.assertEqual(len(logs), 1)
        log_contents = logs[0].read_text(encoding="utf-8")
        self.assertIn("MFA failed", log_contents)
        self.assertIn("Aucun journal interne MFA", log_contents)

    def test_rejects_empty_transcript_before_running_mfa(self) -> None:
        self.transcript.write_text("  \n", encoding="utf-8")
        with patch("SpeechaRT.mfa.subprocess.run") as run:
            with self.assertRaisesRegex(AlignmentError, "transcription est vide"):
                align_audio(
                    self.audio,
                    self.transcript,
                    str(self.executable),
                    "french_mfa",
                    "french_mfa",
                    self.output,
                )
        run.assert_not_called()

    def test_does_not_replace_existing_textgrid_without_confirmation(self) -> None:
        self.output.mkdir()
        existing = self.output / "sample.TextGrid"
        existing.write_text("Keep me", encoding="utf-8")
        with patch("SpeechaRT.mfa.subprocess.run") as run:
            with self.assertRaisesRegex(AlignmentError, "existe déjà"):
                align_audio(
                    self.audio,
                    self.transcript,
                    str(self.executable),
                    "french_mfa",
                    "french_mfa",
                    self.output,
                )
        self.assertEqual(existing.read_text(encoding="utf-8"), "Keep me")
        run.assert_not_called()

    def test_generates_and_adds_transcript_pronunciations(self) -> None:
        self.transcript.write_text(
            "Bonjour, l'homme ! Bonjour.", encoding="utf-8"
        )
        calls: list[list[str]] = []

        def fake_run(command: list[str], **kwargs):
            calls.append(command)
            if command[1] == "g2p":
                words_path = Path(command[2])
                self.assertEqual(
                    words_path.read_text(encoding="utf-8"),
                    "bonjour\nl'homme\n",
                )
                self.assertEqual(command[3], "french_g2p")
                self.assertEqual(
                    command[command.index("--dictionary_path") + 1],
                    "french_mfa",
                )
                Path(command[4]).write_text(
                    "bonjour\tB O N ʒ u ʁ\nl'homme\tL O M\n",
                    encoding="utf-8",
                )
            else:
                self.assertEqual(command[1:3], ["model", "add_words"])
                self.assertEqual(command[3], "french_mfa")
                self.assertEqual(
                    Path(command[4]).read_text(encoding="utf-8").count("\n"), 2
                )
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        with patch("SpeechaRT.mfa.subprocess.run", side_effect=fake_run):
            added = add_transcript_words_to_dictionary(
                self.transcript,
                str(self.executable),
                "french_g2p",
                "french_mfa",
            )

        self.assertEqual(added, 2)
        self.assertEqual(len(calls), 2)

    def test_does_not_modify_dictionary_when_g2p_has_no_new_words(self) -> None:
        calls: list[list[str]] = []

        def fake_run(command: list[str], **kwargs):
            calls.append(command)
            Path(command[4]).write_text("", encoding="utf-8")
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        with patch("SpeechaRT.mfa.subprocess.run", side_effect=fake_run):
            added = add_transcript_words_to_dictionary(
                self.transcript,
                str(self.executable),
                "french_g2p",
                "french_mfa",
            )

        self.assertEqual(added, 0)
        self.assertEqual(len(calls), 1)
if __name__ == "__main__":
    unittest.main()
