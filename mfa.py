from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


class AlignmentError(RuntimeError):
    """Raised when an MFA alignment cannot be completed."""


def read_mfa_dictionary(dictionary_file: str | Path) -> str:
    """Read an MFA pronunciation dictionary as UTF-8 text."""
    path = Path(dictionary_file).expanduser().resolve()
    if not path.is_file():
        raise AlignmentError(f"Fichier dictionnaire MFA introuvable : {path}")
    try:
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as error:
        raise AlignmentError(
            f"Impossible de lire le dictionnaire MFA {path} : {error}"
        ) from error


def save_mfa_dictionary(dictionary_file: str | Path, content: str) -> None:
    """Atomically save edited UTF-8 text to an MFA dictionary file."""
    path = Path(dictionary_file).expanduser().resolve()
    if not path.is_file():
        raise AlignmentError(f"Fichier dictionnaire MFA introuvable : {path}")
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f"{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = temporary.name
            temporary.write(content)
        os.chmod(temporary_path, path.stat().st_mode)
        os.replace(temporary_path, path)
    except OSError as error:
        raise AlignmentError(
            f"Impossible d’enregistrer le dictionnaire MFA {path} : {error}"
        ) from error
    finally:
        if temporary_path is not None:
            try:
                Path(temporary_path).unlink(missing_ok=True)
            except OSError:
                pass


def _resolve_executable(executable: str) -> Path:
    candidate = Path(executable).expanduser()
    if candidate.is_absolute() or candidate.parent != Path("."):
        resolved = candidate.resolve()
    else:
        found = shutil.which(executable)
        resolved = Path(found).resolve() if found else candidate
    if not resolved.is_file():
        raise AlignmentError(f"Exécutable MFA introuvable : {executable}")
    if not os.access(resolved, os.X_OK):
        raise AlignmentError(f"L’exécutable MFA n’est pas exécutable : {resolved}")
    return resolved


def _process_environment(executable: Path) -> dict[str, str]:
    environment = os.environ.copy()
    executable_directory = str(executable.parent)
    path_entries = environment.get("PATH", "").split(os.pathsep)
    if executable_directory not in path_entries:
        environment["PATH"] = os.pathsep.join(
            [executable_directory, *filter(None, path_entries)]
        )
    return environment


def _mfa_version(
    executable: Path, environment: dict[str, str]
) -> tuple[int, int, int]:
    result = _run([str(executable), "version"], environment)
    if result.returncode:
        details = _failure_details(result)
        raise AlignmentError(
            "La vérification de MFA a échoué."
            + (f"\n{details}" if details else "")
        )
    version_output = (result.stdout + "\n" + result.stderr).strip()
    version_match = re.search(r"\b(\d+)\.(\d+)(?:\.(\d+))?\b", version_output)
    if not version_match:
        raise AlignmentError(f"Version MFA non reconnue : {version_output or '(vide)'}")
    return (
        int(version_match.group(1)),
        int(version_match.group(2)),
        int(version_match.group(3) or 0),
    )


def _resolve_dictionary_model_file(dictionary_model: str) -> Path:
    candidate = Path(dictionary_model).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    if candidate.is_absolute() or candidate.parent != Path("."):
        raise AlignmentError(
            f"Fichier dictionnaire MFA introuvable : {candidate.resolve()}"
        )

    model_name = (
        candidate.stem
        if candidate.suffix.casefold() == ".dict"
        else candidate.name
    )
    mfa_root_setting = os.environ.get("MFA_ROOT_DIR")
    mfa_root = Path(mfa_root_setting).expanduser() if mfa_root_setting else (
        Path.home() / "Documents" / "MFA"
    )
    dictionary_file = (
        mfa_root / "pretrained_models" / "dictionary" / f"{model_name}.dict"
    ).resolve()
    if not dictionary_file.is_file():
        raise AlignmentError(
            f"Dictionnaire MFA « {dictionary_model} » introuvable dans "
            f"{dictionary_file.parent}."
        )
    return dictionary_file


def _dictionary_probability_column_count(dictionary_content: str) -> int:
    for line in dictionary_content.splitlines():
        if not line.strip():
            continue
        columns = line.split("\t")
        try:
            float(columns[1])
        except (IndexError, ValueError):
            return 0
        try:
            for value in columns[1:5]:
                float(value)
        except ValueError:
            return 1
        return 4
    return 0


def _read_transcript(transcript: Path) -> str:
    if transcript.suffix.casefold() == ".trs":
        try:
            root = ET.parse(transcript).getroot()
        except (OSError, ET.ParseError) as error:
            raise AlignmentError(
                f"Impossible de lire la transcription TRS : {error}"
            ) from error
        turns = (
            element
            for element in root.iter()
            if element.tag.rsplit("}", 1)[-1] == "Turn"
        )
        return "\n".join(
            text
            for text in (
                " ".join(" ".join(turn.itertext()).split()) for turn in turns
            )
            if text
        )

    try:
        return transcript.read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeError) as error:
        raise AlignmentError(f"Impossible de lire la transcription : {error}") from error


def add_transcript_words_to_dictionary(
    transcript_file: str | Path,
    mfa_executable: str,
    g2p_model: str,
    dictionary_model: str,
) -> int:
    """Generate pronunciations for transcript words and add them to an MFA dictionary."""
    transcript = Path(transcript_file).expanduser().resolve()
    if not transcript.is_file():
        raise AlignmentError(f"Fichier de transcription introuvable : {transcript}")
    if not g2p_model.strip() or not dictionary_model.strip():
        raise AlignmentError("Indiquez le modèle G2P et le dictionnaire MFA.")

    text = _read_transcript(transcript)
    words = sorted(
        set(
            re.findall(
                r"[^\W_]+(?:['’\-][^\W_]+)*",
                text.casefold(),
                flags=re.UNICODE,
            )
        )
    )
    if not words:
        raise AlignmentError("La transcription ne contient aucun mot exploitable.")

    dictionary_file = _resolve_dictionary_model_file(dictionary_model.strip())
    dictionary_content = read_mfa_dictionary(dictionary_file)
    existing_words = {
        line.split(maxsplit=1)[0].casefold()
        for line in dictionary_content.splitlines()
        if line.strip()
    }
    probability_column_count = _dictionary_probability_column_count(
        dictionary_content
    )
    words_to_generate = [
        word for word in words if word.casefold() not in existing_words
    ]
    if not words_to_generate:
        return 0

    executable = _resolve_executable(mfa_executable.strip())
    environment = _process_environment(executable)
    version = _mfa_version(executable, environment)
    try:
        with tempfile.TemporaryDirectory(prefix="praaline-mfa-g2p-") as temporary:
            temporary_directory = Path(temporary)
            words_path = temporary_directory / "words.txt"
            pronunciations_path = temporary_directory / "pronunciations.dict"
            words_path.write_text(
                "\n".join(words_to_generate) + "\n", encoding="utf-8"
            )

            if version[0] >= 3:
                g2p_command = [
                    str(executable),
                    "g2p",
                    str(words_path),
                    g2p_model.strip(),
                    str(pronunciations_path),
                ]
            else:
                g2p_command = [
                    str(executable),
                    "g2p",
                    g2p_model.strip(),
                    str(words_path),
                    str(pronunciations_path),
                ]
            g2p_result = _run([*g2p_command, "--clean"], environment)
            if g2p_result.returncode:
                details = _failure_details(g2p_result)
                raise AlignmentError(
                    "La génération G2P a échoué."
                    + (f"\n{details}" if details else "")
                )
            if not pronunciations_path.is_file():
                raise AlignmentError(
                    "MFA n’a pas produit le fichier de prononciations attendu."
                )
            try:
                pronunciations = pronunciations_path.read_text(
                    encoding="utf-8-sig"
                )
            except (OSError, UnicodeError) as error:
                raise AlignmentError(
                    f"Impossible de lire les prononciations générées : {error}"
                ) from error
            additions = [
                line.strip() for line in pronunciations.splitlines() if line.strip()
            ]
            if not additions:
                return 0

            new_entries = []
            for line in additions:
                fields = line.split(maxsplit=1)
                if len(fields) != 2:
                    raise AlignmentError(
                        "Prononciation G2P invalide : chaque ligne doit contenir "
                        "un mot et sa prononciation."
                    )
                if fields[0].casefold() not in existing_words:
                    if probability_column_count == 4:
                        line = (
                            f"{fields[0]}\t1.0\t0.5\t1.0\t1.0\t{fields[1]}"
                        )
                    elif probability_column_count == 1:
                        line = f"{fields[0]}\t1.0\t{fields[1]}"
                    else:
                        line = f"{fields[0]}\t{fields[1]}"
                    new_entries.append(line)
            if not new_entries:
                return 0

            updated_dictionary = dictionary_content
            if updated_dictionary and not updated_dictionary.endswith(("\n", "\r")):
                updated_dictionary += "\n"
            updated_dictionary += "\n".join(new_entries) + "\n"
            save_mfa_dictionary(dictionary_file, updated_dictionary)
    except AlignmentError:
        raise
    except OSError as error:
        raise AlignmentError(
            f"Erreur de fichier pendant la génération G2P : {error}"
        ) from error

    return len(new_entries)


def mfa_training_textgrid_tier_names(corpus_directory: str | Path) -> tuple[str, ...]:
    """Return interval tier names from the first paired audio and TextGrid."""
    from .corpus import discover_audio_files, make_corpus_entry
    from .visualization import parse_textgrid

    root = Path(corpus_directory).expanduser().resolve()
    try:
        for audio in discover_audio_files(root):
            entry = make_corpus_entry(audio)
            if entry.textgrid_path is not None:
                return tuple(tier.name for tier in parse_textgrid(entry.textgrid_path))
    except ValueError as error:
        raise AlignmentError(str(error)) from error
    raise AlignmentError(
        "Aucune paire audio/TextGrid de même nom n’a été trouvée dans le dossier."
    )


def _named_textgrid_tier(tiers, tier_name: str, textgrid_path: Path):
    matches = [tier for tier in tiers if tier.name == tier_name]
    if len(matches) != 1:
        raise AlignmentError(
            f"Le tier « {tier_name} » doit apparaître une seule fois dans "
            f"{textgrid_path.name}."
        )
    return matches[0]


def _dictionary_from_aligned_tiers(
    word_tier, phone_tier, textgrid_path: Path
) -> set[tuple[str, tuple[str, ...]]]:
    words = [interval for interval in word_tier.intervals if interval.text.strip()]
    pronunciations: dict[int, list[str]] = {index: [] for index in range(len(words))}
    ordered_words = sorted(words, key=lambda interval: interval.start)
    if any(
        current.start < previous.end
        for previous, current in zip(ordered_words, ordered_words[1:])
    ):
        raise AlignmentError(
            f"Les intervalles du tier de mots se chevauchent dans "
            f"{textgrid_path.name}."
        )
    for index, word in enumerate(words):
        if len(word.text.split()) != 1:
            raise AlignmentError(
                f"Chaque intervalle du tier de mots doit contenir un seul mot "
                f"({textgrid_path.name}, « {word.text} »)."
            )

    for phone in phone_tier.intervals:
        phone_symbols = phone.text.split()
        if not phone_symbols:
            continue
        if len(phone_symbols) != 1:
            raise AlignmentError(
                f"Chaque intervalle du tier de phones doit contenir un seul "
                f"phone ({textgrid_path.name}, « {phone.text} »)."
            )
        midpoint = (phone.start + phone.end) / 2
        matching_words = [
            index
            for index, word in enumerate(words)
            if word.start <= midpoint < word.end
        ]
        if len(matching_words) > 1:
            raise AlignmentError(
                f"Les intervalles du tier de mots se chevauchent dans "
                f"{textgrid_path.name}."
            )
        if matching_words:
            pronunciations[matching_words[0]].extend(phone_symbols)

    entries: set[tuple[str, tuple[str, ...]]] = set()
    for index, word in enumerate(words):
        phones = tuple(pronunciations[index])
        if not phones:
            raise AlignmentError(
                f"Aucun phone n’est associé au mot « {word.text} » dans "
                f"{textgrid_path.name}."
            )
        entries.add((word.text.casefold(), phones))
    return entries


def _write_mfa_reference_textgrid(
    path: Path,
    word_tier,
    phone_tier,
    speaker: str,
) -> None:
    tiers = (
        (f"{speaker} - words", word_tier),
        (f"{speaker} - phones", phone_tier),
    )
    xmin = min(
        (tier.source_start for _, tier in tiers if tier.source_start is not None),
        default=0.0,
    )
    xmax = max(
        (tier.source_end for _, tier in tiers if tier.source_end is not None),
        default=0.0,
    )

    def number(value: float) -> str:
        return f"{value:.15g}"

    lines = [
        'File type = "ooTextFile"',
        'Object class = "TextGrid"',
        "",
        f"xmin = {number(xmin)}",
        f"xmax = {number(xmax)}",
        "tiers? <exists>",
        "size = 2",
        "item []:",
    ]
    for tier_index, (tier_name, tier) in enumerate(tiers, start=1):
        escaped_name = tier_name.replace('"', '""')
        lines.extend(
            (
                f"    item [{tier_index}]:",
                '        class = "IntervalTier"',
                f'        name = "{escaped_name}"',
                f"        xmin = {number(xmin)}",
                f"        xmax = {number(xmax)}",
                f"        intervals: size = {len(tier.intervals)}",
            )
        )
        for interval_index, interval in enumerate(tier.intervals, start=1):
            escaped_text = interval.text.replace('"', '""')
            lines.extend(
                (
                    f"        intervals [{interval_index}]:",
                    f"            xmin = {number(interval.start)}",
                    f"            xmax = {number(interval.end)}",
                    f'            text = "{escaped_text}"',
                )
            )
    try:
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError as error:
        raise AlignmentError(
            f"Impossible de préparer le TextGrid MFA {path.name} : {error}"
        ) from error


def train_mfa_language_model(
    corpus_directory: str | Path,
    word_tier_name: str,
    phone_tier_name: str,
    model_name: str,
    output_directory: str | Path,
    mfa_executable: str,
    phone_set: str = "AUTO",
) -> tuple[Path, Path]:
    """Build a pronunciation dictionary and train/register an MFA acoustic model."""
    from .corpus import discover_audio_files, make_corpus_entry
    from .visualization import parse_textgrid

    root = Path(corpus_directory).expanduser().resolve()
    if not root.is_dir():
        raise AlignmentError(f"Le dossier de corpus est introuvable : {root}")
    if not word_tier_name.strip() or not phone_tier_name.strip():
        raise AlignmentError("Sélectionnez les tiers de mots et de phones.")
    if word_tier_name == phone_tier_name:
        raise AlignmentError("Les tiers de mots et de phones doivent être différents.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", model_name):
        raise AlignmentError(
            "Le nom du modèle doit commencer par une lettre ou un chiffre et "
            "ne contenir que lettres, chiffres, points, tirets ou soulignés."
        )
    if phone_set not in {"AUTO", "IPA", "ARPA", "PINYIN"}:
        raise AlignmentError(f"Type de phones non pris en charge : {phone_set}")

    try:
        audio_files = discover_audio_files(root)
    except ValueError as error:
        raise AlignmentError(str(error)) from error
    if not audio_files:
        raise AlignmentError("Aucun fichier audio pris en charge dans le corpus.")

    pairs = []
    dictionary_entries: set[tuple[str, tuple[str, ...]]] = set()
    speakers: set[str] = set()
    for audio in audio_files:
        try:
            entry = make_corpus_entry(audio)
        except ValueError as error:
            raise AlignmentError(str(error)) from error
        if entry.textgrid_path is None:
            raise AlignmentError(
                f"TextGrid manquant pour l’audio {audio.name}."
            )
        try:
            tiers = parse_textgrid(entry.textgrid_path)
        except ValueError as error:
            raise AlignmentError(str(error)) from error
        word_tier = _named_textgrid_tier(
            tiers, word_tier_name, entry.textgrid_path
        )
        phone_tier = _named_textgrid_tier(
            tiers, phone_tier_name, entry.textgrid_path
        )
        if word_tier.source_index == phone_tier.source_index:
            raise AlignmentError("Les tiers de mots et de phones doivent être distincts.")
        dictionary_entries.update(
            _dictionary_from_aligned_tiers(
                word_tier, phone_tier, entry.textgrid_path
            )
        )
        relative_audio = audio.relative_to(root)
        speaker = relative_audio.parts[0] if len(relative_audio.parts) > 1 else "speaker_1"
        speakers.add(speaker)
        pairs.append((entry, word_tier, phone_tier, speaker, relative_audio))

    if not dictionary_entries:
        raise AlignmentError("Aucune prononciation exploitable n’a été trouvée.")

    executable = _resolve_executable(mfa_executable.strip())
    environment = _process_environment(executable)
    version = _mfa_version(executable, environment)
    if version < (3, 3, 0):
        raise AlignmentError(
            "L’utilisation des phones annotés comme références exige MFA 3.3 ou "
            "une version ultérieure."
        )

    output = Path(output_directory).expanduser().resolve()
    if not output.is_dir():
        raise AlignmentError(f"Le dossier de sortie est introuvable : {output}")
    dictionary_path = output / f"{model_name}.dict"
    acoustic_model_path = output / f"{model_name}.zip"
    if dictionary_path.exists() or acoustic_model_path.exists():
        raise AlignmentError(
            f"Un fichier {model_name}.dict ou {model_name}.zip existe déjà dans "
            f"{output}."
        )

    mfa_root_setting = os.environ.get("MFA_ROOT_DIR")
    mfa_root = (
        Path(mfa_root_setting).expanduser()
        if mfa_root_setting
        else Path.home() / "Documents" / "MFA"
    )
    for model_type in ("dictionary", "acoustic"):
        model_directory = mfa_root / "pretrained_models" / model_type
        if any(model_directory.glob(f"{model_name}.*")):
            raise AlignmentError(
                f"Un modèle {model_name} de type {model_type} est déjà installé "
                "dans MFA."
            )

    with tempfile.TemporaryDirectory(prefix="praaline-mfa-language-") as temporary:
        temporary_root = Path(temporary)
        staged_corpus = temporary_root / "corpus"
        mfa_temporary = temporary_root / "mfa-temporary"
        staged_dictionary = temporary_root / f"{model_name}.dict"
        staged_acoustic_model = temporary_root / f"{model_name}.zip"
        try:
            mfa_temporary.mkdir()
        except OSError as error:
            raise AlignmentError(
                f"Impossible de créer le dossier temporaire MFA : {error}"
            ) from error
        try:
            staged_dictionary.write_text(
                "".join(
                    f"{word}\t{' '.join(phones)}\n"
                    for word, phones in sorted(dictionary_entries)
                ),
                encoding="utf-8",
            )
        except OSError as error:
            raise AlignmentError(
                f"Impossible de préparer le dictionnaire généré : {error}"
            ) from error

        used_staged_paths: set[Path] = set()
        for entry, word_tier, phone_tier, speaker, relative_audio in pairs:
            relative_parts = relative_audio.parts
            nested_parts = relative_parts[1:-1] if len(relative_parts) > 1 else ()
            staged_name = "__".join((*nested_parts, relative_audio.stem))
            staged_audio = (
                staged_corpus / speaker / f"{staged_name}{relative_audio.suffix}"
            )
            if staged_audio in used_staged_paths:
                raise AlignmentError(
                    f"Plusieurs fichiers du corpus ont le même nom après "
                    f"préparation pour le locuteur « {speaker} »."
                )
            used_staged_paths.add(staged_audio)
            try:
                staged_audio.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(entry.audio_path, staged_audio)
            except OSError as error:
                raise AlignmentError(
                    f"Impossible de copier l’audio {entry.audio_path.name} : {error}"
                ) from error
            _write_mfa_reference_textgrid(
                staged_audio.with_suffix(".TextGrid"),
                word_tier,
                phone_tier,
                speaker,
            )

        command = [
            str(executable),
            "train",
            str(staged_corpus),
            str(staged_dictionary),
            str(staged_acoustic_model),
            "--phone_set",
            phone_set,
            "--language",
            "unknown",
            "--clean",
            "--temporary_directory",
            str(mfa_temporary),
        ]
        if len(speakers) == 1:
            command.append("--single_speaker")
        result = _run(command, environment)
        if result.returncode:
            details = _failure_details(result)
            raise AlignmentError(
                "L’entraînement du modèle acoustique MFA a échoué."
                + (f"\n{details}" if details else "")
            )
        if not staged_acoustic_model.is_file():
            raise AlignmentError(
                "MFA a terminé, mais n’a pas produit le modèle acoustique attendu."
            )
        try:
            shutil.copy2(staged_dictionary, dictionary_path)
            shutil.copy2(staged_acoustic_model, acoustic_model_path)
        except OSError as error:
            for created_path in (dictionary_path, acoustic_model_path):
                try:
                    created_path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise AlignmentError(
                f"Impossible d’enregistrer les fichiers générés dans {output} : "
                f"{error}"
            ) from error

    for model_type, model_path in (
        ("dictionary", dictionary_path),
        ("acoustic", acoustic_model_path),
    ):
        result = _run(
            [
                str(executable),
                "model",
                "save",
                model_type,
                str(model_path),
                "--name",
                model_name,
            ],
            environment,
        )
        if result.returncode:
            details = _failure_details(result)
            raise AlignmentError(
                f"Impossible d’enregistrer le modèle MFA {model_name} "
                f"({model_type})."
                + (f"\n{details}" if details else "")
            )

    return dictionary_path, acoustic_model_path


def _run(command: list[str], environment: dict[str, str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command,
            capture_output=True,
            check=False,
            env=environment,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as error:
        raise AlignmentError(f"Impossible de lancer MFA : {error}") from error


def _failure_details(result: subprocess.CompletedProcess[str]) -> str:
    sections = []
    for label, output in (("sortie standard", result.stdout), ("erreurs", result.stderr)):
        output = output.strip()
        if not output:
            continue
        if len(output) > 6000:
            output = f"… sortie tronquée …\n{output[-6000:]}"
        sections.append(f"{label} :\n{output}")
    return "\n\n".join(sections)


def _mfa_log_details(
    temporary_directory: Path, result: subprocess.CompletedProcess[str]
) -> str:
    temporary_root = temporary_directory.resolve()
    referenced_paths = re.findall(
        r"(/[^\s\"']+\.log)", f"{result.stdout}\n{result.stderr}"
    )
    log_files: list[Path] = []
    seen: set[Path] = set()
    for raw_path in referenced_paths:
        path = Path(raw_path.rstrip(".,;:"))
        resolved = path.resolve()
        if (
            resolved.is_relative_to(temporary_root)
            and path.is_file()
            and resolved not in seen
        ):
            log_files.append(path)
            seen.add(resolved)

    for path in sorted(temporary_directory.rglob("*.log")):
        resolved = path.resolve()
        if path.name == "pretrained_aligner.log" and resolved not in seen:
            log_files.append(path)
            seen.add(resolved)

    sections = []
    for path in log_files[:3]:
        try:
            size = path.stat().st_size
            with path.open("rb") as log_file:
                log_file.seek(max(0, size - 4000))
                content = log_file.read().decode("utf-8", errors="replace").strip()
        except OSError as error:
            sections.append(
                f"Impossible de lire le journal MFA {path.name} : {error}"
            )
            continue
        if content:
            if size > 4000:
                content = f"… début du journal tronqué …\n{content}"
            sections.append(f"journal MFA ({path.name}) :\n{content}")
    return "\n\n".join(sections)


def _write_failure_log(output: Path, audio: Path, details: str) -> Path:
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output,
            prefix=f"{audio.stem}.mfa-error-",
            suffix=".log",
            delete=False,
        ) as log_file:
            log_file.write(details)
            log_file.write("\n")
            return Path(log_file.name)
    except OSError as error:
        raise AlignmentError(
            f"Impossible d’enregistrer le journal d’échec MFA dans {output} : {error}"
        ) from error


def align_audio(
    audio_file: str | Path,
    transcript_file: str | Path,
    mfa_executable: str,
    dictionary_model: str,
    acoustic_model: str,
    output_directory: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Align one audio file and its text or Transcriber transcript."""
    audio = Path(audio_file).expanduser().resolve()
    transcript = Path(transcript_file).expanduser().resolve()
    output = Path(output_directory).expanduser().resolve()

    if not audio.is_file():
        raise AlignmentError(f"Fichier audio introuvable : {audio}")
    if not transcript.is_file():
        raise AlignmentError(f"Fichier de transcription introuvable : {transcript}")
    transcript_text = _read_transcript(transcript)
    if not transcript_text:
        raise AlignmentError("La transcription est vide.")
    if not dictionary_model.strip() or not acoustic_model.strip():
        raise AlignmentError("Indiquez le dictionnaire et le modèle acoustique MFA.")

    target = output / f"{audio.stem}.TextGrid"
    if target.exists() and not overwrite:
        raise AlignmentError(f"Le fichier existe déjà : {target}")
    try:
        output.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise AlignmentError(f"Impossible de créer le dossier de sortie : {error}") from error

    executable = _resolve_executable(mfa_executable.strip())
    environment = _process_environment(executable)
    version_result = _run([str(executable), "version"], environment)
    if version_result.returncode:
        details = _failure_details(version_result)
        raise AlignmentError(
            "La vérification de MFA a échoué."
            + (f"\n{details}" if details else "")
        )

    version_output = (version_result.stdout + "\n" + version_result.stderr).strip()
    version_match = re.search(r"\b(\d+)\.(\d+)(?:\.\d+)?\b", version_output)
    if not version_match:
        raise AlignmentError(f"Version MFA non reconnue : {version_output or '(vide)'}")
    align_command = "align_legacy" if int(version_match.group(1)) >= 4 else "align"

    try:
        with tempfile.TemporaryDirectory(prefix="praaline-mfa-") as temporary:
            temporary_root = Path(temporary)
            corpus = temporary_root / "corpus" / "speaker_1"
            results = temporary_root / "results"
            mfa_temporary = temporary_root / "mfa-temporary"
            for directory in (corpus, results, mfa_temporary):
                directory.mkdir(parents=True)

            corpus_audio = corpus / audio.name
            corpus_transcript = corpus / f"{audio.stem}.lab"
            shutil.copy2(audio, corpus_audio)
            corpus_transcript.write_text(transcript_text + "\n", encoding="utf-8")

            command = [
                str(executable),
                align_command,
                "--clean",
                "--temporary_directory",
                str(mfa_temporary),
                str(temporary_root / "corpus"),
                dictionary_model.strip(),
                acoustic_model.strip(),
                str(results),
            ]
            result = _run(command, environment)
            if result.returncode:
                details = _failure_details(result)
                log_details = _mfa_log_details(mfa_temporary, result)
                if not log_details:
                    log_details = "Aucun journal interne MFA .log n’a été trouvé."
                details = "\n\n".join(
                    part for part in (details, log_details) if part
                )
                try:
                    failure_log = _write_failure_log(output, audio, details)
                except AlignmentError as error:
                    raise AlignmentError(
                        f"MFA a échoué (code {result.returncode}).\n"
                        f"{details}\n\n{error}"
                    ) from error
                raise AlignmentError(
                    f"MFA a échoué (code {result.returncode})."
                    f"\nJournal détaillé enregistré : {failure_log}"
                )

            textgrids = [
                path
                for path in results.rglob("*")
                if path.is_file()
                and path.suffix.casefold() == ".textgrid"
                and path.stem.casefold() == audio.stem.casefold()
            ]
            if not textgrids:
                raise AlignmentError(
                    "MFA a terminé, mais n’a produit aucun TextGrid pour cet audio."
                )

            if target.exists() and not overwrite:
                raise AlignmentError(f"Le fichier existe déjà : {target}")
            shutil.copy2(textgrids[0], target)
    except AlignmentError:
        raise
    except OSError as error:
        raise AlignmentError(f"Erreur de fichier pendant l’alignement : {error}") from error

    return target
