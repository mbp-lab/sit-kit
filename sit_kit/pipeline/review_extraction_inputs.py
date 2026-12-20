"""Check default normalized inputs before OpenFace and openSMILE. No extraction runs."""

from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from json import dumps as quote
from pathlib import Path
import sys

from .extraction_index import read_index
from .extraction_inputs import Unavailable, assess, probe_audio
from .normalization_console import dataset_label
from .normalization_private import _directory, export_review
from .normalization_review import coverage
from .review_normalization import _Parser, _load_registry


def _turn_summary(result):
    if result.schedule is None:
        return "Participant turns unknown | no effective plan", "Audio streams unknown"
    speaking = [c for c in result.clips if c.turns]
    if not speaking:
        return "Participant turns | 0 scheduled", "Audio streams | no scheduled turns"
    total = sum(len(c.turns) for c in speaking)
    indexed = sum(len(c.turns) for c in speaking if c.indexed)
    files = sum(c.indexed for c in speaking)
    outside = sum(len(c.outside or ()) for c in speaking)
    unknown = sum(len(c.turns) for c in speaking if c.outside is None)
    lost = sum(len(c.turns) for c in speaking if c.indexed and c.audio == "input missing")
    turns = (f"Participant turns | {indexed}/{total} indexed across {files}/{len(speaking)} files, "
             f"{total - indexed} withheld, {lost} missing on disk")
    if indexed > unknown:
        turns += f", {outside} outside duration"
    if unknown:
        turns += f", {unknown} timing unassessed"
    counts = Counter(c.audio for c in speaking)
    if not result.audio_requested:
        audio = "not requested"
    else:
        checked = counts["present"] + counts["absent"] + counts["check failed"]
        audio = (f"{checked} files checked, {counts['present']} present, "
                 f"{counts['absent']} absent, {counts['check failed']} errors")
    return turns, f"Audio streams | {audio}"


def _summary(result):
    summary = result.pair.summary
    outcomes = summary["outcomes"]
    files = len(result.index.files)
    binding = (f"{files} keys match, byte identity unverified" if result.index.exists
               else "empty run, no index")
    if result.pattern is None:
        binding += ", stem identity unverified"
    yield (f"{dataset_label(summary['dataset'])} | {summary['eligible']} eligible rows, "
           f"{files} validated, {outcomes['manual_review']} held, "
           f"{outcomes['excluded_low_fps']} low FPS, {outcomes['failed']} failed | {binding}")
    people = Counter(p.status for p in result.participants.values())
    if result.schedule is None:
        yield f"Participants | {len(result.participants)} eligible, completeness unknown"
    else:
        yield (f"Participants | {people['complete']} QC-complete, {people['partial']} partial, "
               f"{people['none']} with no validated clips")
    missing = len(result.index.missing)
    yield (f"Visual inputs | {files - missing}/{len(result.clips)} files available, "
           f"{missing} indexed files missing or empty | "
           f"{summary['warning_clips']} eligible rows with QC warnings")
    s, o = result.review.sources, result.review.outputs
    yield (f"Frame review | source {s.sparse} sparse, {s.unassessed} unassessed | "
           f"output {o.low} low, {o.high} high, {o.unassessed} unassessed")
    yield from _turn_summary(result)


def _details(result):
    summary = result.pair.summary
    yield f"Run {quote(summary['run_id'])} | protocol {quote(summary['sit_version'])}"
    for identifier, person in sorted(result.participants.items()):
        missing = ""
        if person.missing:
            missing = " | missing keys " + ", ".join(map(quote, person.missing))
        yield f"ID {quote(identifier)} | {person.status}{missing}"
    for c in sorted(result.clips, key=lambda clip: not clip.issues):
        if not c.issues and not c.turns and not c.warnings:
            continue
        state = "indexed" if c.indexed else "withheld"
        details = " | ".join((state, *c.issues))
        if c.warnings:
            details += " | QC warnings " + ", ".join(c.warnings)
        yield f"ID {quote(c.id)}   clip {quote(c.clip)} | {details}"
        for t in c.turns:
            start = "beginning" if t.start is None else f"{t.start} s"
            end = "end" if t.end is None else f"{t.end} s"
            note = ""
            if c.outside is None:
                note = " | timing unassessed"
            elif t.ordinal in c.outside:
                note = " | outside reported duration"
            yield (f"  {t.speaker} #{t.ordinal} {quote(t.label)} | {start} to {end} | "
                   f"audio {c.audio}{note}")


def _render(results, unavailable, *, private=False):
    selected = len(results) + len(unavailable)
    lines = [coverage(len(results), selected) + " datasets | QC and default index"]
    lines.extend(unavailable)
    for result in results:
        lines.extend(_summary(result))
        if private:
            lines.extend(_details(result))
    if results:
        lines.append("Speech, interval coverage and extraction success remain unverified.")
    return "\n".join(lines)


def _collect(configs, args, index_reader, audio_probe):
    results, unavailable = [], []
    names = Counter(name for cfg in configs if isinstance(name := getattr(cfg, "name", None), str))
    for cfg in configs:
        label = "[dataset]"
        try:
            if cfg is None:
                raise Unavailable("unknown registry key")
            label = dataset_label(cfg.name)
            if names[cfg.name] > 1:
                raise Unavailable("duplicate selection")
            results.append(assess(cfg, check_audio=args.check_audio,
                                  index_reader=index_reader, audio_probe=audio_probe))
        except Unavailable as error:
            unavailable.append(f"{label} unavailable | {error}")
        except Exception:
            unavailable.append(f"{label} unavailable | check configuration and storage")
    return results, unavailable


class _Changed(Exception):
    """Retry presentation without unstable inputs, never repeat media probes."""


def _check_destination(directory, configs):
    """Keep even an explicit export outside the selected datasets and sealed demos."""
    directory = Path(directory).absolute()
    with _directory(directory, export=True):
        pass
    ancestors = (directory, *directory.parents)
    if any((p / ".sit-kit-normalization-v1.json").exists() for p in ancestors):
        raise ValueError
    for cfg in configs:
        if cfg is None:
            continue
        for root in (getattr(cfg, "processed", None), getattr(cfg, "path", None)):
            if isinstance(root, (str, Path)) and Path(root).exists() and any(
                    p.samefile(root) for p in ancestors):
                raise ValueError


def _present(results, unavailable, args):
    def verify():
        changed = [r for r in results if not r.stable()]
        if changed:
            raise _Changed(changed)

    while True:
        console = _render(results, unavailable, private=args.show_ids)
        try:
            verify()
            if results and args.private_report_dir:
                private = _render(results, unavailable, private=True)
                saved = export_review(Path(args.private_report_dir[0]), private, verify=verify)
                console += f"\nPrivate report saved | {saved.parent.name}/{saved.name}"
        except _Changed as error:
            for result in error.args[0]:
                results.remove(result)
                label = dataset_label(result.pair.summary["dataset"])
                unavailable.append(f"{label} unavailable | inputs changed")
            continue
        except Exception:
            print("Private export failed. Check the authorized directory outside Git.",
                  file=sys.stderr)
            return 2
        print(console)
        return 1 if unavailable or any(not r.inspection_ok for r in results) else 0


def main(argv=None, *, registry=None, index_reader=read_index, audio_probe=probe_audio):
    parser = _Parser(prog="python -B -m sit_kit.pipeline.review_extraction_inputs",
                     description=__doc__, allow_abbrev=False)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("-d", "--dataset", action="append", metavar="KEY",
                           help="Select a registry key. Repeat for more datasets.")
    selection.add_argument("--all-active", action="store_true", help="Select all active datasets.")
    parser.add_argument("--check-audio", action="store_true",
                        help="Use FFprobe once per available participant-turn file.")
    private = parser.add_mutually_exclusive_group()
    private.add_argument("--show-ids", action="store_true", help="Private interactive terminal only.")
    private.add_argument("--private-report-dir", action="append", metavar="DIR",
                         help="Save a private report beneath an approved directory outside Git.")
    try:
        args = parser.parse_args(argv)
        if args.dataset and (not all(k.strip() for k in args.dataset)
                             or len(set(args.dataset)) != len(args.dataset)):
            raise ValueError
        if args.private_report_dir and (len(args.private_report_dir) != 1
                                        or not args.private_report_dir[0].strip()):
            raise ValueError
    except ValueError:
        print("Select distinct -d KEY values or --all-active. See --help for options.",
              file=sys.stderr)
        return 2
    if args.show_ids and not getattr(sys.stdout, "isatty", lambda: False)():
        print("ID output requires a private interactive terminal.", file=sys.stderr)
        return 2
    try:
        # Keep initializer and optional reader diagnostics out of redirected console output.
        with redirect_stdout(None), redirect_stderr(None):
            if registry is None:
                registry = _load_registry()
            configs = (list(registry.values()) if args.all_active
                       else [registry.get(k) for k in args.dataset])
        if not configs:
            print("No active datasets selected (0/0 verified).")
            return 1
        if args.private_report_dir:
            try:
                _check_destination(args.private_report_dir[0], configs)
            except (OSError, ValueError):
                print("Choose a private directory outside Git and the datasets.", file=sys.stderr)
                return 2
        with redirect_stdout(None), redirect_stderr(None):
            results, unavailable = _collect(configs, args, index_reader, audio_probe)
        return _present(results, unavailable, args)
    except KeyboardInterrupt:
        print("Inspection interrupted.", file=sys.stderr)
        return 130
    except Exception:
        print("Inspection unavailable. Check the configuration and storage privately.",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
