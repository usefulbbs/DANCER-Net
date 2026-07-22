"""Compatibility entry point for the original MainRun_all_2.py command."""

import sys

from dancer_net.cli import main


def translate_legacy_arguments(arguments):
    translated = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument == "--test_target":
            translated.append("--target-distance")
        elif argument in {"--mode_selection", "--pred"}:
            if index + 1 >= len(arguments):
                raise ValueError(f"{argument} requires a value")
            if argument == "--mode_selection" and arguments[index + 1] != "3":
                raise ValueError("This repository contains only DANCER-Net (mode 3).")
            index += 2
            continue
        elif argument == "--data_mode":
            if index + 1 >= len(arguments):
                raise ValueError("--data_mode requires True or False")
            value = arguments[index + 1].lower()
            translated.extend(
                ["--preprocessing", "snv" if value == "true" else "raw"]
            )
            index += 2
            continue
        else:
            translated.append(argument)
        index += 1

    if "--protocol" not in translated:
        translated.extend(["--protocol", "legacy"])
    return translated


if __name__ == "__main__":
    sys.argv[1:] = translate_legacy_arguments(sys.argv[1:])
    main()
