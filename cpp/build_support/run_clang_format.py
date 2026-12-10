#!/usr/bin/env python3
# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
#
# Modified from the Apache Arrow project for the Terrier project.
"""Runs clang-format check or in-place formatting on C++ source directories."""

import argparse
from collections.abc import Sequence
import difflib
import fnmatch
import os
import subprocess
import sys


def check(
    arguments: argparse.Namespace,
    source_dir: str,
    exclude_globs: Sequence[str],
) -> bool:
    """Checks or formats all C++ files under ``source_dir``.

    Args:
        arguments: Parsed CLI arguments.
        source_dir: Directory to recursively scan.
        exclude_globs: Filename glob patterns to skip.

    Returns:
        True if any formatting discrepancies were found.
    """
    formatted_filenames: list[str] = []
    error = False
    for directory, _, filenames in os.walk(source_dir):
        fullpaths = (
            os.path.join(directory, filename) for filename in filenames
        )
        source_files = [
            path
            for path in fullpaths
            if path.endswith(".h") or path.endswith(".cpp")
        ]
        formatted_filenames.extend(
            filename
            for filename in source_files
            if not any(
                fnmatch.fnmatch(filename, glob_pat)
                for glob_pat in exclude_globs
            )
        )

    if arguments.fix:
        if not arguments.quiet:
            print(
                "\n".join(
                    f"Formatting {filename}" for filename in formatted_filenames
                )
            )
        if formatted_filenames:
            subprocess.check_call(
                [arguments.clang_format_binary, "-i", *formatted_filenames]
            )
        return False

    for filename in formatted_filenames:
        if not arguments.quiet:
            print(f"Checking {filename}")
        with open(filename, encoding="utf-8") as reader:
            formatted = subprocess.check_output(
                [arguments.clang_format_binary, filename], text=True
            )
            original = reader.read()
            diff = list(
                difflib.unified_diff(
                    original.splitlines(keepends=True),
                    formatted.splitlines(keepends=True),
                    fromfile=filename,
                    tofile=f"{filename} (after clang format)",
                )
            )
            if diff:
                print(f"{filename} had clang-format style issues")
                error = True
                sys.stderr.writelines(diff)
    return error


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for clang-format verification."""
    parser = argparse.ArgumentParser(
        description=(
            "Runs clang-format on source files, either fixing in place or "
            "printing a unified diff on formatting mismatches."
        )
    )
    parser.add_argument(
        "clang_format_binary", help="Path to the clang-format binary"
    )
    parser.add_argument(
        "exclude_globs",
        help="Filename containing globs for files to exclude from checks",
    )
    parser.add_argument(
        "--source_dirs",
        required=True,
        help="Comma-separated root directories of the code",
    )
    parser.add_argument(
        "--fix",
        default=False,
        action="store_true",
        help="Re-format source files in place instead of checking diffs",
    )
    parser.add_argument(
        "--quiet",
        default=False,
        action="store_true",
        help="Only print errors",
    )
    parsed_args = parser.parse_args(argv)
    with open(parsed_args.exclude_globs, encoding="utf-8") as handle:
        exclude_globs = [line.strip() for line in handle if line.strip()]

    had_error = False
    for source_dir in parsed_args.source_dirs.split(","):
        if source_dir.strip():
            had_error |= check(parsed_args, source_dir.strip(), exclude_globs)
    return 1 if had_error else 0


if __name__ == "__main__":
    sys.exit(main())
