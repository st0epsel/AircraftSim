"""Put flight code into an ArduPilot source tree, as custom controller number 3.

    python3 install.py ~/ardupilot my_controller.cpp            # Copter and Plane
    python3 install.py ~/ardupilot my_controller.cpp --show     # only show what would change

Copies this folder's adapters, flight_code.h and your file (with the headers beside it that it
includes), and adds the lines below to ArduPilot's own files. Running it again replaces your file.
Written for ArduPilot of December 2026; if a line isn't found, nothing is changed and it says which.
ArduPilot is under the GPLv3: whoever passes on firmware built this way has to offer its source.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def edits(lib: str, limit: str, empty_enum: str, args: str) -> dict[str, list[tuple[str, str]]]:
    """Per file: (a line of ArduPilot, what is added after it)."""
    new = f"{lib}_FlightCode"
    return {
        f"{lib}.h": [(f"        {empty_enum:<16}= 2,\n", f"        {'FLIGHT_CODE':<16}= 3,\n")],
        f"{lib}.cpp": [
            (f'#include "{lib}_PID.h"\n', f'#include "{new}.h"\n'),
            (
                "const AP_Param::GroupInfo " + lib + "::var_info[] = {\n",
                f"    // @Group: 3_\n    // @Path: {new}.cpp\n"
                f'    AP_SUBGROUPVARPTR(_backend, "3_", 8, {lib}, _backend_var_info[2]),\n\n',
            ),
            (
                "    switch (CustomControlType(_controller_type))",
                f"        case CustomControlType::FLIGHT_CODE:\n"
                f"            _backend = NEW_NOTHROW {new}({args});\n"
                f"            _backend_var_info[get_type()] = {new}::var_info;\n"
                f"            break;\n",
            ),
        ],
        "": [(f"#define {limit} 2\n", f"#define {limit} 3\n")],
    }


LIBRARIES = {
    "AC_CustomControl": edits(
        "AC_CustomControl",
        "CUSTOMCONTROL_MAX_TYPES",
        "CONT_PID",
        "*this, _ahrs, _att_control, _motors, _dt",
    ),
    "AP_CustomControl": edits(
        "AP_CustomControl", "AP_PLANE_CUSTOMCONTROL_MAX_TYPES", "PID", "*this, _dt"
    ),
}


def changed(folder: Path, lib: str) -> dict[Path, str]:
    """ArduPilot's files with the new lines. Files that have them already stay as they are."""
    plan = LIBRARIES[lib]
    header, source = folder / f"{lib}.h", folder / f"{lib}.cpp"
    h, c = header.read_text(), source.read_text()

    def after(text, line, new, where):
        # Spaces inside a line may differ between versions.
        pattern = r"[ \t]*".join(re.escape(p) for p in line.rstrip("\n").split()) + r"[^\n]*\n"
        found = re.search(r"^[ \t]*" + pattern, text, re.M)
        if not found:
            raise SystemExit(f"{where}: this line isn't there: {line.strip()}")
        return text[: found.end()] + new + text[found.end() :]

    if "FLIGHT_CODE" not in h:
        old, new = plan[""][0]
        if old not in h:
            raise SystemExit(f"{header}: this line isn't there: {old.strip()}")
        h = h.replace(old, new)
        h = after(h, *plan[header.name][0], header)
    if f"{lib}_FlightCode" not in c:
        include, group, case = plan[source.name]
        c = after(c, *include, source)
        # The new group goes to the end of the table, the new case before the default.
        start = c.find(group[0])
        end = c.find("    AP_GROUPEND", start)
        begin = c.find(case[0])
        default = re.compile(r"^[ \t]*default:", re.M).search(c, max(begin, 0))
        if min(start, end, begin) < 0 or not default:
            raise SystemExit(f"{source}: the parameter table or init() looks different")
        c = c[:end] + group[1] + c[end : default.start()] + case[1] + c[default.start() :]
    return {header: h, source: c}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("ardupilot", type=Path)
    p.add_argument("code", type=Path, help="your .cpp file, level TORQUE")
    p.add_argument("--show", action="store_true", help="show the lines, change nothing")
    a = p.parse_args()
    text = a.code.read_text()
    if not re.search(r"^\s*FLIGHT_CODE\s*\(\s*\w+\s*,\s*TORQUE\s*,", text, re.M):
        sys.exit(f"{a.code}: it needs a line FLIGHT_CODE(YourClass, TORQUE, rate)")
    own = [a.code.parent / n for n in re.findall(r'^\s*#include\s+"([\w.]+)"', text, re.M)]
    own = [f for f in own if f.name != "flight_code.h" and f.is_file()]

    writes: dict[Path, str] = {}
    for lib in LIBRARIES:
        folder = a.ardupilot / "libraries" / lib
        if not (folder / f"{lib}.cpp").is_file():
            sys.exit(f"{folder} isn't there: is this an ArduPilot source tree?")
        writes |= changed(folder, lib)
        for f in (*HERE.glob(f"{lib}_FlightCode.*"), HERE / "flight_code_inputs.h"):
            writes[folder / f.name] = f.read_text()
        writes[folder / "flight_code.h"] = (HERE.parent / "flight_code.h").read_text()
        writes[folder / "flight_code_own.cpp"] = text
        writes |= {folder / f.name: f.read_text() for f in own}

    if a.show:
        import difflib

        for path, new in writes.items():
            old = path.read_text() if path.is_file() else ""
            if not old:
                print(f"new file: {path}")
            elif old != new:
                parts = (
                    old.splitlines(1),
                    new.splitlines(1),
                    str(path),
                    "with flight code",
                    "",
                    "",
                    1,
                )
                print("".join(difflib.unified_diff(*parts)))
        return
    for path, new in writes.items():
        if not path.is_file() or path.read_text() != new:
            path.write_text(new)
            print("wrote", path)


if __name__ == "__main__":
    main()
