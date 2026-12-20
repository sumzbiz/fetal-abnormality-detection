"""Write the measured release numbers into README.md from reports/release_test_*.json.

Run after scripts/test_release.py (online, --offline and --remove-uv):

  uv run python scripts/update_readme_release.py
"""

import json

from fetalscan.paths import REPO_ROOT

repo = REPO_ROOT
rep = repo / "reports"
on = json.loads((rep / "release_test_online.json").read_text(encoding="utf-8"))
off = json.loads((rep / "release_test_offline.json").read_text(encoding="utf-8"))
fb = json.loads((rep / "release_test_online_uv_fallback.json").read_text(encoding="utf-8"))


def bench(d: dict, threads: int) -> str:
    line = next(
        x for x in d["benchmark"]["text"].splitlines() if x.startswith(f"{threads} threads")
    )
    median = line.split("median ", 1)[1].split(",", 1)[0]
    return median


for d in (on, off, fb):
    assert d["first_start"]["exit_code"] == 0 and d["second_start"]["exit_code"] == 0
    assert d["health"]["status"] == "ok" and d["predict"]["accepted"] is True
    assert d["stop"]["exit_code"] == 0 and d["stop"]["server_down_after"] is True
    assert d["path_has_spaces"] is True
assert off["internet_blocked"] is True and fb["uv_removed_before_start"] is True

powers = {d.get(k) for d in (on, off, fb) for k in ("power", "power_at_end")} - {None}
if not powers:
    power_text = ""
elif powers <= {"mains", "mains (no battery)"}:
    power_text = ", on mains power,"
elif powers == {"battery"}:
    power_text = ", on battery power (slower than on mains power),"
else:
    power_text = ", partly on battery power (slower than on mains power),"

START = "<!-- release-measurements: generated from reports/release_test_*.json -->"
END = "<!-- /release-measurements -->"
section = f"""{START}
### Measured package size and first start

Measured on the development laptop (Ryzen 7 7840HS, Windows 11){power_text} by `scripts/test_release.py`;
the results are in `reports/release_test_online.json`, `reports/release_test_offline.json` and
`reports/release_test_online_uv_fallback.json`. Each zip was extracted into a new folder whose
path contains spaces and started with PATH cut down to the Windows system folders; the offline
zip ran with the internet blocked. MB as Windows shows them (1 MB = 1,048,576 bytes).

| | FetalScanCheck.zip | FetalScanCheck_offline.zip |
|---|---|---|
| Zip size | {on["zip_mb"]} MB | {off["zip_mb"]} MB |
| Extracted | {on["extracted_mb"]} MB | {off["extracted_mb"]} MB |
| Disk space after the first start | {on["installed_mb"]["total"]} MB | {off["installed_mb"]["total"]} MB |
| First start (sets up Python and the packages) | {on["first_start"]["seconds"]} s, with internet | {off["first_start"]["seconds"]} s, no internet |
| Later starts | {on["second_start"]["seconds"]} s | {off["second_start"]["seconds"]} s |
| One scan, whole pipeline (`benchmark.bat`, median, 2 threads) | {bench(on, 2)} | {bench(off, 2)} |

The online first start downloaded {on["first_start"]["downloads_listed_by_uv"]["total_mb"]} MB that uv lists in `logs\\setup.log` (the Python 3.12
archive and the larger packages; uv does not list the small ones), so on a slower connection it
takes longer than here. If `tools\\uv.exe` is missing, `start.bat` first installs uv with its
official installer; that first start took {fb["first_start"]["seconds"]} s. This laptop is faster than a typical low-spec
one, so run `benchmark.bat` on the target machine.
{END}
"""

readme = repo / "README.md"
text = readme.read_text(encoding="utf-8")
if START in text:
    head, rest = text.split(START, 1)
    tail = rest.split(END, 1)[1].lstrip("\n")
    text = head + section + "\n" + tail
else:
    anchor = "## Develop and reproduce\n"
    assert text.count(anchor) == 1
    text = text.replace(anchor, section + "\n" + anchor)
readme.write_text(text, encoding="utf-8", newline="\n")
print(section)
