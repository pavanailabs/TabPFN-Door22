"""List every OpenML table that could be a test table and say why each one is in or out.

Writes tables.csv. The choice was made before any model was scored on these tables.
"""

import csv
import json
import re
import urllib.request

QUERY = ("https://www.openml.org/api/v1/json/data/list/status/active/number_classes/3..26/number_missing_values/0/"
         "number_instances/100..100000/number_features/3..31/limit/10000")
DEVELOPMENT = {42585: "penguins", 61: "iris", 187: "wine", 1499: "seeds", 54: "vehicle"}
OUT = {
    6: "made by a program (it distorted the pictures of the letters)",
    11: "kinds computed from its columns (which side of a scale goes down)",
    1508: "kinds computed from its columns (by the authors' classifier)",
    1525: "kinds computed from its columns (three if-then rules give all of them)",
    329: "made up for a psychology experiment",
    1459: "made by a program",
    40496: "made by a program (simulated display)",
    41027: "made by the rules of a game",
    48301: "made by a program",
    694: "the kinds are years",
    46420: "the kinds are price moves",
    4340: "no description of what was measured",
    41671: "no description of what was measured",
    42544: "no description of what was measured",
    46361: "no traceable source",
    46372: "no traceable source",
    46505: "no traceable source",
    46752: "no traceable source",
    46761: "no traceable source",
    46762: "no traceable source (the kinds are exactly 40/30/20/10% of the rows)",
    46764: "no traceable source",
    1512: "missing values hidden behind a number",
    1513: "missing values hidden behind a number",
    **dict.fromkeys((41, 1465, 1565, 48205), "fewer than three kinds with 30 rows"),
}
COPIES = {  # the same rows again, or the same measurements on other images or wines: the first one in range stays
    952: 41, 1413: 61, 1500: 1499, 1526: 1525, 1559: 1465, 40671: 39, 40984: 36, 44153: 54, 46334: 41, 46336: 329,
    40691: 40498, 46614: 39, 46842: 46600, 46873: 46752, 46879: 46761, 46880: 46762, 46941: 46600, 48186: 18, 48191: 41, 48194: 61,
    48197: 1499, 48198: 36, 48200: 40682, 48201: 54, 48203: 187, **dict.fromkeys(range(1528, 1547), 1527),
}


def reason(i, name, rows, columns, kinds, smallest):
    if i in DEVELOPMENT:
        return "development", ""
    if not 2 <= columns <= 20:
        return "no", "more than 20 columns"
    if i in COPIES:  # another version, another image or another upload of the same measurements
        return "no", f"copy or sister of {COPIES[i]}"
    if "iris" in name.lower() or "iriiiiiis" in name:
        return "no", "copy or sister of 61"
    if re.search(r"_seed_\d_", name):
        return "no", "random part of another table"
    if i in OUT:
        return "no", OUT[i]
    return "test", ""


if __name__ == "__main__":
    with urllib.request.urlopen(QUERY, timeout=60) as response:
        found = json.load(response)["data"]["dataset"]
    lines = []
    for e in found:
        q = {k["name"]: float(k["value"]) for k in e["quality"] if k["value"] not in ("", None)}
        rows, features, numeric = (int(q.get(k, 0)) for k in ("NumberOfInstances", "NumberOfFeatures", "NumberOfNumericFeatures"))
        if numeric != features - 1:
            continue  # numbers only, apart from the kind
        shape = rows, numeric, int(q["NumberOfClasses"]), int(q.get("MinorityClassSize", 0))
        lines.append([e["did"], e["name"], *shape[:3], *reason(e["did"], e["name"], *shape)])
    lines.append([42585, "penguins", 344, 4, 3, "development", ""])
    with open("tables.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["openml_id", "name", "rows", "columns", "kinds", "use", "why_not"])
        out.writerows(sorted(lines))
