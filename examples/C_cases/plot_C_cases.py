"""
The Running Cases
=================

The computations and figures of the chapter *The Running Cases* of the book, in the order
in which they appear there.
"""

# %%
# Setup
import warnings

warnings.filterwarnings("ignore")
import pandas as pd

import pysoftsensor as pss

pd.set_option("display.max_colwidth", 90)
pd.set_option("display.width", 120)
column = pss.datasets.make_column()
polymer = pss.datasets.make_polymer()
spectra = pss.datasets.make_spectra()


def tags(case):
    return pd.DataFrame(case.meta["tags"], index=["unit", "description"]).T


def events(case):
    ev = case.events.sort_values("start").copy()
    ev["start"] = ev.start.dt.strftime("%Y-%m-%d %H:%M")
    ev["end"] = ev.end.dt.strftime("%Y-%m-%d %H:%M")
    return ev.set_index("start")


# %%
# Table ``tbl-app-column-tags``
pss.plotting.show_table(tags(column), "C_cases/tbl-app-column-tags")

# %%
# Table ``tbl-app-column-events``
pss.plotting.show_table(events(column), "C_cases/tbl-app-column-events")

# %%
# Table ``tbl-app-polymer-grades``
pss.plotting.show_table(pss.datasets.POLYMER_GRADES, "C_cases/tbl-app-polymer-grades")

# %%
# Table ``tbl-app-polymer-tags``
pss.plotting.show_table(tags(polymer), "C_cases/tbl-app-polymer-tags")

# %%
# Table ``tbl-app-spectra-tags``
pss.plotting.show_table(tags(spectra), "C_cases/tbl-app-spectra-tags")

# %%
# Table ``tbl-app-furnace-tags``
furnace = pss.datasets.make_furnace()
pss.plotting.show_table(tags(furnace), "C_cases/tbl-app-furnace-tags")

# %%
# Table ``tbl-app-furnace-events``
pss.plotting.show_table(events(furnace), "C_cases/tbl-app-furnace-events")

# %%
# Table ``tbl-app-activities``
line = pss.datasets.make_assembly_line()
act = pd.DataFrame(
    {
        "nominal time [s]": pss.datasets.ACTIVITY_NOMINAL,
        "stations": [
            ", ".join(
                str(s) for s, a in pss.datasets.STATION_ACTIVITIES.items() if k in a
            )
            for k in pss.datasets.ACTIVITY_NOMINAL.index
        ],
    }
)
pss.plotting.show_table(act, "C_cases/tbl-app-activities")
