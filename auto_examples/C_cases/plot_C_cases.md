> The computations and figures of the chapter The Running Cases of the book, in the order in which they appear there. Table tbl-app-column-tags Table tbl-app-column-events

Source: https://complexsystemsintelligence.github.io/pysoftsensor/auto_examples/C_cases/plot_C_cases.html

# The Running Cases

The computations and figures of the chapter *The Running Cases* of the book, in the order in which they appear there.

Setup

```Python
import warnings

[warnings.filterwarnings](https://docs.python.org/3/library/warnings.html#warnings.filterwarnings)("ignore")
import pandas as pd

import pysoftsensor as pss

[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.max_colwidth", 90)
[pd.set_option](https://pandas.pydata.org/docs/reference/api/pandas.set_option.html#pandas.set_option)("display.width", 120)
column = [pss.datasets.make_column](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_column.html#pysoftsensor.datasets.make_column)()
polymer = [pss.datasets.make_polymer](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_polymer.html#pysoftsensor.datasets.make_polymer)()
spectra = [pss.datasets.make_spectra](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_spectra.html#pysoftsensor.datasets.make_spectra)()

def tags(case):
    return [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(case.meta["tags"], index=["unit", "description"]).T

def events(case):
    ev = case.events.sort_values("start").copy()
    ev["start"] = ev.start.dt.strftime("%Y-%m-%d %H:%M")
    ev["end"] = ev.end.dt.strftime("%Y-%m-%d %H:%M")
    return ev.set_index("start")

```

Table `tbl-app-column-tags`

```Python
pss.plotting.show_table(tags(column), "C_cases/tbl-app-column-tags")

```

```
         unit                                                       description
F_feed    t/h                                                    feed flow rate
T_feed     °C                                                  feed temperature
P_top     bar                                           top (overhead) pressure
T_top      °C                                                   top temperature
F_reflux  t/h                                                  reflux flow rate
T_tray6    °C                                temperature of tray 6 (controlled)
T_tray12   °C                                            temperature of tray 12
T_bottom   °C                                                bottom temperature
Q_reb      MW  reboiler duty (manipulated by the tray-6 temperature controller)
F_bottom  t/h                                          bottom product flow rate
L_sump      %                                                        sump level
SP_tray6   °C                    set point of the tray-6 temperature controller

```

|  | unit | description |
|---|---|---|
| F_feed | t/h | feed flow rate |
| T_feed | °C | feed temperature |
| P_top | bar | top (overhead) pressure |
| T_top | °C | top temperature |
| F_reflux | t/h | reflux flow rate |
| T_tray6 | °C | temperature of tray 6 (controlled) |
| T_tray12 | °C | temperature of tray 12 |
| T_bottom | °C | bottom temperature |
| Q_reb | MW | reboiler duty (manipulated by the tray-6 temperature controller) |
| F_bottom | t/h | bottom product flow rate |
| L_sump | % | sump level |
| SP_tray6 | °C | set point of the tray-6 temperature controller |

Table `tbl-app-column-events`

```Python
pss.plotting.show_table(events(column), "C_cases/tbl-app-column-events")

```

```
                               end             kind                                                          description
start
2026-02-13 04:48  2026-02-16 04:48  analyser outage                                     gas chromatograph out of service
2026-03-14 00:00  2026-07-12 00:00   operating mode               summer gasoline specification (lower tray-6 set point)
2026-03-29 11:10  2026-03-29 19:30     frozen value                                P_top flat-lined (communication loss)
2026-04-22 10:45  2026-04-22 20:00     frozen value                                P_top flat-lined (communication loss)
2026-04-23 19:12  2026-04-28 19:12  analyser outage                                     gas chromatograph out of service
2026-05-08 04:45  2026-05-08 10:45         data gap                                   historian outage, all tags missing
2026-05-14 04:48  2026-05-26 04:48      feed change  new crude: heavier feed shifts the temperature–composition relation
2026-06-01 05:30  2026-06-01 10:55     frozen value                                P_top flat-lined (communication loss)
2026-06-06 21:36  2026-06-08 09:36         shutdown                                     reboiler cleaning; fouling reset
2026-06-18 00:00  2026-07-13 00:00   analyser drift                gas chromatograph calibration drift (+0.012 mol%/day)
2026-07-31 04:48  2026-08-12 04:48     sensor fault      bottom thermocouple drifts +0.35 °C/day, replaced after 12 days
2026-08-12 04:48  2026-08-14 04:48  analyser outage                                     gas chromatograph out of service

```

|  | end | kind | description |
|---|---|---|---|
| start |  |  |  |
| 2026-02-13 04:48 | 2026-02-16 04:48 | analyser outage | gas chromatograph out of service |
| 2026-03-14 00:00 | 2026-07-12 00:00 | operating mode | summer gasoline specification (lower tray-6 set point) |
| 2026-03-29 11:10 | 2026-03-29 19:30 | frozen value | P_top flat-lined (communication loss) |
| 2026-04-22 10:45 | 2026-04-22 20:00 | frozen value | P_top flat-lined (communication loss) |
| 2026-04-23 19:12 | 2026-04-28 19:12 | analyser outage | gas chromatograph out of service |
| 2026-05-08 04:45 | 2026-05-08 10:45 | data gap | historian outage, all tags missing |
| 2026-05-14 04:48 | 2026-05-26 04:48 | feed change | new crude: heavier feed shifts the temperature–composition relation |
| 2026-06-01 05:30 | 2026-06-01 10:55 | frozen value | P_top flat-lined (communication loss) |
| 2026-06-06 21:36 | 2026-06-08 09:36 | shutdown | reboiler cleaning; fouling reset |
| 2026-06-18 00:00 | 2026-07-13 00:00 | analyser drift | gas chromatograph calibration drift (+0.012 mol%/day) |
| 2026-07-31 04:48 | 2026-08-12 04:48 | sensor fault | bottom thermocouple drifts +0.35 °C/day, replaced after 12 days |
| 2026-08-12 04:48 | 2026-08-14 04:48 | analyser outage | gas chromatograph out of service |

Table `tbl-app-polymer-grades`

```Python
pss.plotting.show_table(pss.datasets.POLYMER_GRADES, "C_cases/tbl-app-polymer-grades")

```

```
       H2_C2  C4_C2  T_reactor
grade
A        0.1   0.03         86
B       0.22  0.045         88
C       0.38   0.04         90
D        0.6   0.02         92

```

|  | H2_C2 | C4_C2 | T_reactor |
|---|---|---|---|
| grade |  |  |  |
| A | 0.10 | 0.030 | 86.0 |
| B | 0.22 | 0.045 | 88.0 |
| C | 0.38 | 0.040 | 90.0 |
| D | 0.60 | 0.020 | 92.0 |

Table `tbl-app-polymer-tags`

```Python
pss.plotting.show_table(tags(polymer), "C_cases/tbl-app-polymer-tags")

```

```
              unit                                             description
T_reactor       °C                                 reactor bed temperature
P_C2           bar                               ethylene partial pressure
H2_C2      mol/mol  hydrogen / ethylene ratio (online GC of the cycle gas)
C4_C2      mol/mol                     butene / ethylene ratio (comonomer)
F_cat         kg/h                                      catalyst feed rate
F_C2           t/h                                   ethylene make-up flow
prod_rate      t/h                          production rate (heat balance)
bed_mass         t                                                bed mass

```

|  | unit | description |
|---|---|---|
| T_reactor | °C | reactor bed temperature |
| P_C2 | bar | ethylene partial pressure |
| H2_C2 | mol/mol | hydrogen / ethylene ratio (online GC of the cycle gas) |
| C4_C2 | mol/mol | butene / ethylene ratio (comonomer) |
| F_cat | kg/h | catalyst feed rate |
| F_C2 | t/h | ethylene make-up flow |
| prod_rate | t/h | production rate (heat balance) |
| bed_mass | t | bed mass |

Table `tbl-app-spectra-tags`

```Python
pss.plotting.show_table(tags(spectra), "C_cases/tbl-app-spectra-tags")

```

```
          unit         description
T           °C  sample temperature
F1        kg/h              feed 1
F2        kg/h              feed 2
density  g/cm³       density meter

```

|  | unit | description |
|---|---|---|
| T | °C | sample temperature |
| F1 | kg/h | feed 1 |
| F2 | kg/h | feed 2 |
| density | g/cm³ | density meter |

Table `tbl-app-furnace-tags`

```Python
furnace = [pss.datasets.make_furnace](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_furnace.html#pysoftsensor.datasets.make_furnace)()
pss.plotting.show_table(tags(furnace), "C_cases/tbl-app-furnace-tags")

```

```
           unit                                            description
F_feed      t/h                               feed rate to the furnace
rho_feed  kg/m3            feed density (heavier feed needs more heat)
T_in         °C               feed temperature after the preheat train
COT          °C  coil outlet temperature (set by the product campaign)
T_amb        °C                                    ambient temperature
O2        vol %                          excess oxygen in the flue gas
T_stack      °C                                      stack temperature
Q_fuel     GJ/h              fired duty: fuel gas flow × heating value

```

|  | unit | description |
|---|---|---|
| F_feed | t/h | feed rate to the furnace |
| rho_feed | kg/m3 | feed density (heavier feed needs more heat) |
| T_in | °C | feed temperature after the preheat train |
| COT | °C | coil outlet temperature (set by the product campaign) |
| T_amb | °C | ambient temperature |
| O2 | vol % | excess oxygen in the flue gas |
| T_stack | °C | stack temperature |
| Q_fuel | GJ/h | fired duty: fuel gas flow × heating value |

Table `tbl-app-furnace-events`

```Python
pss.plotting.show_table(events(furnace), "C_cases/tbl-app-furnace-events")

```

```
                               end          kind                           description
start
2026-02-06 15:00  2026-02-12 20:00    excess air               poor excess-air control
2026-07-05 01:00  2026-07-13 00:00    excess air               poor excess-air control
2026-07-14 02:00  2026-07-20 20:00    excess air               poor excess-air control
2026-08-08 00:00  2026-08-10 00:00      cleaning                 preheat train cleaned
2026-10-12 16:00  2026-10-21 16:00  burner fault  burner fault, high stack temperature
2026-11-02 17:00  2026-11-06 18:00    excess air               poor excess-air control
2026-11-08 06:00  2026-11-16 06:00    excess air               poor excess-air control
2026-11-25 22:00  2026-11-29 06:00    excess air               poor excess-air control

```

|  | end | kind | description |
|---|---|---|---|
| start |  |  |  |
| 2026-02-06 15:00 | 2026-02-12 20:00 | excess air | poor excess-air control |
| 2026-07-05 01:00 | 2026-07-13 00:00 | excess air | poor excess-air control |
| 2026-07-14 02:00 | 2026-07-20 20:00 | excess air | poor excess-air control |
| 2026-08-08 00:00 | 2026-08-10 00:00 | cleaning | preheat train cleaned |
| 2026-10-12 16:00 | 2026-10-21 16:00 | burner fault | burner fault, high stack temperature |
| 2026-11-02 17:00 | 2026-11-06 18:00 | excess air | poor excess-air control |
| 2026-11-08 06:00 | 2026-11-16 06:00 | excess air | poor excess-air control |
| 2026-11-25 22:00 | 2026-11-29 06:00 | excess air | poor excess-air control |

Table `tbl-app-activities`

```Python
line = [pss.datasets.make_assembly_line](https://complexsystemsintelligence.github.io/pysoftsensor/api/generated/pysoftsensor.datasets.make_assembly_line.html#pysoftsensor.datasets.make_assembly_line)()
act = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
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

```

```
    nominal time [s] stations
a1                12  1, 3, 6
a2                20  1, 2, 6
a3                 8  1, 2, 5
a4                30     2, 4
a5                15     2, 3
a6                25     3, 4
a7                10     4, 5
a8                18     5, 6

```

|  | nominal time [s] | stations |
|---|---|---|
| a1 | 12.0 | 1, 3, 6 |
| a2 | 20.0 | 1, 2, 6 |
| a3 | 8.0 | 1, 2, 5 |
| a4 | 30.0 | 2, 4 |
| a5 | 15.0 | 2, 3 |
| a6 | 25.0 | 3, 4 |
| a7 | 10.0 | 4, 5 |
| a8 | 18.0 | 5, 6 |

**Total running time of the script:** (0 minutes 5.191 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
