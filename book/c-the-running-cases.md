# C The Running Cases

> The three cases of the book are simulators written for it and included in pysoftsensor.datasets.

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/c-the-running-cases.html

## Appendix C
The Running Cases

The three cases of the book are simulators written for it and included in pysoftsensor.datasets. They are not copies of real plants, but they reproduce the features that make real soft sensor problems hard: control loops, delays, laboratory error and gross errors, operating changes, drift, faults and data quality problems – and, unlike real plants, they return the truth. Every call with the same seed returns the same data.

### C.1 The Pannon Column

A debutaniser: butanes are separated from a gasoline fraction; the target is the butane content of the bottom product (C4_bottom, mol %). The tray-6 temperature is controlled by the reboiler duty; the summer gasoline specification lowers its set point. A gas chromatograph analyses the bottom product four times an hour, the laboratory three times a day (06, 14 and 22 h) with results 1.5–4 hours later and about 1.2 % gross errors. Process data are 5-minute averages over 240 days from 1 January 2026; the book uses January–April for development and May–August for operation (column.split("2026-05-01")).

Table C.1. Tags of the Pannon Column.

|  | unit | description |
|---|---|---|
| F_feed | t/h | feed flow rate |
| T_feed | ∘C | feed temperature |
| P_top | bar | top (overhead) pressure |
| T_top | ∘C | top temperature |
| F_reflux | t/h | reflux flow rate |
| T_tray6 | ∘C | temperature of tray 6 (controlled) |
| T_tray12 | ∘C | temperature of tray 12 |
| T_bottom | ∘C | bottom temperature |
| Q_reb | MW | reboiler duty (manipulated by the tray-6 temperature controller) |
| F_bottom | t/h | bottom product flow rate |
| L_sump | % | sump level |
| SP_tray6 | ∘C | set point of the tray-6 temperature controller |

Table C.2. Planted events of the Pannon Column.

| start | end | kind | description |
|---|---|---|---|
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
| 2026-07-31 04:48 | 2026-08-12 04:48 | sensor fault | bottom thermocouple drifts +0.35 ∘C/day, replaced after 12 days |
| 2026-08-12 04:48 | 2026-08-14 04:48 | analyser outage | gas chromatograph out of service |

The truth frame holds the true composition, the feed composition, the heavy-component fraction of the feed, the reboiler efficiency, the operating mode and the running flag (false during the shutdown, the three hours after it and the historian gap).

### C.2 The Pannon Polymer reactor

A gas-phase polyethylene reactor producing four grades in the campaign A–B–C–D–C–B; the target is the melt index (MI, g/10 min). The instantaneous melt index follows a kinetic relation in the hydrogen and comonomer ratios and the temperature; the bed’s melt index follows it through residence-time mixing (section [5.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#the-melt-index-of-a-polyethylene-reactor)). A new catalyst batch shifts the kinetic constant. Laboratory samples are taken about every four hours, with results 1–1.5 hours later and 4 % repeatability. Process data are 10-minute values over 150 days; the book splits them at 20 March 2026.

Table C.3. Grade recipes of the Pannon Polymer reactor.

| grade | H2_C2 | C4_C2 | T_reactor |
|---|---|---|---|
| A | 0.1 | 0.03 | 86 |
| B | 0.22 | 0.045 | 88 |
| C | 0.38 | 0.04 | 90 |
| D | 0.6 | 0.02 | 92 |

Table C.4. Tags of the Pannon Polymer reactor.

|  | unit | description |
|---|---|---|
| T_reactor | ∘C | reactor bed temperature |
| P_C2 | bar | ethylene partial pressure |
| H2_C2 | mol/mol | hydrogen / ethylene ratio (online GC of the cycle gas) |
| C4_C2 | mol/mol | butene / ethylene ratio (comonomer) |
| F_cat | kg/h | catalyst feed rate |
| F_C2 | t/h | ethylene make-up flow |
| prod_rate | t/h | production rate (heat balance) |
| bed_mass | t | bed mass |

### C.3 Pannon Spectra

Near-infrared-like spectra (300 wavelengths, 1100–2500 nm) of a three-component blend, taken every 45 minutes; the target is the analyte concentration (conc, w/w %). Each spectrum is a Beer–Lambert sum of Gaussian-band component spectra, distorted by multiplicative scatter, baseline offset and slope, a temperature-dependent band shift and detector noise; the lamp is replaced halfway. Process measurements of the blending step and laboratory references (repeatability 0.15 w/w %) accompany every spectrum; the spectra are in spectra.meta["spectra"].

Table C.5. Process measurements of the Pannon Spectra case.

|  | unit | description |
|---|---|---|
| T | ∘C | sample temperature |
| F1 | kg/h | feed 1 |
| F2 | kg/h | feed 2 |
| density | g/cm3 | density meter |

### C.4 Benchmark data

load_debutanizer() and load_sru() download the classic industrial debutaniser and sulphur recovery unit data sets of [[14]] from OpenML when a network connection is available (section [C.7]). They are not redistributed with the package.

### C.5 The Pannon Furnace

A crude oil furnace heating the feed from the outlet of the preheat train to the coil outlet temperature; the quantity of interest is the fired duty (Q_fuel, GJ/h) and its energy target (chapter [18](https://complexsystemsintelligence.github.io/pysoftsensor/book/18-energy-monitoring-with-soft-sensors.html#energy-monitoring-with-soft-sensors)). Three product campaigns – light, medium, heavy – with different feed rates, densities and coil outlet temperatures alternate every one to four weeks. Hourly data over 365 days from 1 January 2026. The truth frame holds the duty of a clean furnace at design excess air (Q_target), the campaign, the excess duty caused by fouling and by excess air and burner problems, the fouling-induced drop of the inlet temperature and the burner-fault flag.

Table C.6. Tags of the Pannon Furnace.

|  | unit | description |
|---|---|---|
| F_feed | t/h | feed rate to the furnace |
| rho_feed | kg/m3 | feed density (heavier feed needs more heat) |
| T_in | ∘C | feed temperature after the preheat train |
| COT | ∘C | coil outlet temperature (set by the product campaign) |
| T_amb | ∘C | ambient temperature |
| O2 | vol % | excess oxygen in the flue gas |
| T_stack | ∘C | stack temperature |
| Q_fuel | GJ/h | fired duty: fuel gas flow × heating value |

Table C.7. Planted events of the Pannon Furnace. Fouling of the preheat train grows continuously from the start and again after the cleaning.

| start | end | kind | description |
|---|---|---|---|
| 2026-02-06 15:00 | 2026-02-12 20:00 | excess air | poor excess-air control |
| 2026-07-05 01:00 | 2026-07-13 00:00 | excess air | poor excess-air control |
| 2026-07-14 02:00 | 2026-07-20 20:00 | excess air | poor excess-air control |
| 2026-08-08 00:00 | 2026-08-10 00:00 | cleaning | preheat train cleaned |
| 2026-10-12 16:00 | 2026-10-21 16:00 | burner fault | burner fault, high stack temperature |
| 2026-11-02 17:00 | 2026-11-06 18:00 | excess air | poor excess-air control |
| 2026-11-08 06:00 | 2026-11-16 06:00 | excess air | poor excess-air control |
| 2026-11-25 22:00 | 2026-11-29 06:00 | excess air | poor excess-air control |

### C.6 The blending tank and the assembly line

Two smaller data sets serve the recursive estimation of chapter [6](https://complexsystemsintelligence.github.io/pysoftsensor/book/06-recursive-and-constrained-estimation.html#recursive-and-constrained-estimation). make_blending simulates a well-mixed tank of unit volume with five inlet streams after the benchmark of [[61]]: measured flows of about 0.06 per sampling interval, unmeasured inlet properties with nominal values 1.0, 0.8, 1.2, 0.6 and 1.5 that change stepwise, drift and oscillate within ±20% of nominal, and the outlet property measured with noise; 600 samples.

make_assembly_line simulates a paced assembly line in the spirit of [[23]]: 1000 products of 24 variants pass six workstations; each variant needs a number of activities of eight types at each station, and the time spent at a station is the operator’s relative speed times the sum of the activity times, with noise. The planted changes are: activity a2 15 % slower from the 200th product, activity a5 20 % slower from the 300th, and the operator of station 2 10 % slower from the 250th.

Table C.8. Activity types of the assembly line, their nominal times and the stations where they are performed.

|  | nominal time [s] | stations |
|---|---|---|
| a1 | 12 | 1, 3, 6 |
| a2 | 20 | 1, 2, 6 |
| a3 | 8 | 1, 2, 5 |
| a4 | 30 | 2, 4 |
| a5 | 15 | 2, 3 |
| a6 | 25 | 3, 4 |
| a7 | 10 | 4, 5 |
| a8 | 18 | 5, 6 |

### C.7 Open benchmark data sets

Besides the simulated plants of this book, a handful of public datasets are widely used to compare soft sensor methods (table [C.9]). They are valuable for comparison but limited for methodology: they are short, they have no time stamps or no laboratory delays, and the true value of the target is unknown.



Table C.9: Public benchmark datasets used in soft sensor research.
|  |
|---|
| Dataset | Description | Size | Source |
|  |
|  |  |  |  |
| Debutanizer | butane content of the bottom product from 7 temperatures, flows and a pressure | 2 394 samples | [[14]]; OpenML 23516 |
| Sulphur recovery unit | H2S and SO2 in the tail gas from 5 gas and air flows | 10 081 samples | [[14]]; OpenML 23515 |
| Tennessee Eastman | simulated chemical plant with 41 measured and 12 manipulated variables, 21 faults | simulator | [[153]] |
| IndPenSim | industrial-scale penicillin fermentation simulation, 100 batches with Raman spectra | simulator | [[145]] |

The two Fortuna datasets can be loaded with pss.datasets.load_debutanizer() and pss.datasets.load_sru() when an internet connection is available; they are not redistributed with the package.

The data sets are described in [[14]], [[153]] and [[145]].
