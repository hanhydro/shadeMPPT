# Model parameters

The table gives the basis for the device parameters and sensitivity ranges used in the study. Cases C019 and C020 cite this file for the sensor, bypass-diode and thermal assumptions.

| Parameter | Value and source |
|---|---|
| Shaded irradiance | 100 W/m² and the 70–150 W/m² sensitivity range are illustrative inputs. No direct cell-irradiance measurement for the modeled obstructions established a general hard-shadow value. |
| Reverse-cell resistance | 40–120 Ω, 80 Ω baseline and 12 Ω more-conductive case are adopted sensitivity values. The 12 Ω case is not a production rejection threshold. Bishop (1988) supplies the reverse-characteristic model, not modern-cell leakage measurements. |
| Reverse breakdown | −22 V is a selected PERC case. IEA PVPS T13-30:2025, §2.4.1 (PDF p.24), supplies technology-dependent context, not a measurement of the specific simulated cells. |
| VSB2045 | Manufacturer document 89391, revision 6 July 2012, p.2: typical forward voltage 0.46 V at 10 A/25 °C and 0.35 V at 125 °C, under the specified pulsed test. [Manufacturer PDF, distributor mirror](https://www.mouser.com/datasheet/2/427/vsb2045-98485.pdf). |
| SBR10U45SP5 | Manufacturer explicitly calls it a super barrier rectifier. DS31371 Rev.12-2, January 2024: typical 0.42/0.38 V at 10 A and 25/125 °C. [Primary datasheet](https://www.diodes.com/datasheet/download/SBR10U45SP5.pdf). |
| SM74611 | TI SNVS903B, revised May 2016, gives average 26 mV at 8 A/25 °C. Division gives effective 3.25 mΩ. The adopted 3 mΩ and +1%/K law are approximations, not a specified transistor resistance and temperature law. [Primary datasheet](https://www.ti.com/lit/ds/symlink/sm74611.pdf). |
| Thermal path | 20–25 K/W and 10–30 K/W sensitivity describe a selected effective junction-to-box-interior path. Package junction-to-ambient and junction-to-lead specifications do not validate an assembled junction box. |
| Random noise | Selected baseline 7.5 mA per 1 ms, normalized by 15 A; sensitivity 0.003–0.2%, extended to 1%. Sensor specifications provide scale, not a fitted converter-noise distribution. |
| HLSR 10-P | LEM HLSR-P v13, 12 Nov 2025, p.4: 28 µV/√Hz divided by 80 mV/A = 350 µA/√Hz at 25 °C and 5 V supply; density band 100 Hz–100 kHz. White-noise 1 ms estimate 7.83 mA, 0.0522% of 15 A. [Primary datasheet](https://www.lem.com/sites/default/files/products_datasheets/hlsr-p_series.pdf). |
| CKSR 15-NP | LEM CKSR series v14, 27 December 2022, p.6 lists input-referred 20 µA/√Hz with 1 kΩ load over 100 Hz–100 kHz. White-noise 1 ms estimate 0.447 mA, 0.00298% of 15 A. [Primary datasheet](https://www.lem.com/sites/default/files/products_datasheets/cksr_xx-np_v14.pdf). |
| ACS724 | Allegro ACS724-DS Rev.25, 31 March 2026: input-referred 150 µA/√Hz, 25 °C, 1 nF load. White-noise 1 ms estimate 3.35 mA, 0.0224% of 15 A. [Primary datasheet](https://www.allegromicro.com/~/media/files/datasheets/acs724-datasheet.pdf). |
| Noise conversion | A one-sided white amplitude density is divided by sqrt(2 × window duration). Treating the specified density as white over the averaging bandwidth is an approximation. It excludes low-frequency drift, switching interference and acquisition noise; density and systematic errors are not interchangeable. |
| Offset and gain | The 25/45/75 mA and 1%/3% cases are selected systematic-error inputs. No claim is made that these are a measured distribution for the modeled converter. |
| Thermal drift | Herteleer et al. (2023), DOI 10.1016/j.solener.2023.111889, supports minute-scale thermal response. The particular illumination, wind and temperature drift histories in C020/C058 are calculated scenarios, not all measured rates. |
| Shadow motion | 3–20 min is a geometric estimate using 0.16–0.21 m cells, 3–10 m distances and projected apparent solar motion. Oblique geometry changes the component normal to an edge. SI S2 gives the construction. |
| Voltage-change rate | 10 rated open-circuit voltages/s for checks and 1/s annually are selected trajectories. Huawei's diagnostic scan below 1 s supplies timescale context, not a constant-rate outward-and-return specification. |
| Plant minimum DC voltage | PVDAQ 9069 metadata reports 545 V; it provides no inverter manufacturer/model. The 449 V line is the study's two-thirds-of-673 V estimate for one of three groups bypassed in every module. |
| M215 | Rev.03 document 142-00010: tracking 22–36 V; operating 16–36 V. It is undated. The field inventory family label does not identify every regional variant. |
| M215-IG | Enphase datasheet dated 25 Jan 2017: tracking 27–39 V, operating 16–48 V. These are different ranges. |
| M250 | Enphase datasheet dated 18 Apr 2016: tracking begins at 27 V and operation at 16 V; upper limits differ for 60-cell and 72-cell variants. |
| Scan intervals | SMA supports the usual six-minute setting. Solis describes a thirty-minute setting with multi-peak scanning off by default. Reported losses attach to this study's modeled scan trajectories. |
