# Data generation prompt

The dataset is produced by a Python script written with an AI assistant from the prompt below, not typed out row by row by a model. The assistant's interpretation of the prompt is [data_generation_spec.md](data_generation_spec.md).

**Tool:** Claude Code (Claude Sonnet 5.5). **Status:** prompt used for the specification. Later prompts that change the generator are added at the end.

## Prompt: data generation sections of the project brief

> Before writing the full generator, review the original assignment and the sample dataset. Prepare a detailed synthetic data generation specification covering: sensor relationships, mathematical formulas, healthy operating ranges, daily and seasonal patterns, fault simulation, degradation speed and severity, random variation and measurement noise, non-fault disturbances, post-maintenance recovery, data quality corruption. Clearly distinguish verified physical relationships from chosen simulation assumptions. Do not present invented manufacturer specifications as factual HVAC engineering limits.
>
> Dataset configuration: start date January 1, 2026; end date June 30, 2026, inclusive; frequency 15 minutes; expected observations before corruptions 17,376; main data generation seed 42; model seed 42; independent stress-test seed 100; proposed separate fault episodes 8; actual fault-labelled observations approximately 1–5%. Assess whether six months provides enough independent events for a chronological train-validation-test split with a 14-day future label horizon. If not, explain the limitation and propose extending the dataset before proceeding. Use NumPy's random generator correctly. Do not repeatedly reset the same seed inside every simulation function.
>
> Required raw columns: Timestamp, Outdoor_Temp_C, Indoor_Temp_C, Humidity_%, Chiller_Load_%, Supply_Air_Temp_C, Return_Air_Temp_C, Power_kW, COP, Vibration_mm_s, Fault.
>
> Use the original sample rows as the starting reference. If they are preserved exactly, document that the first fault has insufficient preceding history and cannot be fairly evaluated for early detection.
>
> Simulate five operating scenarios: (1) normal operation with correlated healthy readings, daily weather cycles, seasonal variations, cooling demand, load variation, power, efficiency and normal vibration; (2) mechanical degradation with increasing vibration, changing vibration variability, changes in power and declining efficiency; (3) heat transfer degradation with declining efficiency, abnormal power relative to conditions and reduced cooling performance; (4) cooling performance degradation with changes in supply temperature, indoor temperature, cooling demand and temperature differentials; (5) temporary abnormalities without faults: heatwaves, vibration spikes, high occupancy, sudden cooling demand, sensor disturbances and temporary efficiency changes.
>
> Create a continuous time series representing the same simulated equipment. Do not independently generate unrelated scenario datasets and concatenate them. Implement separate scenario functions within a single pipeline. Vary degradation duration, intensity, sensor effects, fault duration and recovery duration across episodes. Use a hidden degradation variable, not exposed to the learning models. Avoid overly deterministic relationships where a single threshold identifies every future fault. Include overlap between healthy and degraded readings, realistic noise, temporary recoveries and challenging non-fault behaviour. Generate a separate metadata file with fault event IDs, types, onset dates, degradation periods, recovery periods and scenario classifications, kept separate from prediction features.
>
> Data quality issues, in controlled numbers: missing values, duplicate timestamps, timestamp gaps, sensor noise, physically invalid measurements, sensor freezing, statistical outliers. Record them in a separate log. Do not manufacture unrealistically severe corruption.

## Changes approved after the brief

> D1: Use 18 months of continuous synthetic data with approximately 14 independent fault episodes and 15-minute sensor readings. Ensure sufficient healthy operating periods, realistic degradation, recovery periods, and adequate fault event coverage across chronological training, validation and testing partitions.
>
> D2: Use the sample readings as calibration rather than copying them exactly. Document the reason and maintain realistic degradation over days or weeks.

These replace the six-month period, the 17,376 rows and the 8 episodes above.

## Requirements added before generation (2026-12-20)

> Confirm: formulas distinguish physical relationships from assumptions; demand, capacity, delivered cooling, COP and power stay consistent; load behaviour when demand exceeds capacity is defined; faults vary in duration, severity, affected sensors and recovery; temporary non-fault abnormalities overlap genuine degradation; progression differs between episodes; no single sensor threshold identifies all upcoming faults; onsets and split boundaries support 14-day prediction and lead-time evaluation; report actual positive prevalence; keep hidden metadata out of model input; fault durations and 1 to 5% prevalence are reasonable; the test period is not explored. Implement the generator with seed 42 and produce one continuous CSV with all five scenarios, an immutable raw file, configuration, fault metadata and corruption log.


## Corrective requirements after the first G2 review (2026-12-20)

> Approve regenerating the dataset with temporary efficiency and capacity dips occurring in fault-free periods, including periods outside the 14-day future-fault window. Vary their intensity, duration, affected sensors and recovery patterns. Preserve the current raw dataset as a previous version. Do not overwrite it. Record all generation changes and create a reproducible updated dataset.

On cooling separability the review asked for realistic variations only where justified:

> Do not deliberately make the dataset harder by introducing unreasonable physical behaviour.

The assistant added supply set-point changes in response. These produced data version v2 (specification section 16).
