"""
generate_dataset.py  -  Stage 1 of the Power Quality Analyzer project

Generates a synthetic ten-minute recording that imitates the output of a
12-bit external analogue-to-digital converter (MCP3208, assumed 5 V reference).

Outputs (inside the output folder):
    raw_recording.txt      6,000,000 integers, one per line (NO cleaning applied)
    event_labels.csv       ground-truth events (separate from the raw data)
    sensor_glitches.csv    ground truth for injected sensor faults (for Stage 2 testing)
    event_summary.csv      event counts and durations per disturbance type
    generation_settings.txt  every setting used, including the random seed

IMPORTANT: this is a SIMULATION. It is not a validated electrical model and
its numbers are not hardware measurements.

How the timeline is organised
-----------------------------
The ten minutes are split into 100 "slots" of 6 seconds each. Each slot gets
one scenario (normal, one disturbance, or a combination). Every event stays
inside its own slot, with a 0.3 second margin. Consequences:
  * voltage sag / swell / interruption can never overlap each other,
  * disturbances of different kinds CAN overlap (combination scenarios),
  * phase is always computed from the global sample index, so the 50 Hz wave
    is continuous across slot boundaries.
Limitation: the slot grid makes the schedule more regular than real life.

Usage:
    python generate_dataset.py
    python generate_dataset.py --seed 7 --output recording_seed7
"""

import argparse
import csv
import os

import numpy as np

# ----------------------------------------------------------------------
# Settings (all assumptions are collected here)
# ----------------------------------------------------------------------
SAMPLING_RATE_HZ = 10_000
DURATION_SECONDS = 600
TOTAL_SAMPLES = SAMPLING_RATE_HZ * DURATION_SECONDS      # 6,000,000
FUNDAMENTAL_HZ = 50
SAMPLES_PER_CYCLE = SAMPLING_RATE_HZ // FUNDAMENTAL_HZ   # 200 (exact)
SAMPLES_PER_HALF_CYCLE = SAMPLES_PER_CYCLE // 2          # 100

ADC_MAXIMUM_COUNT = 4095          # 12-bit converter
ADC_MIDPOINT_COUNT = 2048
NOMINAL_PEAK_COUNTS = 1000        # normal waveform peak, leaves headroom for swells and spikes
NOISE_STANDARD_DEVIATION = 3.0    # counts
BASELINE_OFFSET_RANGE = (5, 15)   # counts, one fixed value per recording
NUMBER_OF_GLITCHES = 12           # abnormal single-sample sensor readings

SLOT_SECONDS = 6
SLOT_SAMPLES = SLOT_SECONDS * SAMPLING_RATE_HZ           # 60,000
NUMBER_OF_SLOTS = TOTAL_SAMPLES // SLOT_SAMPLES          # 100
SLOT_MARGIN_SAMPLES = 3000                               # 0.3 seconds

# Scenario probabilities (must add up to 1.0)
SCENARIOS = [
    ("normal", 0.25),
    ("sag", 0.08),
    ("swell", 0.08),
    ("interruption", 0.08),
    ("harmonic_3", 0.07),
    ("harmonic_5", 0.07),
    ("flicker", 0.07),
    ("spike", 0.07),
    ("oscillatory_transient", 0.07),
    ("notch", 0.06),
    ("combination", 0.10),
]

AMPLITUDE_KINDS = ["sag", "swell", "interruption_partial"]
EXTRA_KINDS = ["harmonic_3", "harmonic_5", "flicker", "spike",
               "oscillatory_transient", "notch"]


# ----------------------------------------------------------------------
# Step 1: describe one event (type, length, severity, physical parameters)
# ----------------------------------------------------------------------
def make_event(kind, random_generator, duration=None):
    """Create an event dictionary. Start/end are filled in later by the planner.

    'duration' (in samples) is used only by variable-length kinds
    (sag, swell, interruption, harmonics, flicker). Fixed-length kinds
    (spike, oscillatory transient, notch) work out their own length.
    """
    event = {"type": kind, "parameters": {}, "details": ""}

    if kind == "sag":
        remaining = random_generator.uniform(0.4, 0.9)       # fraction of normal voltage
        event["length"] = duration or int(random_generator.integers(1000, 20001))
        event["parameters"]["scale"] = remaining
        event["severity"] = round((1 - remaining) * 100, 1)
        event["severity_unit"] = "percent voltage drop"

    elif kind == "swell":
        remaining = random_generator.uniform(1.1, 1.4)
        event["length"] = duration or int(random_generator.integers(1000, 20001))
        event["parameters"]["scale"] = remaining
        event["severity"] = round((remaining - 1) * 100, 1)
        event["severity_unit"] = "percent voltage rise"

    elif kind in ("interruption", "interruption_partial"):
        # "interruption" = complete (below 2 percent left),
        # "interruption_partial" = between 2 and 10 percent left.
        if kind == "interruption":
            remaining = random_generator.uniform(0.0, 0.02)
        else:
            remaining = random_generator.uniform(0.02, 0.10)
        event["type"] = "interruption_complete" if kind == "interruption" else "interruption_partial"
        event["length"] = duration or int(random_generator.integers(500, 10001))
        event["parameters"]["scale"] = remaining
        event["severity"] = round((1 - remaining) * 100, 1)
        event["severity_unit"] = "percent voltage drop"

    elif kind in ("harmonic_3", "harmonic_5"):
        amplitude = random_generator.uniform(0.03, 0.15)     # fraction of fundamental
        event["length"] = duration or int(random_generator.integers(15000, 40001))
        event["parameters"]["order"] = 3 if kind == "harmonic_3" else 5
        event["parameters"]["amplitude"] = amplitude
        event["parameters"]["phase"] = random_generator.uniform(0, 2 * np.pi)
        event["severity"] = round(amplitude * 100, 1)
        event["severity_unit"] = "percent of fundamental"

    elif kind == "flicker":
        depth = random_generator.uniform(0.02, 0.08)
        frequency = random_generator.uniform(5, 10)
        event["length"] = duration or int(random_generator.integers(20000, 40001))
        event["parameters"]["depth"] = depth
        event["parameters"]["frequency"] = frequency
        event["severity"] = round(depth * 100, 1)
        event["severity_unit"] = "percent amplitude modulation"
        event["details"] = f"modulation_hz={frequency:.1f}"

    elif kind == "spike":
        width = int(random_generator.integers(1, 4))          # 1 to 3 samples
        magnitude = random_generator.uniform(0.3, 0.9) * random_generator.choice([-1, 1])
        event["length"] = width
        event["parameters"]["magnitude"] = magnitude
        event["severity"] = round(abs(magnitude) * 100, 1)
        event["severity_unit"] = "percent of nominal peak"
        event["details"] = f"width_samples={width}"

    elif kind == "oscillatory_transient":
        frequency = random_generator.uniform(500, 2000)       # well below the 5000 Hz limit
        decay_time = random_generator.uniform(0.003, 0.008)   # seconds
        amplitude = random_generator.uniform(0.2, 0.6)
        event["length"] = int(5 * decay_time * SAMPLING_RATE_HZ)
        event["parameters"]["frequency"] = frequency
        event["parameters"]["decay_time"] = decay_time
        event["parameters"]["amplitude"] = amplitude
        event["severity"] = round(amplitude * 100, 1)
        event["severity_unit"] = "percent of nominal peak"
        event["details"] = f"ring_hz={frequency:.0f};decay_s={decay_time:.4f}"

    elif kind == "notch":
        cycles = int(random_generator.integers(5, 16))
        width = int(random_generator.integers(3, 7))          # samples
        offset = int(random_generator.integers(15, 76))       # sample position within each half cycle
        depth = random_generator.uniform(0.5, 0.9)
        event["length"] = cycles * SAMPLES_PER_CYCLE
        event["parameters"]["width"] = width
        event["parameters"]["offset"] = offset
        event["parameters"]["depth"] = depth
        event["severity"] = round(depth * 100, 1)
        event["severity_unit"] = "percent voltage reduction inside notch"
        event["details"] = f"notch_width_samples={width};cycles={cycles}"

    else:
        raise ValueError(f"Unknown event kind: {kind}")

    return event


def place_event(event, start):
    event["start"] = int(start)
    event["end"] = int(start + event["length"])      # end is EXCLUSIVE


# ----------------------------------------------------------------------
# Step 2: plan the whole recording (no waveform yet)
# ----------------------------------------------------------------------
def plan_events(random_generator):
    """Return a list of events covering the whole recording."""
    names = [name for name, _ in SCENARIOS]
    probabilities = [probability for _, probability in SCENARIOS]
    events = []

    for slot_index in range(NUMBER_OF_SLOTS):
        slot_start = slot_index * SLOT_SAMPLES
        scenario = str(random_generator.choice(names, p=probabilities))
        group_id = slot_index + 1
        group_events = []

        def random_start_in_slot(length):
            low = slot_start + SLOT_MARGIN_SAMPLES
            high = slot_start + SLOT_SAMPLES - SLOT_MARGIN_SAMPLES - length
            return random_generator.integers(low, high + 1)

        if scenario == "normal":
            pass

        elif scenario in ("sag", "swell", "interruption", "harmonic_3", "harmonic_5",
                          "flicker", "notch"):
            event = make_event(scenario, random_generator)
            place_event(event, random_start_in_slot(event["length"]))
            group_events.append(event)

        elif scenario in ("spike", "oscillatory_transient"):
            how_many = int(random_generator.integers(1, 5 if scenario == "spike" else 3))
            for _ in range(how_many):
                event = make_event(scenario, random_generator)
                place_event(event, random_start_in_slot(event["length"]))
                group_events.append(event)

        elif scenario == "combination":
            # One amplitude event, plus one or two other disturbances inside it.
            base_kind = str(random_generator.choice(AMPLITUDE_KINDS))
            base_length = int(random_generator.integers(6000, 20001))
            base = make_event(base_kind, random_generator, duration=base_length)
            place_event(base, random_start_in_slot(base["length"]))
            group_events.append(base)

            extra_kinds = random_generator.choice(EXTRA_KINDS,
                                                  size=int(random_generator.integers(1, 3)),
                                                  replace=False)
            for kind in extra_kinds:
                length_hint = int(random_generator.integers(base_length // 2, base_length + 1))
                extra = make_event(str(kind), random_generator, duration=length_hint)
                # keep the extra event fully inside the base event
                latest_start = base["end"] - extra["length"]
                place_event(extra, random_generator.integers(base["start"], latest_start + 1))
                group_events.append(extra)

        is_combination = len(group_events) > 1 and scenario == "combination"
        for event in group_events:
            event["group_id"] = group_id
            event["is_combination"] = int(is_combination)
        events.extend(group_events)

    events.sort(key=lambda event: event["start"])
    for number, event in enumerate(events, start=1):
        event["event_id"] = f"E{number:04d}"
    return events


def plan_glitches(random_generator):
    """Abnormal single-sample sensor readings (faults, NOT electrical disturbances)."""
    positions = np.sort(random_generator.integers(0, TOTAL_SAMPLES, NUMBER_OF_GLITCHES))
    glitches = {}
    for position in positions:
        size = random_generator.uniform(600, 1200) * random_generator.choice([-1, 1])
        glitches[int(position)] = float(size)
    return glitches


# ----------------------------------------------------------------------
# Step 3: render one slot of samples
# ----------------------------------------------------------------------
def slow_baseline_drift(time_seconds, drift_phases):
    """Slow wander in counts. Built from low-frequency sine waves of the global
    time, so it stays continuous across slots."""
    return (8.0 * np.sin(2 * np.pi * 0.013 * time_seconds + drift_phases[0])
            + 5.0 * np.sin(2 * np.pi * 0.031 * time_seconds + drift_phases[1]))


def render_slot(slot_index, slot_events, glitches, baseline_offset, drift_phases,
                random_generator):
    """Return (integer counts for this slot, number of clipped samples)."""
    slot_start = slot_index * SLOT_SAMPLES
    sample_index = np.arange(slot_start, slot_start + SLOT_SAMPLES)   # GLOBAL index
    time_seconds = sample_index / SAMPLING_RATE_HZ

    wave = np.sin(2 * np.pi * FUNDAMENTAL_HZ * time_seconds)    # fundamental, per-unit
    modulation = np.ones(SLOT_SAMPLES)                           # flicker
    envelope = np.ones(SLOT_SAMPLES)                             # sag / swell / interruption

    # Pass 1: events that change the wave before notching and transients
    for event in slot_events:
        low = event["start"] - slot_start
        high = event["end"] - slot_start
        parameters = event["parameters"]
        kind = event["type"]

        if kind in ("sag", "swell", "interruption_complete", "interruption_partial"):
            envelope[low:high] = parameters["scale"]
        elif kind in ("harmonic_3", "harmonic_5"):
            wave[low:high] += parameters["amplitude"] * np.sin(
                2 * np.pi * parameters["order"] * FUNDAMENTAL_HZ * time_seconds[low:high]
                + parameters["phase"])
        elif kind == "flicker":
            modulation[low:high] += parameters["depth"] * np.sin(
                2 * np.pi * parameters["frequency"] * time_seconds[low:high])

    signal = wave * modulation * envelope

    # Pass 2: notches (same position inside every half cycle) and transients
    for event in slot_events:
        low = event["start"] - slot_start
        high = event["end"] - slot_start
        parameters = event["parameters"]
        kind = event["type"]

        if kind == "notch":
            position_in_half_cycle = sample_index[low:high] % SAMPLES_PER_HALF_CYCLE
            inside_notch = ((position_in_half_cycle >= parameters["offset"]) &
                            (position_in_half_cycle < parameters["offset"] + parameters["width"]))
            window = signal[low:high]
            window[inside_notch] *= (1 - parameters["depth"])
        elif kind == "spike":
            signal[low:high] += parameters["magnitude"]
        elif kind == "oscillatory_transient":
            time_since_start = time_seconds[low:high] - time_seconds[low]
            signal[low:high] += (parameters["amplitude"]
                                 * np.exp(-time_since_start / parameters["decay_time"])
                                 * np.sin(2 * np.pi * parameters["frequency"] * time_since_start))

    # Sensor model: scale to counts, add offset, drift and noise
    counts = (ADC_MIDPOINT_COUNT + baseline_offset
              + NOMINAL_PEAK_COUNTS * signal
              + slow_baseline_drift(time_seconds, drift_phases)
              + random_generator.normal(0, NOISE_STANDARD_DEVIATION, SLOT_SAMPLES))

    # Abnormal single-sample sensor readings
    for position, size in glitches.items():
        if slot_start <= position < slot_start + SLOT_SAMPLES:
            counts[position - slot_start] += size

    # Quantization (round to whole counts) and clipping to the converter range
    counts = np.rint(counts)
    clipped = int(np.sum((counts < 0) | (counts > ADC_MAXIMUM_COUNT)))
    counts = np.clip(counts, 0, ADC_MAXIMUM_COUNT).astype(np.int32)
    return counts, clipped


# ----------------------------------------------------------------------
# Step 4: save files and summary
# ----------------------------------------------------------------------
def save_labels(events, path):
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["event_id", "group_id", "is_combination", "disturbance_type",
                         "start_sample", "end_sample_exclusive", "start_time_s",
                         "end_time_s", "duration_s", "severity", "severity_unit", "details"])
        for event in events:
            start_time = event["start"] / SAMPLING_RATE_HZ
            end_time = event["end"] / SAMPLING_RATE_HZ
            writer.writerow([event["event_id"], event["group_id"], event["is_combination"],
                             event["type"], event["start"], event["end"],
                             f"{start_time:.4f}", f"{end_time:.4f}",
                             f"{end_time - start_time:.4f}", event["severity"],
                             event["severity_unit"], event["details"]])


def save_summary(events, path):
    """Count events and durations per type, and the time with no event at all."""
    covered = np.zeros(TOTAL_SAMPLES, dtype=bool)
    per_type = {}
    for event in events:
        covered[event["start"]:event["end"]] = True
        record = per_type.setdefault(event["type"], [0, 0])
        record[0] += 1
        record[1] += event["length"]

    lines = [["disturbance_type", "event_count", "total_seconds", "average_seconds"]]
    for kind in sorted(per_type):
        count, samples = per_type[kind]
        lines.append([kind, count, f"{samples / SAMPLING_RATE_HZ:.3f}",
                      f"{samples / SAMPLING_RATE_HZ / count:.4f}"])
    normal_seconds = np.sum(~covered) / SAMPLING_RATE_HZ
    lines.append(["no_labelled_event", "", f"{normal_seconds:.3f}", ""])

    with open(path, "w", newline="") as file:
        csv.writer(file).writerows(lines)
    return lines


def verify_files(raw_path):
    """Re-read the saved file and check it. Uses pandas only here."""
    import pandas as pd
    values = pd.read_csv(raw_path, header=None)[0].to_numpy()
    print("\n--- Verification of saved raw file ---")
    print(f"Lines read            : {len(values):,} (expected {TOTAL_SAMPLES:,})")
    print(f"Minimum / maximum     : {values.min()} / {values.max()} (allowed 0 to {ADC_MAXIMUM_COUNT})")
    print(f"Mean                  : {values.mean():.1f} (midpoint is {ADC_MIDPOINT_COUNT})")
    print(f"Samples at 0 or {ADC_MAXIMUM_COUNT}   : {int(np.sum((values == 0) | (values == ADC_MAXIMUM_COUNT)))}")
    assert len(values) == TOTAL_SAMPLES, "Sample count is wrong!"
    assert values.min() >= 0 and values.max() <= ADC_MAXIMUM_COUNT, "Value outside converter range!"
    print("Sample count and range checks passed.")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42, help="random seed (use a different one per recording)")
    parser.add_argument("--output", default="power_quality_dataset", help="output folder")
    arguments = parser.parse_args()

    os.makedirs(arguments.output, exist_ok=True)
    random_generator = np.random.default_rng(arguments.seed)

    events = plan_events(random_generator)
    glitches = plan_glitches(random_generator)
    baseline_offset = float(random_generator.integers(*BASELINE_OFFSET_RANGE))
    drift_phases = random_generator.uniform(0, 2 * np.pi, 2)

    events_by_slot = {slot: [] for slot in range(NUMBER_OF_SLOTS)}
    for event in events:
        events_by_slot[event["start"] // SLOT_SAMPLES].append(event)
        assert event["end"] <= (event["start"] // SLOT_SAMPLES + 1) * SLOT_SAMPLES, "event crosses slot"

    raw_path = os.path.join(arguments.output, "raw_recording.txt")
    total_clipped = 0
    with open(raw_path, "w") as raw_file:
        for slot_index in range(NUMBER_OF_SLOTS):
            counts, clipped = render_slot(slot_index, events_by_slot[slot_index], glitches,
                                          baseline_offset, drift_phases, random_generator)
            np.savetxt(raw_file, counts, fmt="%d")
            total_clipped += clipped

    save_labels(events, os.path.join(arguments.output, "event_labels.csv"))

    with open(os.path.join(arguments.output, "sensor_glitches.csv"), "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["sample_index", "added_counts_before_clipping"])
        for position, size in glitches.items():
            writer.writerow([position, f"{size:.0f}"])

    summary = save_summary(events, os.path.join(arguments.output, "event_summary.csv"))

    with open(os.path.join(arguments.output, "generation_settings.txt"), "w") as file:
        file.write(f"seed={arguments.seed}\nsampling_rate_hz={SAMPLING_RATE_HZ}\n"
                   f"total_samples={TOTAL_SAMPLES}\nnominal_peak_counts={NOMINAL_PEAK_COUNTS}\n"
                   f"noise_standard_deviation_counts={NOISE_STANDARD_DEVIATION}\n"
                   f"baseline_offset_counts={baseline_offset}\n"
                   f"clipped_samples={total_clipped}\n")

    print("Event summary:")
    for row in summary:
        print("  " + " | ".join(str(item) for item in row))
    print(f"\nTotal labelled events : {len(events)}")
    print(f"Injected sensor glitches: {len(glitches)}")
    print(f"Samples clipped by the converter limits: {total_clipped}")
    verify_files(raw_path)


if __name__ == "__main__":
    main()
