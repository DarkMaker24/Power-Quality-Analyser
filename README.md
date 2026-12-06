# PhaseLab | AIML1 handoff

## Run the demo
Extract the complete folder. On Windows install Python 3.11+ with the Python launcher, then double-click Start-Windows.bat. First setup downloads NumPy and SciPy. On macOS/Linux use a virtual environment, then run python -m pip install -r requirements.txt and python run.py. Open http://127.0.0.1:8765. Stop with Ctrl+C.

## Three-minute evaluator walkthrough
1. Run Normal. The source is a simulated 230 V RMS, 50 Hz supply. Its peak is about 325 V. RMS is the square root of the average squared voltage.
2. Run Sag. The signal drops to 65% for 200 ms. Point to 149.5 V on the rolling RMS plot and show the corresponding event. The RMS of the entire second hides how deep the short dip was.
3. Run Harmonics. The third harmonic is at 150 Hz (8% of the fundamental) and the fifth at 250 Hz (6%). Explain that THD adds the harmonic amplitudes in quadrature: sqrt(8² + 6²) = 10%. A distorted waveform can have almost normal RMS.
4. Run Mixed to show all three voltage events. Change the waveform time window to inspect individual cycles. Export the record as JSON.
5. Import example_adc.csv with zero count 512, gain 0.8 V/count and maximum 1023. Expect about 230.11 V. This file simulates quantization and rounded Arduino-style timestamps.

## CSE handoff and calibration
Provide a CSV with one sample per row, headers time_us,adc (raw counts) or time_us,voltage_v (instantaneous input-referred volts). Capture sample timestamps on the board. Split at clock rollover or restart. Confirm board-specific ADC range and a sampling rate your acquisition and serial transport actually sustain. Buffer samples if text transmission cannot keep up. Input bandwidth and the hardware anti-alias filter limit the credible harmonic range.

Use your lab's supervised isolated measurement setup. For an ADC channel, record the mean ADC count at zero signal. For a stable reference sine of known RMS in the sensor's linear range, calculate gain = reference RMS / sqrt(mean((adc - zero_count)^2)). Enter the measured values in the import panel. Cross-check using another amplitude, recording the reference, displayed RMS and percentage error. Repeat at multiple frequencies if harmonic accuracy matters. Example calibration is specific to the synthetic file.

## Processing choices and limitations
The engine rejects non-finite values, reversed or repeated timestamps, ADC rails and timing steps differing by more than 25% from the median. It interpolates accepted small timing variations onto a uniform grid. Spikes are retained because they may represent physical events. A calibrated instantaneous-voltage column bypasses ADC calibration and rail checks.

A Hann-windowed FFT locates the strongest component near the nominal frequency. A continuous-frequency search refines the estimate. Windowed projections measure harmonic RMS at integer multiples of that frequency up to H40 or 48% of the sampling rate. THD is 100 times the root-sum-square of measured higher harmonics divided by the fundamental. Frequency and THD are suppressed below the fundamental measurement floor of 10% nominal. Crest factor is peak absolute voltage divided by full-record RMS. A stationary segment gives the most interpretable THD. Abrupt changes spread energy in the spectrum.

One-cycle RMS advances every half-cycle. Below 10% nominal is interruption, 10% to below 90% is sag, above 110% is swell. Adjacent updates with the same label form a detection interval. Start time marks the start of the first flagged half-cycle update interval. A step into or out of an interruption can create short flanking sag labels. Times have half-cycle resolution and are estimates. Threshold chatter is possible. These are prototype rules. Formal compliance, phase synchronization, calibrated analog bandwidth and instrument uncertainty require separate validation.

## AIML2 integration
Import the same engine into Streamlit to keep the numbers consistent:
```python
from engine import read_capture, analyze
samples = read_capture(uploaded_file.getvalue().decode("utf-8-sig"), offset, gain, adc_max)
result = analyze(*samples, nominal=230, base=50)
```
Use rms_v, frequency_hz, thd_pct, crest_factor and harmonics_v as candidate features. harmonics_v[0] is H1 in volts RMS. events carries type, start_s, end_s and extreme_v. waveform is a decimated display preview, trend contains all RMS updates. Reuse the raw capture for training. Split training and validation by independent acquisition session. Exported event labels are rule outputs. Keep independently annotated events for judging model performance.

## Verification
Run python verify.py. Eight checks cover RMS/frequency, known harmonic injection, three event classes, off-nominal 60 Hz operation, full outage, quantized ADC calibration, dropped samples and clipping.

Measurement background: Fluke 434/435 User Manual, Chapter 9, Dips & Swells (https://assets.fluke.com/manuals/434_435_umeng0000.pdf).

## Waveform Studio and the trained classifier
The bundled 96-tree multi-output Extra Trees classifier reads 14 features from each capture. They describe normalized RMS levels, duration and occupancy of threshold crossings, RMS variability, THD, and individual harmonic ratios. Each record can carry any combination of sag, swell, interruption and harmonic distortion. A score of 0.5 or above activates a label. Scores are averages of leaf class proportions and have not been calibrated as probabilities. A no-label output means no trained disturbance was flagged. Event timestamps come from the rolling RMS detector. The model predicts for the whole capture.

Select Interruption to see how a brief partial-voltage RMS window can produce flanking sag events while the model predicts one interruption type. Click an event name to focus the scope on that time interval. Select Mixed for all four model labels. The JSON export includes the model output, scores and differences from RMS event labels. For Streamlit, call classifier.predict(result) after engine.analyze.

The training generator covers all 16 label combinations, 50/60 Hz, four voltage references, four sampling rates, varying phase, noise and event timings. The held-out run uses an independent seed, higher noise and allows shorter events. Of 240 held-out synthetic captures, 239 had the exact label set. One sag was missed. Per-class precision and recall appear in evaluation.json. Training and testing share the simulator family. Hardware noise, clipping, sensor bandwidth, aliasing, very short disturbances and unfamiliar waveforms can change performance. Scores assume a roughly one-second capture like the training set. The generator defines the harmonic class using injected harmonics; it does not encode a regulatory limit.

The pre-trained forest ships in forest.json.gz, and inference only requires the existing NumPy and SciPy dependencies. To reproduce training, install scikit-learn==1.8.0 in a compatible Python environment and run python train.py from this directory. This regenerates the forest and the evaluation metrics and checks exported predictions against scikit-learn. For hardware validation, have the team independently label repeated lab captures and reserve entire acquisition sessions for evaluation.
