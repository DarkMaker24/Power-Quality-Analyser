"""Single-channel, offline power quality measurements."""
import csv
import io
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import windows


def demo(mode):
    t = np.arange(4800) / 4800
    angle = 2*np.pi*50*t
    amplitude = np.ones(len(t))
    for name, scale, start, end in [
        ("Sag", .65, .2, .4), ("Swell", 1.22, .48, .64),
        ("Interruption", .04, .76, .88)]:
        if mode in (name, "Mixed"):
            amplitude[(t >= start) & (t < end)] = scale
    wave = np.sin(angle)
    if mode in ("Harmonics", "Mixed"):
        wave += .08*np.sin(3*angle) + .06*np.sin(5*angle)
    return t, 230*np.sqrt(2)*amplitude*wave


def read_capture(raw, offset, gain, adc_max):
    rows = csv.DictReader(io.StringIO(raw.lstrip('\ufeff')))
    fields = rows.fieldnames or []
    if 'time_us' not in fields or sum(k in fields for k in ('adc','voltage_v')) != 1:
        raise ValueError("Use time_us and exactly one of adc or voltage_v.")
    adc = 'adc' in fields
    pairs = np.array([(float(r['time_us']), float(r['adc' if adc else 'voltage_v'])) for r in rows])
    if len(pairs)<32 or not np.isfinite(pairs).all():
        raise ValueError("Capture needs at least 32 finite sample pairs.")
    t, y = pairs.T
    if adc:
        if not (np.isfinite([offset,gain,adc_max]).all() and gain>0 and adc_max>0 and 0<=offset<=adc_max):
            raise ValueError("Check ADC calibration settings.")
        if np.any((y<=0)|(y>=adc_max)):
            raise ValueError("ADC rail reached. Check capture range before analysis.")
        y = (y-offset)*gain
    return (t-t[0])/1e6, y


def analyze(t, y, nominal=230, base=50):
    t, y = np.asarray(t,dtype=float), np.asarray(y,dtype=float)
    if t.ndim!=1 or t.shape!=y.shape or len(t)<32 or not np.isfinite(t).all() or not np.isfinite(y).all():
        raise ValueError("Invalid sample arrays.")
    if not (np.isfinite(nominal) and nominal>0 and base in (50,60)):
        raise ValueError("Choose positive nominal voltage and 50 or 60 Hz.")
    dt=np.diff(t)
    step=np.median(dt)
    if step<=0 or np.any(dt<=0) or np.max(abs(dt-step))>0.25*step:
        raise ValueError("Missing samples, excessive jitter or non-increasing timestamps. Reacquire this segment.")
    t=t-t[0]
    rate=(len(t)-1)/t[-1]
    if t[-1]<.19 or rate<8*base:
        raise ValueError("Record at least 0.2 s and use at least 8 samples per cycle.")
    uniform=np.linspace(0,t[-1],len(t))
    y=np.interp(uniform,t,y)
    t=uniform
    rms=lambda x: float(np.sqrt(np.mean(x*x)))
    # A tapered, zero-padded FFT locates the fundamental near the configured supply.
    n=len(y)
    taper=windows.hann(n,sym=False)
    tapered=(y-y.mean())*taper
    freq=np.fft.rfftfreq(4*n,1/rate)
    magnitudes=abs(np.fft.rfft(tapered,4*n))
    band=np.flatnonzero((freq>=base*.9)&(freq<=base*1.1))
    peak=freq[band[np.argmax(magnitudes[band])]]
    width=rate/(4*n)
    def amplitude(f):
        return 2*abs(np.dot(tapered,np.exp(-2j*np.pi*f*t)))/taper.sum()
    f=float(minimize_scalar(lambda x:-amplitude(x),bounds=(peak-width,peak+width),method='bounded').x)
    locked=amplitude(f)/np.sqrt(2)>.1*nominal
    cycle=rate/(f if locked else base)
    harmonics=[]
    if locked:
        for order in range(1, min(40,int(.48*rate/f))+1):
            harmonics.append(amplitude(order*f)/np.sqrt(2))
    thd=100*np.linalg.norm(harmonics[1:])/harmonics[0] if len(harmonics)>1 else None
    events=[]
    trend=[]
    active=None
    for index in range(int(2*n/cycle)):
        a,b=round(index*cycle/2),round((index+2)*cycle/2)
        if b>n: break
        v=rms(y[a:b])
        end=b/rate
        trend.append([end,v])
        pu=v/nominal
        state='Interruption' if pu<.1 else 'Sag' if pu<.9 else 'Swell' if pu>1.1 else 'Normal'
        if active and active['type']!=state:
            active=None
        if state!='Normal':
            if active is None:
                active=dict(type=state,start_s=(index+1)*cycle/(2*rate),extreme_v=v)
                events.append(active)
            active['end_s']=end
            active['extreme_v']=(max if state=='Swell' else min)(v,active['extreme_v'])
    stride=max(1,int(np.ceil(n/6000)))
    return dict(rms_v=rms(y), frequency_hz=f if locked else None, thd_pct=thd,
                sample_rate_hz=rate, samples=n, nominal_v=nominal, jitter_pct=float(100*np.max(abs(dt-step))/step),
                crest_factor=float(max(abs(y))/rms(y)) if rms(y)>0 else None,
                harmonics_v=harmonics, events=events, trend=trend,
                waveform=list(map(list,zip(t[::stride],y[::stride]))))
