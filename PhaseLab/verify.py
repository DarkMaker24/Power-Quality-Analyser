import unittest
from pathlib import Path
import numpy as np
from engine import analyze, demo, read_capture

class SignalChecks(unittest.TestCase):
    def test_normal(self):
        r=analyze(*demo('Normal'))
        self.assertAlmostEqual(r['rms_v'],230,places=4)
        self.assertAlmostEqual(r['frequency_hz'],50,places=3)
        self.assertEqual(r['events'],[])
    def test_harmonics(self):
        r=analyze(*demo('Harmonics'))
        self.assertAlmostEqual(r['thd_pct'],10,places=3)
        self.assertAlmostEqual(r['harmonics_v'][2],18.4,places=2)
        self.assertAlmostEqual(r['harmonics_v'][4],13.8,places=2)
    def test_events(self):
        for mode,level in [('Sag',.65),('Swell',1.22),('Interruption',.04)]:
            event=next(e for e in analyze(*demo(mode))['events'] if e['type']==mode)
            self.assertAlmostEqual(event['extreme_v'],230*level,places=1)
    def test_off_nominal(self):
        t,_=demo('Normal')
        r=analyze(t,120*np.sqrt(2)*np.sin(2*np.pi*59.65*t+.3),120,60)
        self.assertAlmostEqual(r['frequency_hz'],59.65,places=2)
    def test_outage(self):
        t,y=demo('Normal')
        r=analyze(t,0*y)
        self.assertIsNone(r['frequency_hz'])
        self.assertIsNone(r['thd_pct'])
        self.assertEqual(r['events'][0]['type'],'Interruption')
    def test_adc(self):
        raw=Path(__file__).with_name('example_adc.csv').read_text()
        r=analyze(*read_capture(raw,512,.8,1023))
        self.assertAlmostEqual(r['rms_v'],230,delta=.4)  # Half of one ADC count
    def test_gap(self):
        t,y=demo('Normal')
        with self.assertRaises(ValueError): analyze(np.delete(t,60),np.delete(y,60))
    def test_clipping(self):
        raw='time_us,adc\n'+''.join(f'{250*i},1023\n' for i in range(40))
        with self.assertRaisesRegex(ValueError,'rail'): read_capture(raw,512,.8,1023)
if __name__=='__main__': unittest.main(verbosity=2)
