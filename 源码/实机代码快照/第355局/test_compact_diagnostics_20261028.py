import tempfile,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path('engine_leadfine_compact_20261028').resolve()))
from diagnostic_writer import DiagnosticWriter
class Tests(unittest.TestCase):
 def test_raw_frame_saved_without_generated_mask(self):
  with tempfile.TemporaryDirectory(dir=str(Path.cwd())) as folder:
   d=DiagnosticWriter(folder,lambda:None);self.assertTrue(d.submit(3,np.zeros((32,32,3),dtype='uint8')));d.queue.join();d.close()
   self.assertTrue((Path(folder)/'pf00003.png').exists());self.assertFalse((Path(folder)/'pf00003_mask.png').exists());self.assertIsNone(d.error)
if __name__=='__main__':unittest.main()
