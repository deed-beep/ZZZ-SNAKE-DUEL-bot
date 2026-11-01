import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'engine'))
from attack_neck_seal import search

class NeckSealTests(unittest.TestCase):
    def setUp(self):
        self.body=[(11,11),(10,11),(9,11),(9,10),(9,9),(8,9),(7,9),(6,9),(5,9),(4,9),(3,9),(2,9)]
        self.victim={(10,10),(10,9),(10,8),(10,7),(10,6)}
    def test_missing_side_closes_and_only_final_cell_is_an_intentional_hit(self):
        rows=search(self.body,(0,-1),self.victim,self.victim,(10,10),{},1,initial=2,budget_ms=50)
        self.assertTrue(rows)
        plan=rows[0]
        self.assertEqual(plan['pocket'],[(10,10)])
        self.assertEqual(plan['exits'],0)
        self.assertIn(plan['route'][-1],self.victim-{(10,10)})
        self.assertFalse(set(plan['route'][1:-1])&self.victim)
        self.assertTrue(plan['escape'])
    def test_other_snake_or_ball_on_the_only_approach_blocks_the_seal(self):
        hard=self.victim|{(11,10),(12,11),(12,10)}
        rows=search(self.body,(0,-1),hard,self.victim,(10,10),{},1,initial=2,budget_ms=50)
        self.assertEqual(rows,[])
    def test_vacated_old_wall_does_not_count_as_a_closed_pocket(self):
        rows=search(self.body[:5],(0,-1),self.victim,self.victim,(10,10),{},0,initial=2,budget_ms=50)
        self.assertFalse(any(r['pocket']==[(10,10)]for r in rows))

if __name__=='__main__':unittest.main()
