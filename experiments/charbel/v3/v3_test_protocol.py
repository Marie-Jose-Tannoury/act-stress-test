"""CPU-only protocol checks against the actual ACT study_protocol.py."""
import sys
import unittest
from pathlib import Path

import numpy as np

from study_protocol import paired_pose_plan  # Original ACT project source, cross-checked against frozen copy
from v3_evaluate import (build_plan, desired_target, validate_teleport,
                         planned_directions, WINDOWS)


class ProtocolTests(unittest.TestCase):
    def test_fixed_reuses_original_pairs(self):
        original = paired_pose_plan(50, 'id', 3000, True)
        plan = build_plan('fixed', 50, 3000)
        for (start, xy, step, offset), (a, b) in zip(plan, original):
            np.testing.assert_array_equal(start, a)
            np.testing.assert_array_equal(xy, b[:2])
            self.assertEqual(step, 40)
            self.assertIsNone(offset)

    def test_magnitude_mates_all_directions(self):
        plans = [build_plan('magnitude', 50, 6100, magnitude_m=x) for x in (.02,.05,.10)]
        for ep in range(50):
            for i in range(1,3):
                np.testing.assert_array_equal(plans[0][ep][0], plans[i][ep][0])
                np.testing.assert_array_equal(plans[0][ep][1], plans[i][ep][1])
            self.assertAlmostEqual(np.linalg.norm(plans[0][ep][1]), 1.0, places=12)

    def test_exact_displacement_z_and_quaternion_preserved(self):
        current = np.array([.07, .48, .020, .999, .02, -.03, .0])
        for study, des, offset in [
            ('fixed', np.array([.18,.52]), None),
            ('magnitude', np.array([.6,.8]), .02),
            ('magnitude', np.array([.6,.8]), .05),
            ('magnitude', np.array([.6,.8]), .10),
            ('timing', np.array([.6,.8]), .10),
        ]:
            target = desired_target(current,study,des,offset)
            validate_teleport(current,target,study,des,offset)
            self.assertEqual(current[2],target[2])
            np.testing.assert_array_equal(current[3:],target[3:])
            self.assertAlmostEqual(np.linalg.norm((target-current)[:2]),
                                   np.linalg.norm(des-current[:2]) if study=='fixed' else offset, places=12)

    def test_random_timings_matched_across_methods(self):
        for w, (lo,hi) in WINDOWS.items():
            plan=build_plan('timing',50,4100,timing_window=w,schedule_seed=7100)
            self.assertTrue(all(lo<=step<=hi for _,_,step,_ in plan))

            replica=build_plan('timing',50,4100,timing_window=w,schedule_seed=7100)
            for x,y in zip(plan,replica):
                np.testing.assert_array_equal(x[0],y[0])
                np.testing.assert_array_equal(x[1],y[1])
                self.assertEqual(x[2:],y[2:])

    def test_timing_directions_are_common(self):
        plans=[build_plan('timing',50,4100,timing_window=w) for w in WINDOWS]
        for ep in range(50):
            for p in plans[1:]:
                np.testing.assert_array_equal(plans[0][ep][0],p[ep][0])
                np.testing.assert_array_equal(plans[0][ep][1],p[ep][1])


if __name__ == '__main__':
    unittest.main()
