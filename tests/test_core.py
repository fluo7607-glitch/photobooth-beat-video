import unittest
import photobooth as p


class TimelineTests(unittest.TestCase):
    def test_pose_anchors_and_bounds(self):
        for poses in ([1.65, 3.2, 5.6, 7.2], [0.1, 1.6, 3.8, 5.2],
                      [1, 5, 9, 13]):
            plan = p.make_timeline(poses, [1, 3.2, 6, 7.7], 8.9, 16)
            for source, target in zip(poses, [1, 3.2, 6, 7.7]):
                self.assertAlmostEqual(p.source_time(plan, target), source)
            for s in plan:
                if s['kind'] == 'play':
                    self.assertGreaterEqual(s['speed'], .75 - 1e-8)
                    self.assertLessEqual(s['speed'], 1.6 + 1e-8)
                if s['kind'] == 'hold' and s['start'] > 0:
                    self.assertLessEqual(s['end'] - s['start'], .8 + 1e-8)
            mapped = [p.source_time(plan, i / 30) for i in range(327)]
            self.assertEqual(mapped, sorted(mapped))

    def test_layout_avoids_all_faces_and_safe_areas(self):
        for faces in ([], [[100, 200, 250, 300], [600, 400, 250, 300]],
                      [[0, 150, 1080, 1250]]):
            box = p.photo_box(faces)
            if box is None:
                self.assertEqual(len(faces), 1)
                continue
            x, y, w, h = box
            self.assertLessEqual(x + w, 960)
            self.assertLessEqual(y + h, 1580)
            for fx, fy, fw, fh in faces:
                self.assertFalse(x < fx + fw and x + w > fx and
                                 y < fy + fh and y + h > fy)

    def test_impossible_gap_requests_better_input(self):
        with self.assertRaisesRegex(ValueError, '动作间隔太短'):
            p.make_timeline([.1, .95, 1.8, 2.65], [1,3.2,6,7.7], 8.9, 16)

    def test_last_half_frame_clamps_to_last_decodable_frame(self):
        poses=p.parse_poses('1,3,6,12.59',12.6)
        self.assertAlmostEqual(poses[-1],12.6-1/30)
        with self.assertRaises(ValueError):
            p.parse_poses('1,3,6,nan',12.6)

    def test_known_hold_and_center_cut(self):
        plan=p.make_timeline([1.65,3.2,5.6,7.2],[1,3.2,6,7.7],8.9,15)
        holds=[s for s in plan if s['kind']=='hold']
        self.assertAlmostEqual(holds[0]['end']-holds[0]['start'],.65)
        self.assertAlmostEqual(holds[1]['end']-holds[1]['start'],.4)
        plan=p.make_timeline([1.9,4.8,6.4,10.4],[1,3.2,6,7.7],8.9,12.6)
        before=p.source_time(plan,6.849999)
        after=p.source_time(plan,6.85)
        self.assertAlmostEqual(after-before,1.2800016,places=5)

    def test_motion_is_zero_for_static_video(self):
        gray=[p.np.full((24,24),42,p.np.uint8) for _ in range(8)]
        motion,sharp=p.motion_metrics(gray)
        self.assertTrue(p.np.all(motion==0))
        self.assertTrue(p.np.all(sharp==0))

    def test_face_tracks_reject_hand_and_two_heads_as_one(self):
        anchors=[[190,700,290,290],[560,690,330,330]]
        boxes=[[200,710,300,300],[350,1320,116,116],[408,700,544,544]]
        self.assertEqual(p.plausible_faces(boxes,anchors),[boxes[0]])

    def test_manual_candidates_are_distinct_even_at_edges(self):
        for index in (0,1,28,29):
            candidates=p.manual_candidates(index,30)
            self.assertEqual(len(set(candidates)),3)
            self.assertIn(index,candidates)
            self.assertTrue(all(0<=i<30 for i in candidates))

    def test_exact_24_frame_pose_gaps_are_valid(self):
        self.assertEqual(p.parse_poses('1,1.8,2.6,3.4',10),[1,1.8,2.6,3.4])

    def test_flash_peak(self):
        self.assertAlmostEqual(p.flash_alpha(1, 1), .85)
        self.assertEqual(p.flash_alpha(.94, 1), 0)
        self.assertEqual(p.flash_alpha(1.26, 1), 0)


if __name__ == '__main__':
    unittest.main()
