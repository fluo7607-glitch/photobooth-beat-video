from argparse import Namespace
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import photobooth as p


class TimelineTests(unittest.TestCase):
    def test_photo_faces_only_uses_capture_frames(self):
        # The head moves down immediately after the capture; it must not shrink the photo.
        rgbs = [p.np.full((1, 1, 3), i, p.np.uint8) for i in range(90)]
        def detect(rgb, cascade):
            return [[10, 100 if int(rgb[0, 0, 0]) == 30 else 300, 50, 50]]
        with patch.object(p, 'frames', return_value=(rgb for rgb in rgbs)), \
                patch.object(p, 'detector', return_value=None), \
                patch.object(p, 'faces_in', side_effect=detect):
            self.assertEqual(p.photo_faces('video.mp4', [1]), [[[40, 400, 200, 200]]])

    def test_photo_default_width_and_chin_gap(self):
        self.assertEqual(p.photo_box([[400, 700, 250, 300]]), (362, 1060, 356, 475))

    def test_photo_reduces_gap_before_width(self):
        self.assertEqual(p.photo_box([[400, 800, 200, 280]]), (362, 1105, 356, 475))
        self.assertEqual(p.photo_box([[400, 800, 200, 305]]), (362, 1105, 356, 475))

    def test_photo_shrinks_gradually_only_after_zero_gap(self):
        self.assertEqual(p.photo_box([[400, 800, 200, 320]]), (367, 1120, 345, 460))
        self.assertEqual(p.photo_box([[400, 800, 200, 348]]), (378, 1148, 324, 432))

    def test_photo_omits_after_minimum_width_cannot_fit_below_chin(self):
        self.assertIsNone(p.photo_box([[400, 800, 200, 349]]))
        self.assertIsNone(p.photo_box([[0, 0, 1080, 1920]]))

    def test_photo_no_faces_uses_default_position(self):
        self.assertEqual(p.photo_box([]), (362, round(.53*p.H), 356, 475))

    def test_photo_gap_uses_lowest_chin_of_all_people(self):
        self.assertEqual(p.photo_box([[20, 800, 100, 300], [800, 700, 200, 200]]),
                         (362, 1105, 356, 475))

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


class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name).resolve()
        cls.video = cls.root / 'input.mp4'
        subprocess.run(
            [p.ffmpeg(), '-hide_banner', '-loglevel', 'error', '-y',
             '-f', 'lavfi', '-i', 'color=c=navy:s=90x160:r=30:d=12',
             '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(cls.video)],
            check=True,
        )
        cls.work = cls.root / 'work'
        (cls.work / 'photos').mkdir(parents=True)
        for i in range(1, 5):
            p.Image.new('RGB', (120, 160), (40 * i, 80, 120)).save(cls.work / 'photos' / ('%d.png' % i))
        poses = [1.0, 3.2, 6.0, 7.7]
        p.write_json(cls.work / 'analysis.json', {
            'version': 1,
            'video_sha256': p.fingerprint(cls.video),
            'video_name': cls.video.name,
            'normalized': {'width': p.W, 'height': p.H, 'fps': p.FPS, 'duration': 12.0},
            'mode': 'manual',
            'poses': [{'time': t} for t in poses],
            'song': 'last_christmas',
            'timeline_feasible': True,
            'warnings': [],
        })

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _render_args(self, out_path, **overrides):
        params = dict(
            video=str(self.video),
            work=str(self.work),
            out=str(out_path),
            music=None,
            no_music=False,
            song='last_christmas',
            poses=None,
            font=None,
            cjk_font=None,
            hand_font=None,
            year=2026,
        )
        params.update(overrides)
        return Namespace(**params)

    def _probe_media(self, path):
        info = subprocess.run([p.ffmpeg(), '-hide_banner', '-i', str(path)],
                              capture_output=True, text=True).stderr
        frame_count = sum(1 for _ in p.frames(path, 90, 160))
        video_dur = frame_count / p.FPS
        has_audio = 'Audio:' in info
        audio_dur = None
        pcm = None
        if has_audio:
            raw = subprocess.run(
                [p.ffmpeg(), '-v', 'error', '-i', str(path), '-vn',
                 '-ac', '1', '-ar', '16000', '-f', 'f32le', '-'],
                capture_output=True, check=True,
            ).stdout
            pcm = p.np.frombuffer(raw, p.np.float32)
            audio_dur = len(pcm) / 16000.0
        return info, video_dur, has_audio, audio_dur, pcm

    def test_render_default_outputs_silent_and_music(self):
        out = self.root / 'default' / '成片.mp4'
        with patch.object(p, 'photo_faces', return_value=[[], [], [], []]):
            p.render(self._render_args(out))
        silent = out.with_name('成片_静音.mp4')
        music = out.with_name('成片_带音乐.mp4')
        self.assertFalse(out.exists())
        self.assertTrue(silent.is_file())
        self.assertTrue(music.is_file())
        self.assertTrue((out.parent / '成片_关键帧' / 'flash1.jpg').is_file())
        self.assertTrue(out.with_suffix('.render.json').is_file())
        report = p.read_json(out.with_suffix('.render.json'))
        self.assertEqual(report['outputs'], {'silent': str(silent), 'music': str(music)})
        self.assertEqual(report['audio_source'], 'song: last_christmas.mp3')

        _, s_vdur, s_has_audio, _, _ = self._probe_media(silent)
        self.assertFalse(s_has_audio)
        self.assertAlmostEqual(s_vdur, 10.9, places=2)

        info, m_vdur, m_has_audio, m_adur, pcm = self._probe_media(music)
        self.assertTrue(m_has_audio)
        self.assertIn('Audio: aac', info)
        self.assertAlmostEqual(m_vdur, 10.9, places=2)
        self.assertAlmostEqual(m_adur, m_vdur, delta=0.05)
        tail_rms = float(p.np.sqrt(p.np.mean(pcm[-1600:] ** 2)))
        body_rms = float(p.np.sqrt(p.np.mean(pcm[16000:144000] ** 2)))
        self.assertLess(tail_rms, body_rms * 0.2)

    def test_render_no_music_outputs_only_silent(self):
        out = self.root / 'nomusic' / '成片.mp4'
        with patch.object(p, 'photo_faces', return_value=[[], [], [], []]):
            p.render(self._render_args(out, no_music=True))
        silent = out.with_name('成片_静音.mp4')
        music = out.with_name('成片_带音乐.mp4')
        self.assertTrue(silent.is_file())
        self.assertFalse(music.exists())
        report = p.read_json(out.with_suffix('.render.json'))
        self.assertEqual(report['outputs'], {'silent': str(silent), 'music': None})
        self.assertIn('no-music', report['audio_source'])
        _, _, has_audio, _, _ = self._probe_media(silent)
        self.assertFalse(has_audio)

    def test_render_custom_music_replaces_builtin(self):
        wav = self.root / 'custom.wav'
        subprocess.run(
            [p.ffmpeg(), '-hide_banner', '-loglevel', 'error', '-y',
             '-f', 'lavfi', '-i', 'sine=frequency=440:duration=2.0', str(wav)],
            check=True,
        )
        out = self.root / 'custom' / '成片.mp4'
        with patch.object(p, 'photo_faces', return_value=[[], [], [], []]):
            p.render(self._render_args(out, music=str(wav)))
        silent = out.with_name('成片_静音.mp4')
        music = out.with_name('成片_带音乐.mp4')
        self.assertTrue(silent.is_file())
        self.assertTrue(music.is_file())
        _, m_vdur, m_has_audio, m_adur, _ = self._probe_media(music)
        self.assertTrue(m_has_audio)
        self.assertAlmostEqual(m_adur, m_vdur, delta=0.05)
        report = p.read_json(out.with_suffix('.render.json'))
        self.assertTrue(report['audio_source'].startswith('user: '))

    def test_render_song_without_audio_warns_and_outputs_silent_only(self):
        song_no_audio = p.load_song('last_christmas')
        song_no_audio.pop('audio', None)
        out = self.root / 'no_song_audio' / '成片.mp4'
        with patch.object(p, 'photo_faces', return_value=[[], [], [], []]), \
                patch.object(p, 'load_song', return_value=song_no_audio):
            p.render(self._render_args(out))
        silent = out.with_name('成片_静音.mp4')
        music = out.with_name('成片_带音乐.mp4')
        self.assertTrue(silent.is_file())
        self.assertFalse(music.exists())
        report = p.read_json(out.with_suffix('.render.json'))
        self.assertIsNone(report['outputs']['music'])
        self.assertTrue(any('audio' in w for w in report['warnings']))


if __name__ == '__main__':
    unittest.main()
