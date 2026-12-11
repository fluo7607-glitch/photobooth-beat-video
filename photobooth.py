#!/usr/bin/env python3
"""Deterministic photobooth editing. No AI or network calls are made here."""
import argparse
import hashlib
import glob
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

try:
    import numpy as np
    import cv2
    from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps
    import imageio_ffmpeg
except ImportError as exc:
    prefix = '& ' if os.name == 'nt' else ''
    print(('缺少依赖：%s\n请在当前 Python 环境执行：\n'+prefix+'"%s" -m pip install -r "%s"') %
          (exc.name, sys.executable, Path(__file__).resolve().with_name('requirements.txt')), file=sys.stderr)
    sys.exit(2)

ROOT = Path(__file__).resolve().parent
W, H, FPS = 1080, 1920, 30


def ffmpeg():
    return imageio_ffmpeg.get_ffmpeg_exe()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def fingerprint(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def frames(video, width=270, height=480):
    # ffmpeg autorotation happens BEFORE scale/crop, including iPhone display matrices.
    vf = 'fps=30,scale=%d:%d:force_original_aspect_ratio=increase,crop=%d:%d,setsar=1' % (width, height, width, height)
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen([ffmpeg(), '-hide_banner', '-loglevel', 'error', '-i', str(video),
                                 '-an', '-vf', vf, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                                stdout=subprocess.PIPE, stderr=log)
        try:
            size = width * height * 3
            while True:
                data = bytearray()
                while len(data) < size:
                    chunk = proc.stdout.read(size - len(data))
                    if not chunk:
                        break
                    data.extend(chunk)
                if not data:
                    break
                if len(data) != size:
                    raise ValueError('视频解码得到不完整帧')
                yield np.frombuffer(data, np.uint8).reshape(height, width, 3)
            if proc.wait() != 0:
                log.seek(0)
                raise ValueError('视频解码失败：' + log.read().decode('utf-8', errors='replace')[-2000:])
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.terminate()
            proc.wait()


def font(size, chinese=False, handwriting=False, override=None):
    if override and not Path(override).is_file():
        raise ValueError('指定字体不存在：'+str(override))
    win_fonts = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
    candidates = ([override] if override else [])
    if handwriting:
        candidates += ['/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf',
                       str(win_fonts/'segoepr.ttf'), str(win_fonts/'comic.ttf')]
    if chinese:
        candidates += ['/System/Library/Fonts/PingFang.ttc']
        candidates += sorted(glob.glob('/System/Library/AssetsV2/com_apple_MobileAsset_Font*/*/AssetData/PingFang.ttc'))
        candidates += ['/System/Library/Fonts/STHeiti Medium.ttc', str(win_fonts/'msyh.ttc'),
                       '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']
    if not chinese:
        candidates += ['/System/Library/Fonts/Helvetica.ttc', str(win_fonts/'arial.ttf'),
                       '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']
    for path in candidates:
        if path and Path(path).is_file():
            return ImageFont.truetype(str(path), size)
    raise ValueError('未找到可用字体，请用 --font /字体路径 和 --cjk-font /中文字体路径 指定系统字体')


@lru_cache(maxsize=1)
def detector():
    if not hasattr(cv2, 'CascadeClassifier') or not hasattr(cv2, 'data'):
        raise ValueError('需要 OpenCV 4.x 人脸模型，请执行：python -m pip install "opencv-python>=4.8,<5"')
    cascade = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / 'haarcascade_frontalface_default.xml'))
    if cascade.empty():
        raise ValueError('OpenCV 人脸模型缺失，请重新安装 opencv-python')
    eye = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / 'haarcascade_eye.xml'))
    if eye.empty():
        raise ValueError('OpenCV 眼睛模型缺失，请重新安装 opencv-python')
    profile = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / 'haarcascade_profileface.xml'))
    if profile.empty():
        raise ValueError('OpenCV 侧脸模型缺失，请重新安装 opencv-python')
    return cascade, eye, profile


def faces_in(rgb, cascade):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    face_model, eye_model, profile_model = cascade
    boxes = [list(map(int, box)) for box in face_model.detectMultiScale(gray, 1.08, 4, minSize=(22, 22))]
    if not boxes:
        boxes = [list(map(int, box)) for box in profile_model.detectMultiScale(gray,1.08,4,minSize=(22,22))]
        if not boxes:
            mirrored = profile_model.detectMultiScale(cv2.flip(gray,1),1.08,4,minSize=(22,22))
            boxes = [[gray.shape[1]-int(x)-int(w),int(y),int(w),int(h)] for x,y,w,h in mirrored]
    verified = []
    for x,y,w,h in boxes:
        eyes = eye_model.detectMultiScale(gray[y:y+h,x:x+w], 1.05, 2, minSize=(5,5))
        if any(ey+eh/2 < h*.68 for ex,ey,ew,eh in eyes):
            verified.append([x,y,w,h])
    # Eye confirmation rejects hands/text mistaken for faces. Keep occluded face boxes
    # near the confirmed head row; fully occluded poses still need visual inspection.
    if verified:
        lowest = max(y+h for x,y,w,h in verified)
        return [b for b in boxes if b in verified or b[1]+b[3]/2 <= lowest]
    return boxes


def plausible_faces(boxes, anchors):
    if not anchors:
        return boxes
    return [box for box in boxes if any(
        .65 <= box[2]/ref[2] <= 1.35 and
        math.hypot(box[0]+box[2]/2-ref[0]-ref[2]/2,
                   box[1]+box[3]/2-ref[1]-ref[3]/2) <= .75*ref[2]
        for ref in anchors)]


def motion_metrics(gray):
    arr = np.asarray(gray, dtype=np.float32)
    motion = np.zeros(len(arr))
    for i in range(len(arr)):
        neighbors = [np.mean(np.abs(arr[i] - arr[j]))
                     for j in range(max(0, i - 2), min(len(arr), i + 3)) if j != i]
        motion[i] = np.mean(neighbors) if neighbors else 0
    sharp = np.array([cv2.Laplacian(g, cv2.CV_64F).var() for g in gray])
    return motion, sharp


def runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def choose_poses(motion, sharp, rgbs, quantile=20):
    threshold = float(np.percentile(motion, quantile))
    # Bridge isolated noisy frames but do not turn a moving transition into a hold.
    mask = motion <= threshold
    for i in range(1, len(mask) - 1):
        if mask[i - 1] and mask[i + 1]:
            mask[i] = True
    segments = [(a, b) for a, b in runs(mask) if b - a >= 6 and a > 0 and b < len(motion)]
    cascade = detector()
    proposals = []
    for a, b in segments:
        mid = (a + b - 1) / 2
        # Prefer the middle of a stable pose; clarity breaks near ties.
        score = motion[a:b] / max(threshold, .01) - .12 * sharp[a:b] / max(np.median(sharp), .01)
        score += .18 * np.abs(np.arange(a, b) - mid) / max(1, b - a)
        ranked = (np.argsort(score) + a).tolist()
        pool = ranked[:min(12, len(ranked))]
        counts = {i: len(faces_in(rgbs[i], cascade)) for i in pool}
        pool.sort(key=lambda i: (-counts[i], float(score[i-a])))
        best = pool[0]
        candidates = [best]
        for i in pool + ranked:
            if all(abs(i - j) >= 2 for j in candidates):
                candidates.append(i)
            if len(candidates) == 3:
                break
        while len(candidates) < 3:
            candidates.append(best)
        strength = (b-a) * max(.01, threshold - float(np.mean(motion[a:b])))
        proposals.append(dict(frame=best, candidates=candidates, segment=[a/FPS, b/FPS],
                              strength=strength, face_count=counts[best]))
    selected = []
    # First four completed holds after the initial rest; later rests are often the outro.
    for item in sorted(proposals, key=lambda s: s['frame']):
        if all(abs(item['frame'] - s['frame']) >= .8 * FPS for s in selected):
            selected.append(item)
        if len(selected) == 4:
            break
    if len(selected) < 4:
        if quantile < 40:
            return choose_poses(motion, sharp, rgbs, quantile+5)
        raise ValueError('只找到 %d 个清楚静止段。请查看拍摄建议，或用 --poses 手动指定四个递增秒数。' % len(selected))
    return sorted(selected, key=lambda s: s['frame']), threshold, proposals


def parse_poses(value, duration):
    poses = [float(s.strip()) for s in value.split(',')]
    if len(poses) != 4 or not all(math.isfinite(t) and 0 <= t < duration for t in poses):
        raise ValueError('--poses 需要四个视频范围内的有限秒数')
    indices=[min(round(t*FPS),round(duration*FPS)-1) for t in poses]
    if any(b-a < round(.8*FPS) for a,b in zip(indices,indices[1:])):
        raise ValueError('四个动作须按时间递增，彼此至少间隔 0.8 秒')
    return [i/FPS for i in indices]


def manual_candidates(index, total):
    candidates=[index]
    for offset in (-2,2,-4,4):
        neighbor=index+offset
        if 0<=neighbor<total:
            candidates.append(neighbor)
        if len(candidates)==3:
            break
    return candidates


def analyze(args):
    work = Path(args.out)
    (work / 'frames').mkdir(parents=True, exist_ok=True)
    (work / 'photos').mkdir(exist_ok=True)
    rgbs = list(frames(args.video))
    if len(rgbs) < 30:
        raise ValueError('视频不足 1 秒或没有可解码画面')
    duration = len(rgbs)/FPS
    gray = [cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) for rgb in rgbs]
    motion, sharp = motion_metrics(gray)
    if args.poses:
        times = parse_poses(args.poses, duration)
        selected = [dict(frame=round(t*FPS), candidates=manual_candidates(round(t*FPS),len(rgbs)),
                         segment=None) for t in times]
        threshold, proposals = None, []
    else:
        selected, threshold, proposals = choose_poses(motion, sharp, rgbs)
    wanted = {i for item in selected for i in item['candidates'] + [item['frame']]}
    full = {}
    stream = frames(args.video, W, H)
    try:
        for i, rgb in enumerate(stream):
            if i in wanted:
                full[i] = Image.fromarray(rgb)
            if i >= max(wanted):
                break
    finally:
        stream.close()
    board = Image.new('RGB', (810, 4*510), '#262320')
    draw = ImageDraw.Draw(board)
    cascade = detector()
    for n, item in enumerate(selected, 1):
        item['strength'] = float(item.get('strength', 0))
        item['segment'] = [float(t) for t in item['segment']] if item['segment'] else None
        item['time'] = item['frame']/FPS
        item['faces'] = [[v*4 for v in box] for box in faces_in(rgbs[item['frame']], cascade)]
        full[item['frame']].save(work/'frames'/('pose%d.png' % n))
        item['candidate_times'] = [i/FPS for i in item['candidates']]
        for col, i in enumerate(item['candidates']):
            thumb = full[i].resize((270,480), Image.Resampling.LANCZOS)
            board.paste(thumb, (col*270, (n-1)*510))
            draw.text((col*270+8, (n-1)*510+483), 'Pose %d | %.3fs%s' % (n, i/FPS, ' *' if i == item['frame'] else ''), font=font(18), fill='white')
    board.save(work/'candidates.jpg', quality=90)
    data = dict(version=1, video_sha256=fingerprint(args.video), video_name=Path(args.video).name,
                normalized=dict(width=W,height=H,fps=FPS,duration=duration),
                mode='manual' if args.poses else 'automatic', poses=selected,
                threshold=threshold, stable_segments=proposals,
                metrics=dict(motion=motion.tolist(), sharpness=sharp.tolist()))
    data['song'] = args.song
    song = load_song(args.song)
    try:
        make_timeline([p['time'] for p in selected],[round(t*FPS)/FPS for t in song['flash_times']],round(song['lyrics_end']*FPS)/FPS,duration)
        data['timeline_feasible'] = True
        data['warnings'] = []
    except ValueError as exc:
        data['timeline_feasible'] = False
        data['warnings'] = [str(exc)]
        print('注意：'+str(exc)+'；请先修正，再生成照片。')
    write_json(work/'analysis.json',data)
    print('动作时间：' + ', '.join('%.3fs' % s['time'] for s in selected))
    print('请检查：' + str(work/'candidates.jpg'))


def make_timeline(poses, targets, end, duration):
    if len(poses) != len(targets) or any(b <= a for a,b in zip(poses,poses[1:])):
        raise ValueError('动作时间必须严格递增')
    plan = []
    def add(kind, start, stop, src, speed=0):
        if stop-start > 1e-8:
            plan.append(dict(kind=kind,start=start,end=stop,source=src,speed=speed))
    lead = min(poses[0], targets[0])
    add('hold',0,targets[0]-lead,0)
    add('play',targets[0]-lead,targets[0],poses[0]-lead,1)
    for a,b,ta,tb in zip(poses,poses[1:],targets,targets[1:]):
        source_gap, target_gap = b-a, tb-ta
        if source_gap <= target_gap:
            hold = min(.8, target_gap-source_gap)
            play_time = target_gap-hold
            speed = source_gap/play_time
            if speed < .75:
                raise ValueError('动作间隔太短：%.2fs 源视频无法在最多停住0.8s、最低0.75倍速内填满 %.2fs；请重新选帧或调整歌词模板' % (source_gap,target_gap))
            else:
                add('hold',ta,ta+hold,a)
                add('play',ta+hold,tb,a,speed)
        else:
            speed = min(1.6,source_gap/target_gap)
            removed = source_gap-speed*target_gap
            if removed < 1e-8:
                add('play',ta,tb,a,speed)
            else:
                half = target_gap/2
                add('play',ta,ta+half,a,speed)
                add('play',ta+half,tb,a+speed*half+removed,speed)
    last_t, last_s = targets[-1],poses[-1]
    # End includes the two-second strip. Exhausted source freezes at the last frame.
    stop = min(end+2, last_t+max(0,duration-1/FPS-last_s))
    add('play',last_t,stop,last_s,1)
    add('hold',stop,end+2,min(duration-1/FPS,last_s+stop-last_t))
    return plan


def source_time(plan,t):
    for s in plan:
        if s['start']-1e-9 <= t < s['end']-1e-9:
            return s['source']+max(0,t-s['start'])*s['speed']
    s=plan[-1]
    return s['source']+(s['end']-s['start'])*s['speed']


def flash_alpha(t,target):
    d=t-target
    if -.05 <= d <= 0:
        return .85*(d+.05)/.05
    if 0 < d < .25:
        return .85*(1-d/.25)
    return 0


def photo_faces(video, poses):
    # Layout follows the exact source frame aligned to each flash, not later motion.
    requested = {}
    for n, pose in enumerate(poses):
        requested.setdefault(round(pose*FPS), []).append(n)
    detected = [[] for _ in poses]
    cascade = detector()
    stream = frames(video)
    try:
        for i, rgb in enumerate(stream):
            if i in requested:
                faces = [[v*4 for v in face] for face in faces_in(rgb, cascade)]
                for n in requested[i]:
                    detected[n] = faces
            if i >= max(requested):
                break
    finally:
        stream.close()
    anchors = [face for faces in detected for face in faces]
    return [plausible_faces(faces, anchors) for faces in detected]


def photo_box(faces):
    chin = max([y+h for x,y,w,h in faces], default=.53*H-60)
    # Preserve size first: consume the 60px gap before reducing width pixel by pixel.
    for width in range(round(.33*W), round(.30*W)-1, -1):
        height=round(width*4/3)
        x=(W-width)//2
        y=min(round(chin+60), H-340-height)
        if y >= chin:
            return x,y,width,height
    return None


def load_photos(work):
    images=[]
    for i in range(1,5):
        path=work/'photos'/('%d.png' % i)
        if not path.is_file():
            raise ValueError('缺少照片：%s。先按 prompts/photo_prompt.md 生成四张照片。' % path)
        with Image.open(path) as image:
            images.append(ImageOps.exif_transpose(image).convert('RGB'))
    return images


def make_strip(photos, year, font_path=None):
    margin,gap,iw,ih,footer=18,10,484,645,105
    strip=Image.new('RGBA',(iw+margin*2,margin*2+ih*4+gap*3+footer),(239,228,207,255))
    for i,photo in enumerate(photos):
        strip.paste(ImageOps.fit(photo,(iw,ih),method=Image.Resampling.LANCZOS),(margin,margin+i*(ih+gap)))
    draw=ImageDraw.Draw(strip)
    label='Merry Christmas %d' % year
    size=40
    while draw.textbbox((0,0),label,font=font(size,handwriting=True,override=font_path))[2]>iw:
        size-=1
    draw.text((strip.width/2,strip.height-footer/2-margin/2),label,
              font=font(size,handwriting=True,override=font_path),fill='#593c2b',anchor='mm')
    return strip


def strip_command(args):
    work=Path(args.work)
    image=make_strip(load_photos(work),args.year,args.hand_font)
    path=Path(args.out) if args.out else work/'strip.png'
    path.parent.mkdir(parents=True,exist_ok=True)
    image.save(path)
    print('照片条：'+str(path))


def caption_layer(line, font_path=None, cjk_path=None):
    canvas=Image.new('RGBA',(W,H))
    draw=ImageDraw.Draw(canvas)
    for text,size,y,cjk in ((line['en'],64,380,False),(line['zh'],40,452,True)):
        f=font(size,chinese=cjk,override=cjk_path if cjk else font_path)
        while draw.textbbox((0,0),text,font=f)[2]>840:
            size-=1
            f=font(size,chinese=cjk,override=cjk_path if cjk else font_path)
        draw.text((542,y+3),text,font=f,fill=(0,0,0,120),anchor='mm',stroke_width=2)
        draw.text((540,y),text,font=f,fill='white',anchor='mm',stroke_width=1 if not cjk else 0)
    return canvas


def photo_tile(image, width, height):
    tile=Image.new('RGBA',(width,height),(241,230,211,255))
    tile.paste(ImageOps.fit(image,(width-12,height-12),method=Image.Resampling.LANCZOS),(6,6))
    return tile


def put_photo(base,tile,box,progress,alpha):
    x,y,w,h=box
    scale=.92+.08*progress
    size=(round(w*scale),round(h*scale))
    tile=tile.resize(size,Image.Resampling.LANCZOS)
    pad=18
    shadow=Image.new('RGBA',(size[0]+pad*2,size[1]+pad*2))
    ImageDraw.Draw(shadow).rectangle((pad,pad+5,pad+size[0],pad+size[1]+5),fill=(0,0,0,100))
    shadow=shadow.filter(ImageFilter.GaussianBlur(7))
    shadow.alpha_composite(tile,(pad,pad))
    if alpha<1:
        shadow.putalpha(shadow.getchannel('A').point(lambda a:round(a*alpha)))
    base.alpha_composite(shadow,(round(x+(w-size[0])/2)-pad,round(y+(h-size[1])/2)-pad))


def load_song(name):
    path=ROOT/'songs'/(name+'.json')
    if not path.is_file():
        raise ValueError('没有歌词模板：'+str(path))
    song=read_json(path)
    targets=song['flash_times']
    end=song['lyrics_end']
    lines=song['lines']
    if (len(targets)!=4 or not all(isinstance(t,(float,int)) and math.isfinite(t) for t in targets)
            or targets[0]<=0 or any(b<=a for a,b in zip(targets,targets[1:]))
            or not math.isfinite(end) or end<=targets[-1] or len(lines)!=4
            or not all(0<=line['start']<end and line['en'] and line['zh'] for line in lines)
            or any(b['start']<=a['start'] for a,b in zip(lines,lines[1:]))):
        raise ValueError('歌词模板无效，请检查四个递增闪光时间、四行歌词和结束时间')
    snapped=[round(t*FPS)/FPS for t in targets]
    if snapped[0]<=0 or any(b<=a for a,b in zip(snapped,snapped[1:])) or round(end*FPS)/FPS<=snapped[-1]:
        raise ValueError('闪光时间在30fps取整后重合或超出结束时间，请将时间间隔设大一点')
    if 'audio' in song and song['audio'] is not None and not isinstance(song['audio'], str):
        raise ValueError('歌词模板 audio 字段须为文件名字符串')
    return song


def resolve_music(args, song, warnings):
    """Determine audio file and source label for render."""
    if getattr(args, 'no_music', False):
        return None, 'none (--no-music)'
    if args.music:
        music_path = Path(args.music)
        if not music_path.is_file():
            raise ValueError('音乐文件不存在：' + args.music)
        return music_path, 'user: ' + str(music_path.resolve())
    if song.get('audio'):
        music_path = (ROOT / 'songs' / song['audio']).resolve()
        if not music_path.is_file():
            raise ValueError('歌曲模板音频不存在：' + str(music_path))
        return music_path, 'song: ' + song['audio']
    warnings.append('歌曲模板 %s 没有 audio 字段，只输出静音版' % args.song)
    return None, 'none (song has no audio)'


def render(args):
    work=Path(args.work)
    analysis=read_json(work/'analysis.json')
    if analysis['video_sha256']!=fingerprint(args.video):
        raise ValueError('输入视频与 analysis.json 不一致，请对这个视频重新 analyze')
    duration=analysis['normalized']['duration']
    poses=parse_poses(args.poses if args.poses else ','.join(str(p['time']) for p in analysis['poses']),duration)
    song=load_song(args.song)
    # Snap targets to output frames, so peaks and pose frames are exact on the 30fps grid.
    targets=[round(t*FPS)/FPS for t in song['flash_times']]
    end=round(song['lyrics_end']*FPS)/FPS
    plan=make_timeline(poses,targets,end,duration)
    warnings=[]
    music_path,audio_source=resolve_music(args,song,warnings)
    out=Path(args.out).resolve()
    if out.suffix.lower()!='.mp4':
        raise ValueError('成片输出请使用 .mp4 扩展名')
    silent_out=out.with_name(out.stem+'_静音.mp4')
    music_out=out.with_name(out.stem+'_带音乐.mp4') if music_path is not None else None
    protected_targets={out,silent_out}|({music_out} if music_out else set())
    if Path(args.video).resolve() in protected_targets:
        raise ValueError('输出不能覆盖输入视频')
    if music_path is not None and music_path.resolve() in protected_targets:
        raise ValueError('输出不能覆盖音乐文件')
    photos=load_photos(work)
    strip=make_strip(photos,args.year,args.hand_font)
    strip.save(work/'strip.png')
    strip_height=round(H*.75)
    strip=strip.resize((round(strip.width*strip_height/strip.height),strip_height),Image.Resampling.LANCZOS)
    captions=[caption_layer(line,args.font,args.cjk_font) for line in song['lines']]
    detected=photo_faces(args.video,poses)
    boxes=[]
    for n,faces in enumerate(detected,1):
        box=photo_box(faces)
        boxes.append(box)
        if not faces:
            warnings.append('动作%d未检测到正脸，使用默认照片位置；请检查是否遮脸' % n)
        if box is None:
            warnings.append('动作%d在拍照帧没有不遮脸的位置，已省略该次弹出照片，请换较远构图' % n)
        elif box[1] < 500 and box[1]+box[3] > 300:
            warnings.append('动作%d照片被上移至字幕区，字幕保留在最上层；建议换较远构图' % n)
    tiles=[photo_tile(photo,box[2],box[3]) if box else None for photo,box in zip(photos,boxes)]
    out.parent.mkdir(parents=True,exist_ok=True)
    keys=out.parent/(out.stem+'_关键帧')
    keys.mkdir(exist_ok=True)
    frame_count=round((end+2)*FPS)
    duration_sec=frame_count/FPS
    selected_keys={round(t*FPS):'flash%d' % (i+1) for i,t in enumerate(targets)}
    # Also inspect the photo after it has faded in, not only under peak white.
    selected_keys.update({round((t+.3)*FPS):'photo%d' % (i+1) for i,t in enumerate(targets)})
    selected_keys[round((end+.5)*FPS)]='strip'
    with tempfile.TemporaryDirectory(prefix='photobooth-',dir=str(out.parent)) as tmp:
        temp=Path(tmp)/'video.mp4'
        with open(Path(tmp)/'encode.log','w+b') as log:
            cmd=[ffmpeg(),'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
                 '-s','1080x1920','-r','30','-i','pipe:0','-an','-c:v','libx264',
                 '-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(temp)]
            encoder=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=log)
            stream=frames(args.video,W,H)
            current=-1
            rgb=None
            try:
                for i in range(frame_count):
                    t=i/FPS
                    wanted=max(0,min(round(source_time(plan,t)*FPS),round(duration*FPS)-1))
                    while current<wanted:
                        try:
                            rgb=next(stream)
                        except StopIteration:
                            if rgb is None:
                                raise ValueError('视频没有可读取画面')
                            break
                        current+=1
                    base=Image.fromarray(rgb).convert('RGBA')
                    if t>=end:
                        base=Image.blend(base,Image.new('RGBA',base.size,(0,0,0,255)),.5)
                        base.alpha_composite(strip,((W-strip.width)//2,(H-strip.height)//2))
                    else:
                        active=[n for n,line in enumerate(song['lines']) if line['start']<=t]
                        for n,target in enumerate(targets):
                            d=t-target
                            if 0<=d<1.3 and boxes[n]:
                                alpha=min(1,d/.15,(1.3-d)/.15)
                                put_photo(base,tiles[n],boxes[n],min(1,d/.15),max(0,alpha))
                        if active:
                            base.alpha_composite(captions[active[-1]])
                        white=max(flash_alpha(t,target) for target in targets)
                        if white>0:
                            base=Image.blend(base,Image.new('RGBA',base.size,'white'),white)
                    encoder.stdin.write(base.convert('RGB').tobytes())
                    if i%60==0:
                        print('渲染 %d/%d 帧' % (i,frame_count),flush=True)
                encoder.stdin.close()
                if encoder.wait()!=0:
                    raise ValueError('编码失败')
            except Exception as exc:
                if not encoder.stdin.closed:
                    encoder.stdin.close()
                encoder.wait()
                log.seek(0)
                detail=log.read().decode('utf-8',errors='replace')[-2000:]
                raise ValueError(str(exc)+'\n'+detail) from exc
            finally:
                stream.close()
                if encoder.poll() is None:
                    encoder.terminate()
                    encoder.wait()
        if music_path is not None:
            muxed=Path(tmp)/'music.mp4'
            fade_d=min(1.0,duration_sec)
            fade_st=max(0.0,duration_sec-fade_d)
            af='apad,atrim=0:%.6f,afade=t=out:st=%.6f:d=%.6f' % (duration_sec,fade_st,fade_d)
            command=[ffmpeg(),'-hide_banner','-loglevel','error','-y','-i',str(temp),'-i',str(music_path),
                     '-map','0:v:0','-map','1:a:0','-c:v','copy','-af',af,'-c:a','aac','-b:a','192k',
                     '-t','%.6f' % duration_sec,'-movflags','+faststart',str(muxed)]
            completed=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            if completed.returncode:
                raise ValueError('音频合入失败：'+completed.stderr.decode('utf-8',errors='replace')[-2000:])
            os.replace(temp,silent_out)
            os.replace(muxed,music_out)
        else:
            os.replace(temp,silent_out)
    decoded = frames(silent_out,540,960)
    try:
        for i,rgb in enumerate(decoded):
            if i in selected_keys:
                Image.fromarray(rgb).save(keys/(selected_keys[i]+'.jpg'),quality=90)
            if i>=max(selected_keys):
                break
    finally:
        decoded.close()
    report=dict(outputs=dict(silent=str(silent_out),music=str(music_out) if music_out else None),
                audio_source=audio_source,fps=FPS,size=[W,H],duration=duration_sec,
                source_poses=poses,requested_flashes=song['flash_times'],actual_flashes=targets,
                timeline=plan,photo_boxes=boxes,faces=detected,warnings=warnings,
                keyframes=str(keys))
    write_json(out.with_suffix('.render.json'),report)
    for warning in warnings:
        print('注意：'+warning)
    print('成片（静音）：'+str(silent_out))
    if music_out:
        print('成片（带音乐）：'+str(music_out))


def main():
    parser=argparse.ArgumentParser(description='拍贴机卡点视频：找帧 → AI照片 → 合成；无需系统 ffmpeg')
    commands=parser.add_subparsers(dest='command',required=True)
    a=commands.add_parser('analyze',help='找四个动作静止段和候选帧')
    a.add_argument('--video',required=True)
    a.add_argument('--out',required=True)
    a.add_argument('--song',default='last_christmas',help='生成照片前预检歌词时间线')
    a.add_argument('--poses',help='覆盖自动找帧，四个递增秒数，例如 1.65,3.2,5.6,7.2')
    a.set_defaults(run=analyze)
    r=commands.add_parser('render',help='合成 1080×1920 静音版与带音乐版视频')
    r.add_argument('--video',required=True)
    r.add_argument('--work',required=True)
    r.add_argument('--out',required=True)
    mg=r.add_mutually_exclusive_group()
    mg.add_argument('--music',help='用户音频文件，替换歌曲自带音频')
    mg.add_argument('--no-music',action='store_true',help='只输出静音版')
    r.add_argument('--song',default='last_christmas')
    r.add_argument('--poses')
    r.add_argument('--font',help='英文字体文件')
    r.add_argument('--cjk-font',help='中文字体文件')
    r.set_defaults(run=render)
    s=commands.add_parser('strip',help='单独导出四连拍照片条')
    s.add_argument('--work',required=True)
    s.add_argument('--out')
    s.set_defaults(run=strip_command)
    for cmd in (r,s):
        cmd.add_argument('--year',type=int,default=2026)
        cmd.add_argument('--hand-font',help='页脚字体文件（使用系统手写字体兜底）')
    args=parser.parse_args()
    try:
        args.run(args)
    except (ValueError,OSError,KeyError,TypeError,IndexError,subprocess.SubprocessError) as exc:
        print('处理失败：'+str(exc),file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print('已取消；原输入视频未修改。',file=sys.stderr)
        return 130
    return 0


if __name__=='__main__':
    sys.exit(main())
