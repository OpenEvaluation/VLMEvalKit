import ast
import json
import math
import os
import os.path as osp
import shutil
import warnings
import zipfile

import numpy as np
import pandas as pd
import portalocker
from PIL import Image

from ...smp import *
from .video_base import VideoBaseDataset
from ..utils import build_judge, DEBUG_MESSAGE


FAIL_MSG = 'Failed to obtain answer via API.'


# ──────────────────────────────────────────────
# Scoring helpers
# ──────────────────────────────────────────────
def cal_relevance(scores):
    score_map_exponential = {0: 0.0, 1: 100.0 / 16, 2: 100.0 * 4 / 16, 3: 100.0 * 9 / 16, 4: 100.0}
    correct_count = sum(scores)
    exp_score = score_map_exponential.get(correct_count, 0.0)
    linear_score = correct_count * 25.0
    return exp_score, linear_score


def cal_logic(scores, group_structure):
    group_structure_list = ast.literal_eval(group_structure)
    last_correct_idx = -1
    for idx, val in enumerate(scores):
        if val:
            last_correct_idx = idx
        else:
            break
    if group_structure_list == [1, 2, 3, 4]:
        score_map = {0: 0.0, 1: 100.0 / 16, 2: 100.0 * 4 / 16, 3: 100.0 * 9 / 16, 4: 100.0}
    elif group_structure_list == [1, [2, 3], 4]:
        score_map = {0: 0.0, 1: 100.0 / 12, 2: 100.0 * 4 / 12, 3: 100.0 * 7 / 12, 4: 100.0}
        if last_correct_idx == 0 and scores[2]:
            last_correct_idx += 1
    elif group_structure_list == [[1, 2], 3, 4]:
        score_map = {0: 0.0, 1: 100.0 / 10, 2: 100.0 * 2 / 10, 3: 100.0 * 5 / 10, 4: 100.0}
        if last_correct_idx == -1 and scores[1]:
            last_correct_idx += 1
    else:
        raise ValueError(f'Unknown group_structure_list: {group_structure_list}')
    logic_score = score_map.get(last_correct_idx + 1, 0.0)
    return logic_score


def get_final_rating(score_file):
    data = load(score_file)
    all_groups = [[] for _ in range((len(data) + 1) // 4)]
    final_rating = {
        'level_1': [],
        'level_2': [],
        'level_3': [],
        'relevance_score': [],
        'relevance_linear_score': [],
        'logic_score': [],
        'total': [],
    }
    second_head_rating = {}
    third_head_rating = {}
    for i in range(len(data)):
        level, group_type, group_structure, score, second_head, third_head = (
            data.loc[i, 'level'],
            data.loc[i, 'group_type'],
            data.loc[i, 'group_structure'],
            data.loc[i, 'score'],
            data.loc[i, 'second_head'],
            data.loc[i, 'third_head'],
        )
        all_groups[i // 4].append((level, group_type, group_structure, score, second_head, third_head))
    for group in all_groups:
        level = group[-1][0]
        group_type = group[-1][1]
        group_structure = group[-1][2]
        second_head = group[-1][4]
        third_head = group[-1][5]
        scores = [item[3] for item in group]
        if group_type == 'relevance':
            exp_score, linear_score = cal_relevance(scores)
            final_rating['relevance_score'].append(exp_score)
            final_rating['relevance_linear_score'].append(linear_score)
        elif group_type == 'logic':
            exp_score = cal_logic(scores, group_structure)
            final_rating['logic_score'].append(exp_score)
        else:
            raise ValueError(f'Unknown group_type: {group_type}')
        if level is not None and str(level) != 'None':
            final_rating[f'level_{int(level)}'].append(exp_score)
        final_rating['total'].append(exp_score)
        if second_head not in second_head_rating:
            second_head_rating[second_head] = []
        second_head_rating[second_head].append(exp_score)
        if third_head not in third_head_rating:
            third_head_rating[third_head] = []
        third_head_rating[third_head].append(exp_score)
    for key in final_rating:
        final_rating[key] = sum(final_rating[key]) / len(final_rating[key]) if len(final_rating[key]) > 0 else 0.0
    for key in second_head_rating:
        second_head_rating[key] = (
            sum(second_head_rating[key]) / len(second_head_rating[key])
            if len(second_head_rating[key]) > 0 else 0.0
        )
    for key in third_head_rating:
        third_head_rating[key] = (
            sum(third_head_rating[key]) / len(third_head_rating[key])
            if len(third_head_rating[key]) > 0 else 0.0
        )
    return {
        'final_rating': final_rating,
        'second_head_rating': second_head_rating,
        'third_head_rating': third_head_rating,
    }


# ──────────────────────────────────────────────
# Subtitle helpers (JSONL with word-level timestamps)
# ──────────────────────────────────────────────
def load_subtitle_jsonl(subtitle_path):
    """Load a JSONL subtitle file. Each line: {"text": str, "start_time": float, "end_time": float}."""
    if not osp.exists(subtitle_path):
        return None
    entries = []
    with open(subtitle_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def subtitle_concat_all(entries):
    """Concatenate all word texts from subtitle entries into a single string."""
    if not entries:
        return ''
    return ' '.join(e['text'] for e in entries)


def subtitle_between_timestamps(entries, start_time, end_time):
    """Collect words whose time range overlaps [start_time, end_time)."""
    if not entries:
        return ''
    words = []
    for e in entries:
        if e['end_time'] >= start_time and e['start_time'] < end_time:
            words.append(e['text'])
    return ' '.join(words)


class VideoMMEv2(VideoBaseDataset):

    NUM_ZIPS = 20
    TSV_URL = 'https://tosv.byted.org/obj/vlmeval-data/data/Video-MME-v2.tsv'
    ZIP_URL_TMPL = 'https://tosv.byted.org/obj/vlmeval-data/videos/videomme_{:02d}.zip'

    # --- Text prompts (frame description) ---
    WO_SUB_PROMPT = 'These are the frames of a video.'
    WITH_SUB_PROMPT = (
        'These are the frames of a video. '
        "This video's subtitles are listed below:\n{}\n"
    )
    WITH_SUB_PROMPT_INTERLEAVE = (
        'These are the frames of a video with corresponding subtitles shown between frames. '
        'The subtitles indicate what is being said during the time interval between adjacent frames.'
    )

    # --- Response prompts ---
    THINK_PROMPT = (
        'Please perform a detailed reasoning based on the provided video frames to answer the following '
        'multiple-choice question selecting the best option from A through H and providing your final response '
        "strictly in the format: 'Final Answer: <letter>."
    )
    INSTRUCT_PROMPT = (
        'Select the best answer to the following multiple-choice question based on the video. '
        'Respond with only the letter (A, B, C, D, E, F, G, or H) of the correct option.'
    )

    TYPE = 'Video-MCQ'
    DEFAULT_JUDGE = 'chatgpt-0125'

    def __init__(self, dataset='Video-MME-v2', nframe=-1, fps=-1,
                 with_subtitle=False, subtitle_interleave=False, reasoning=False,
                 resize_target_area=False, compressed=False):
        self.compressed = compressed
        super().__init__(dataset=dataset, nframe=nframe, fps=fps)
        self.dataset_name = dataset
        self.with_subtitle = with_subtitle
        self.subtitle_interleave = subtitle_interleave
        self.reasoning = reasoning
        self.response_prompt = self.THINK_PROMPT if reasoning else self.INSTRUCT_PROMPT
        self.resize_target_area = resize_target_area
        if self.resize_target_area:
            self.frame_root_resize = self.frame_root + f'_resize{self.resize_target_area}'
            os.makedirs(self.frame_root_resize, exist_ok=True)

    @classmethod
    def supported_datasets(cls):
        return ['Video-MME-v2']

    def prepare_dataset(self, dataset_name='Video-MME-v2'):
        lmu_root = LMUDataRoot()
        video_dir = osp.join(lmu_root, 'VideoMMEv2')
        os.makedirs(video_dir, exist_ok=True)

        data_file = osp.join(lmu_root, f'{dataset_name}.tsv')
        download_file(self.TSV_URL, data_file)

        done_marker = osp.join(video_dir, '.extraction_done')
        if not osp.exists(done_marker):
            for i in range(1, self.NUM_ZIPS + 1):
                zip_url = self.ZIP_URL_TMPL.format(i)
                zip_path = osp.join(video_dir, f'videomme_{i:02d}.zip')
                download_file(zip_url, zip_path)
                with zipfile.ZipFile(zip_path, 'r') as zf:
                    for member in zf.namelist():
                        if member.endswith('/'):
                            continue
                        fname = osp.basename(member)
                        if not fname:
                            continue
                        target = osp.join(video_dir, fname)
                        if not osp.exists(target):
                            target_parent = osp.dirname(target)
                            if target_parent:
                                os.makedirs(target_parent, exist_ok=True)
                            with zf.open(member) as src, open(target, 'wb') as dst:
                                shutil.copyfileobj(src, dst)
            with open(done_marker, 'w') as f:
                f.write('done\n')
            print('All video files have been downloaded and extracted.')

        return dict(data_file=data_file, root=video_dir)

    @staticmethod
    def _vid_str(video):
        """Ensure video id is a zero-padded 3-digit string (e.g. 1 -> '001')."""
        return str(int(video)).zfill(3)

    def _video_path(self, video):
        """Return the video file path, preferring the 500MB compressed variant when enabled."""
        vid = self._vid_str(video)
        if self.compressed:
            alt = osp.join(self.data_root, vid + '_500MB.mp4')
            if osp.exists(alt):
                return alt
        return osp.join(self.data_root, vid + '.mp4')

    @staticmethod
    def _resize_to_target_area(img, target_area, divisor=16):
        """Resize a PIL Image keeping aspect ratio so that H*W ~ target_area,
        with both dimensions aligned to `divisor`."""
        w, h = img.size
        scale = math.sqrt(target_area / (w * h))
        new_w = max(divisor, round(w * scale / divisor) * divisor)
        new_h = max(divisor, round(h * scale / divisor) * divisor)
        if new_w == w and new_h == h:
            return img
        return img.resize((new_w, new_h), Image.LANCZOS)

    def _frame_paths_resize(self, video):
        """Frame paths under the resize-specific cache directory."""
        frame_root = osp.join(self.frame_root_resize, video)
        os.makedirs(frame_root, exist_ok=True)
        return [osp.join(frame_root, self.frame_tmpl.format(i, self.nframe))
                for i in range(1, self.nframe + 1)]

    def _frame_paths_fps_resize(self, video, num_frames):
        """Frame paths (fps mode) under the resize-specific cache directory."""
        frame_root = osp.join(self.frame_root_resize, video)
        os.makedirs(frame_root, exist_ok=True)
        return [osp.join(frame_root, self.frame_tmpl_fps.format(i, num_frames, self.fps))
                for i in range(1, num_frames + 1)]

    def save_video_frames(self, video, video_llm=False):
        video = self._vid_str(video)
        vid_path = self._video_path(video)

        if not self.resize_target_area:
            return self._save_video_frames_core(vid_path, video)

        resize_fn = lambda im: self._resize_to_target_area(im, self.resize_target_area)  # noqa: E731

        if self.nframe > 0 and self.fps < 0:
            return self._save_video_frames_core(
                vid_path, video, post_process_fn=resize_fn,
                frame_paths_nframe=self._frame_paths_resize(video))

        import decord
        vid = decord.VideoReader(vid_path)
        num_frames = int(len(vid) / vid.get_avg_fps() * self.fps)
        return self._save_video_frames_core(
            vid_path, video, post_process_fn=resize_fn,
            frame_paths_fps=self._frame_paths_fps_resize(video, num_frames))

    def build_prompt(self, line, video_llm):
        if isinstance(line, int):
            assert line < len(self)
            line = self.data.iloc[line]

        video = self._vid_str(line['video'])

        # -- video_llm mode: pass raw video file directly --
        if video_llm:
            vid_path = self._video_path(video)

            import decord
            vid = decord.VideoReader(vid_path)
            h, w = vid[0].shape[:2]
            del vid
            target_area = 448 * 448
            divisor = 16
            scale = math.sqrt(target_area / (w * h))
            new_w = max(divisor, round(w * scale / divisor) * divisor)
            new_h = max(divisor, round(h * scale / divisor) * divisor)

            video_msg = dict(type='video', value=vid_path, resized_height=new_h, resized_width=new_w)
            if self.nframe > 0:
                video_msg['nframes'] = self.nframe
            if self.fps > 0:
                video_msg['fps'] = self.fps
            message = [video_msg]

            if self.with_subtitle:
                sub_path = osp.join(self.data_root, 'subtitle', video + '.jsonl')
                sub_entries = load_subtitle_jsonl(sub_path)
                full_text = subtitle_concat_all(sub_entries)
                text_prompt = self.WITH_SUB_PROMPT.format(full_text)
            else:
                text_prompt = self.WO_SUB_PROMPT

            message.append(dict(type='text', value=text_prompt))
            question_text = line['question'] + '\n' + line['options']
            prompt = 'Question: {}\n'.format(question_text)
            message.append(dict(type='text', value=prompt + self.response_prompt))
            return message

        # -- Frame-based mode: extract frames as images --
        frames, indices, video_info = self.save_video_frames(video, video_llm)

        fps = video_info['fps']
        frame_timestamps = [idx / fps for idx in indices]

        sub_entries = None
        if self.with_subtitle:
            sub_path = osp.join(self.data_root, 'subtitle', video + '.jsonl')
            sub_entries = load_subtitle_jsonl(sub_path)

        message = []

        if self.with_subtitle and self.subtitle_interleave:
            for i, (im, frame_ts) in enumerate(zip(frames, frame_timestamps)):
                if i < len(frame_timestamps) - 1:
                    start_ts, end_ts = frame_ts, frame_timestamps[i + 1]
                else:
                    start_ts = frame_ts
                    end_ts = video_info['n_frames'] / fps

                message.append(dict(type='image', value=im))

                chunk = subtitle_between_timestamps(sub_entries, start_ts, end_ts)
                if chunk:
                    message.append(dict(
                        type='text',
                        value=f'[Subtitle {start_ts:.2f}s - {end_ts:.2f}s]: {chunk}',
                    ))

            text_prompt = self.WITH_SUB_PROMPT_INTERLEAVE

        else:
            for im in frames:
                message.append(dict(type='image', value=im))

            if self.with_subtitle:
                full_text = subtitle_concat_all(sub_entries)
                text_prompt = self.WITH_SUB_PROMPT.format(full_text)
            else:
                text_prompt = self.WO_SUB_PROMPT

        message.append(dict(type='text', value=text_prompt))

        question_text = line['question'] + '\n' + line['options']
        prompt = 'Question: {}\n'.format(question_text)
        message.append(dict(type='text', value=prompt + self.response_prompt))
        return message

    @classmethod
    def evaluate(self, eval_file, **judge_kwargs):
        from .utils.videomme import extract_characters_regex_v2, extract_option

        assert get_file_extension(eval_file) in ['xlsx', 'json', 'tsv'], \
            'data file should be a supported format (xlsx/json/tsv) file'

        tmp_file = get_intermediate_file_path(eval_file, '_tmp', 'pkl')
        tgt_file = get_intermediate_file_path(eval_file, '_rating', 'json')
        score_file = get_intermediate_file_path(eval_file, '_score')

        if not osp.exists(score_file):
            model = judge_kwargs.get('model', 'exact_matching')
            assert model in ['chatgpt-0125', 'exact_matching', 'gpt-4-0125']

            if model == 'exact_matching':
                model = None
            else:
                model = build_judge(**judge_kwargs)
                if not model.working():
                    warnings.warn('OPENAI API is not working properly, will use exact matching for evaluation')
                    warnings.warn(DEBUG_MESSAGE)
                    model = None

            res = {} if not osp.exists(tmp_file) else load(tmp_file)
            res = {k: v for k, v in res.items() if FAIL_MSG not in v}

            data = load(eval_file)
            data_un = data[~pd.isna(data['prediction'])]

            for idx in data['index']:
                ans = data.loc[data['index'] == idx, 'answer'].values[0]
                pred = str(data.loc[data['index'] == idx, 'prediction'].values[0])

                if extract_characters_regex_v2(pred) == '':
                    extract_pred = extract_option(
                        model,
                        data.loc[data['index'] == idx].to_dict(orient='records')[0],
                        'Video-MME'
                    )
                    data.loc[data['index'] == idx, 'score'] = int(extract_pred == ans)
                else:
                    data.loc[data['index'] == idx, 'score'] = int(extract_characters_regex_v2(pred) == ans)

            rejected = [x for x in data['score'] if x == -1]

            print(
                f'Among {len(data)} questions, failed to obtain prediction for '
                f'{len(data) - len(data_un)} questions, '
                f'failed to obtain the score for another {len(rejected)} questions. '
                f'Those questions will be counted as -1 score in ALL rating, '
                f'and will not be counted in VALID rating.'
            )

            dump(data, score_file)

        rating = get_final_rating(score_file)
        dump(rating, tgt_file)
        return rating
